/*
 * Copyright 2023 Alyssa Rosenzweig
 * Copyright 2022 Collabora Ltd.
 * SPDX-License-Identifier: MIT
 */

/* Bottom-up local scheduler to reduce register pressure */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/bitset.h"
#include "util/dag.h"
#include "agx_debug.h"
#include "util/sparse_bitset.h"
#include "agx_builder.h"
#include "agx_compiler.h"
#include "agx_shader_profile.h"
#include "agx3_fixed_dependencies.h"
#include "agx3_pack.h"
#include "agx_opcodes.h"

struct sched_use_entry {
   struct sched_node *node;
   int32_t next;
   uint8_t size16;
};

struct sched_ctx {
   /* Dependency graph */
   struct dag *dag;

   /* Heap of ready instructions for large blocks. */
   struct sched_node **ready;
   unsigned nr_ready, next_ready;
   bool lifo_collect, tex_slice, slice_batch_loads;

   /* Dense live set for the current block */
   BITSET_WORD *live;

   /* Incremental pressure delta tables indexed by SSA value */
   struct sched_node **def_node;
   uint8_t *def_size;
   int32_t *use_head;
   struct util_dynarray *use_pool;
   struct util_dynarray *touched_defs;
   struct util_dynarray *touched_uses;
   BITSET_WORD *defined_in_dag;
};

struct sched_node {
   struct dag_node dag;

   /* Instruction this node represents */
   agx_instr *instr;

   /* Original block position, reused for head insertion order in the heap. */
   unsigned index;

   /* Pressure and ILP build separate, zero-initialized DAGs. */
   union {
      struct {
         int32_t delta;
         unsigned heap_pos; /* one-based, zero outside the heap */
      };
      struct {
         signed ilp_grow;
         unsigned ilp_dest_plus_one; /* zero until growth is fixed */
      };
   };

   enum {
      READY_WAIT,
      READY_NORMAL,
      READY_DEFER_LIVE_IN,
      READY_HOIST,
      READY_VARY,
   } priority;

   /* Slice rank for topological texture/load-slice pressure scheduling */
   int32_t tex_slice;
   bool slice_anchor;
};

enum pressure_slice_mode {
   PRESSURE_SLICE_NONE = 0,
   PRESSURE_SLICE_TEX,
   PRESSURE_SLICE_DEV_LOAD_BATCH,
   PRESSURE_SLICE_DEV_LOAD_K_PAIR,
   PRESSURE_SLICE_DEV_LOAD_K_COL4,
   PRESSURE_SLICE_DEV_LOAD_K_DIST_SINGLE,
   PRESSURE_SLICE_DEV_LOAD_K_SINGLE,
   PRESSURE_SLICE_DEV_LOAD,
};

static inline bool
is_pressure_tex_read(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          I->op == AGX_OPCODE_IMAGE_LOAD;
}

static inline bool
is_pressure_wide_dev_load(const agx_instr *I, unsigned min_width16)
{
   return I->op == AGX_OPCODE_DEVICE_LOAD && !I->coherent &&
          I->nr_dests == 1 && !agx_is_null(I->dest[0]) &&
          agx_index_size_16(I->dest[0]) >= min_width16;
}

struct tex_slice_key {
   uint32_t max_sink;
   uint32_t dist;
   uint32_t node_index;
};

static void
dev_load_k_order_key(const agx_instr *I, uint64_t *base_out, int64_t *off_out,
                     uint32_t *ssa_out)
{
   uint64_t base = 0;
   int64_t off = I->memory_byte_offset;
   if (I->src[1].type == AGX_INDEX_IMMEDIATE) {
      unsigned elem_shift = 0;
      if (!I->memory_index_is_bytes) {
         if (I->format == AGX_FORMAT_I16)
            elem_shift = 1;
         else if (I->format == AGX_FORMAT_I32)
            elem_shift = 2;
      }
      unsigned shift = (unsigned)I->shift + elem_shift;
      if (shift < 32)
         off += (int64_t)((uint64_t)I->src[1].value << shift);
   } else {
      base = ((uint64_t)I->src[1].type << 32) | I->src[1].value;
   }
   *base_out = base;
   *off_out = off;
   *ssa_out = I->nr_dests > 0 ? I->dest[0].value : 0;
}

static bool
dev_load_k_order_less(const agx_instr *a, const agx_instr *b)
{
   uint64_t ba, bb;
   int64_t oa, ob;
   uint32_t sa, sb;
   dev_load_k_order_key(a, &ba, &oa, &sa);
   dev_load_k_order_key(b, &bb, &ob, &sb);
   if (ba != bb)
      return ba < bb;
   if (oa != ob)
      return oa < ob;
   return sa < sb;
}

static int
cmp_tex_slice_key(const void *pa, const void *pb)
{
   const struct tex_slice_key *a = pa;
   const struct tex_slice_key *b = pb;
   if (a->max_sink != b->max_sink)
      return a->max_sink < b->max_sink ? -1 : 1;
   if (a->dist != b->dist)
      return a->dist > b->dist ? -1 : 1;
   return a->node_index < b->node_index ? -1 : (a->node_index > b->node_index);
}

static void
add_dep(struct sched_node *a, struct sched_node *b)
{
   assert(a != b && "no self-dependencies");

   if (a && b)
      dag_add_edge(&a->dag, &b->dag, 0);
}

static void
serialize(struct sched_node *a, struct sched_node **b)
{
   add_dep(a, *b);
   *b = a;
}

static bool
native_uniform_write(const agx_instr *I)
{
   return I->op == AGX_OPCODE_UNIFORM_FADD_AGX3 ||
          I->op == AGX_OPCODE_UNIFORM_FMUL_AGX3 ||
          I->op == AGX_OPCODE_UNIFORM_FFMA_AGX3;
}

static void
add_fixed_dependency(void *data, uint32_t before, uint32_t after)
{
   struct sched_node **nodes = data;
   /* The pressure scheduler walks dependents before their dependencies. */
   add_dep(nodes[after], nodes[before]);
}

static bool
uniform_access(struct util_dynarray *accesses, unsigned instruction,
               unsigned first, unsigned count, bool write)
{
   if (!count || first >= AGX_NUM_UNIFORMS ||
       count > AGX_NUM_UNIFORMS - first)
      return false;
   struct agx3_fixed_access access = {
      .instruction = instruction, .first = first, .count = count, .write = write,
   };
   util_dynarray_append(accesses, access);
   return true;
}

static bool
add_uniform_dependencies(struct util_dynarray *nodes, void *memctx)
{
   struct util_dynarray accesses;
   util_dynarray_init(&accesses, memctx);
   unsigned instruction = 0;
   util_dynarray_foreach(nodes, struct sched_node *, node) {
      const agx_instr *I = (*node)->instr;
      agx_foreach_src(I, s) {
         const agx_index src = I->src[s];
         if (src.type == AGX_INDEX_UNIFORM &&
             !uniform_access(&accesses, instruction, src.value,
                              agx_index_size_16(src), false))
            return false;
      }
      if (native_uniform_write(I)) {
         if (I->imm > AGX_NUM_UNIFORMS - 2 ||
             !uniform_access(&accesses, instruction, I->imm, 2, true))
            return false;
      } else if (I->op == AGX_OPCODE_UNIFORM_STORE) {
         if (I->nr_srcs != 2 || I->src[1].type != AGX_INDEX_IMMEDIATE)
            return false;
         const unsigned stride = agx_size_align_16(I->src[0].size);
         const unsigned base = I->src[1].value;
         if (base >= AGX_NUM_UNIFORMS || I->mask > 15)
            return false;
         for (unsigned c = 0; c < 4; ++c) {
            if ((I->mask & (1u << c)) &&
                !uniform_access(&accesses, instruction, base + c * stride,
                                  stride, true))
               return false;
         }
      }
      ++instruction;
   }
   return agx3_fixed_dependencies(accesses.data,
      util_dynarray_num_elements(&accesses, struct agx3_fixed_access),
      AGX_NUM_UNIFORMS, add_fixed_dependency, nodes->data);
}

struct sched_dag_state {
   struct sched_node **last_write;
   struct util_dynarray touched_writes;

   /* Parent of all per-attempt storage, including edge arrays. */
   struct dag *dag;

   /* Shader-invariant AGX3 fragment tile-store bank state, lazily built once
    * in agx_ilp_schedule() after copy sinking and DCE. */
   bool tile_bank_ready;
   bool tile_bank_oom;
   uint8_t *tile_width;
   uint64_t *preload_mask;
   unsigned tile_bank;
   unsigned tile_reserved;
   bool allow_drain;
};

enum sched_mem_space {
   SCHED_MEM_DEVICE = 0,
   SCHED_MEM_LOCAL = 1,
   SCHED_MEM_STACK = 2,
   SCHED_MEM_NUM = 3,
};

static enum sched_mem_space
instr_mem_space(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_LOCAL_STORE:
   case AGX_OPCODE_LOCAL_ATOMIC:
      return SCHED_MEM_LOCAL;
   case AGX_OPCODE_STACK_ADJUST:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_STACK_STORE:
      return SCHED_MEM_STACK;
   default:
      return SCHED_MEM_DEVICE;
   }
}

static bool
independent_load_candidate(const agx_instr *I)
{
   return (I->op == AGX_OPCODE_DEVICE_LOAD || I->op == AGX_OPCODE_LOCAL_LOAD) &&
          !I->coherent;
}

static bool
has_independent_load_candidate(agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      if (independent_load_candidate(I))
         return true;
   }

   return false;
}

static bool
is_early_vary_barrier(const agx_context *ctx, const agx_instr *I)
{
   const bool agx3c = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C;
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      /* On AGX3C, vertex output staging is either disjoint from texture reads
       * (G18G output base >= 80) or tracked in staging_banks (G17G), so early
       * vertex stores may precede texture reads in the same block. */
      return !agx3c;
   case AGX_OPCODE_IMAGE_WRITE:
   case AGX_OPCODE_ZS_EMIT:
   case AGX_OPCODE_ZS_EMIT_AGX3:
   case AGX_OPCODE_SAMPLE_MASK:
   case AGX_OPCODE_SAMPLE_MASK_AGX3:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
      return true;
   case AGX_OPCODE_GET_SR:
      return !agx3c && I->sr != AGX_SR_VERTEX_ID &&
             I->sr != AGX_SR_INSTANCE_ID;
   case AGX_OPCODE_DEVICE_STORE:
   case AGX_OPCODE_ATOMIC:
      return !agx3c;
   case AGX_OPCODE_STOP:
      return false;
   default:
      return !agx_is_vertex_store(I) &&
             !agx_opcodes_info[I->op].can_eliminate;
   }
}

static bool
is_early_vary_block(const agx_context *ctx, const agx_block *block)
{
   if (!ctx->early_vertex_outputs || ctx->stage != MESA_SHADER_VERTEX ||
       ctx->is_preamble || !ctx->key ||
       !agx_isa_is_agx3(ctx->key->dev.encoding))
      return false;

   unsigned stores = 0;
   bool after_end = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I)) {
         after_end = true;
         continue;
      }
      if (agx_is_vertex_store(I)) {
         if (after_end || I->nr_dests != 0 || I->nr_srcs < 2 ||
             I->src[0].type != AGX_INDEX_IMMEDIATE ||
             I->src[0].value >= AGX3_MAX_VERTEX_OUTPUTS)
            return false;
         stores++;
      }
   }

   return stores > 0;
}

static struct dag *
create_dag_ex(agx_context *ctx, agx_block *block, void *memctx,
              bool native_uniforms, struct util_dynarray *all_nodes,
              struct sched_dag_state *state, bool reorder_loads,
              bool reorder_indep_loads, bool cross_subgroup_shared)
{
   /* Only the current block's current scheduling attempt needs its DAG.
    * last_write and the pressure scheduler's def/use tables clear touched
    * entries by index before looking up nodes in the next graph.
    */
   ralloc_free(state->dag);
   struct dag *dag = state->dag = dag_create(memctx);
   memctx = dag;
   util_dynarray_init(all_nodes, dag);

   if (!state->last_write) {
      state->last_write = calloc(ctx->alloc, sizeof(*state->last_write));
      util_dynarray_init(&state->touched_writes, NULL);
   } else {
      util_dynarray_foreach(&state->touched_writes, unsigned, v)
         state->last_write[*v] = NULL;
      util_dynarray_clear(&state->touched_writes);
   }
   struct sched_node **last_write = state->last_write;
   struct sched_node *coverage = NULL;
   struct sched_node *preload = NULL;

   /* Last discard or depth/stencil emit */
   struct sched_node *test = NULL;

   /* Texture reads since then, if the emit must not pass them */
   const bool reads_own_zs = ctx->stage == MESA_SHADER_FRAGMENT &&
                             ctx->key->fs.reads_own_zs;
   struct util_dynarray reads_before_test;
   util_dynarray_init(&reads_before_test, memctx);

   /* Last memory load/store per disjoint address space (device, threadgroup
    * local, private stack).  Global device memory, on-chip local memory, and
    * per-thread stack cannot alias each other, so a local_store must not
    * serialize an independent device_load (and vice versa).  Barriers
    * serialize all spaces. */
   struct sched_node *memory_load[SCHED_MEM_NUM] = {NULL};
   struct sched_node *memory_store[SCHED_MEM_NUM] = {NULL};
   struct sched_node *real_device_barrier = NULL;
   struct util_dynarray pending_loads[SCHED_MEM_NUM];
   struct util_dynarray pending_reorder_dev_loads;
   if (reorder_indep_loads) {
      for (unsigned sp = 0; sp < SCHED_MEM_NUM; ++sp)
         util_dynarray_init(&pending_loads[sp], memctx);
      util_dynarray_init(&pending_reorder_dev_loads, memctx);
   }

   /* Last unified-vertex-store write, to keep UVS writeout in program order.
    *
    * AGX3's UVSW is not a plain indexed write.  agx3_pack_binary.c copies
    * each value into the staging file first and then emits the UVSW against
    * it, and outside Apple's batched protocols the staging half and the
    * scoreboard slot a store uses are picked from the store's position in
    * the emission order (`next_uvs_slot` round-robin, `staging_half =
    * 2 * (stage_slot - 1)`).  That fallback is what an unlinked vertex
    * shader takes, because a run-time output index disqualifies every
    * batched form.  Permuting the stores therefore permutes which of them
    * share a staging generation, and the packer's slot bookkeeping does not
    * model those generations, so the resulting hazards are invisible to it:
    * on G17P this rendered a random subset of a tessellated+geometry draw's
    * primitives per run.  st_vary carries no schedule class, so nothing else
    * stops the reorder.  The stores sit at the end of the shader and each
    * one already depends on its own value, so ordering them among themselves
    * costs the scheduler essentially nothing (measured: identical
    * instruction, GPR and spill counts; 10 bytes smaller code on the shader
    * that exposed the bug).  AGX2 addresses the UVS directly and is left
    * alone.
    */
   struct sched_node *vary_store = NULL;
   const enum agx_isa_encoding enc = ctx->key->dev.encoding;
   const bool early_vary = is_early_vary_block(ctx, block);
   const bool order_vary_stores =
      agx_encoding_is_agx3(enc) && !early_vary;

   /* All nodes live until the DAG is discarded. Allocate them together
    * before linking edges so their addresses stay stable.
    */
   unsigned count = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      count++;
   }

   if (!count)
      return dag;

   struct sched_node *nodes = rzalloc_array(memctx, struct sched_node, count);
   struct sched_node **order =
      util_dynarray_resize(all_nodes, struct sched_node *, count);
   if (!nodes || !order)
      return NULL;

   unsigned index = 0;
   agx_foreach_instr_in_block(block, I) {
      if (index == count)
         break;

      struct sched_node *node = &nodes[index];
      node->instr = I;
      dag_init_node(dag, &node->dag);
      node->index = index;
      order[index++] = node;

      /* Reads depend on writes, no other hazards in SSA */
      agx_foreach_ssa_src(I, s) {
         add_dep(node, last_write[I->src[s].value]);
      }

      agx_foreach_ssa_dest(I, d) {
         assert(I->dest[d].value < ctx->alloc);
         const unsigned dest = I->dest[d].value;
         if (!last_write[dest])
            util_dynarray_append(&state->touched_writes, dest);
         last_write[dest] = node;
      }

      /* Classify the instruction and add dependencies according to the class */
      enum agx_schedule_class dep = agx_opcodes_info[I->op].schedule_class;
      assert(dep != AGX_SCHEDULE_CLASS_INVALID && "invalid instruction seen");

      /* No store of the shader can write a reorderable load's memory
       * (memory_can_reorder), so the copy schedule may drop its memory-order
       * edges, exactly like texture_load's. Other schedules keep them: the
       * bottom-up pressure order would otherwise sink such loads next to
       * their uses, shortening the latency they already hide. */
      if (reorder_loads && I->op == AGX_OPCODE_IMAGE_LOAD &&
          I->memory_can_reorder)
         dep = AGX_SCHEDULE_CLASS_NONE;

      bool barrier = dep == AGX_SCHEDULE_CLASS_BARRIER;
      /* Compiler-only subgroup shared-memory barrier orders local memory
       * accesses without emitting a hardware rendezvous or touching device
       * memory. Non-reorderable device loads stay ordered across it, while
       * memory_can_reorder non-coherent device loads may cross it when
       * spill-rescue load reordering is enabled. Ordering against real
       * barriers and ordered SCHED_MEM_DEVICE ops (DEVICE_STORE, ATOMIC,
       * IMAGE_WRITE, coherent loads, etc.) is still tracked via
       * real_device_barrier and pending_reorder_dev_loads. */
      const bool subgroup_shared_barrier =
         cross_subgroup_shared &&
         I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3 &&
         I->imm == AGX3_BARRIER_SCOPE_SUBGROUP_SHARED;
      bool discards =
         I->op == AGX_OPCODE_SAMPLE_MASK || I->op == AGX_OPCODE_ZS_EMIT ||
         I->op == AGX_OPCODE_SAMPLE_MASK_AGX3 ||
         I->op == AGX_OPCODE_ZS_EMIT_AGX3;

      if (barrier) {
         for (unsigned sp = 0; sp < SCHED_MEM_NUM; ++sp) {
            if (reorder_indep_loads) {
               util_dynarray_foreach(&pending_loads[sp], struct sched_node *, l)
                  add_dep(node, *l);
               util_dynarray_clear(&pending_loads[sp]);
            }
            serialize(node, &memory_load[sp]);
            serialize(node, &memory_store[sp]);
         }
         if (reorder_indep_loads && cross_subgroup_shared &&
             !subgroup_shared_barrier) {
            util_dynarray_foreach(&pending_reorder_dev_loads,
                                  struct sched_node *, l)
               add_dep(node, *l);
            util_dynarray_clear(&pending_reorder_dev_loads);
            real_device_barrier = node;
         }
      } else {
         const enum sched_mem_space sp = instr_mem_space(I);

         /* Independent non-coherent device/local loads have no RAR hazard
          * with each other: order them after prior stores/atomics/barriers
          * while allowing outer loads in two-level indirect chains to issue
          * ahead of inner dependent loads. Stores, atomics, barriers, and
          * coherent loads still flush pending_loads to preserve WAR/RAW. */
         if (reorder_indep_loads && cross_subgroup_shared &&
             dep == AGX_SCHEDULE_CLASS_LOAD &&
             I->op == AGX_OPCODE_DEVICE_LOAD && I->memory_can_reorder &&
             !I->coherent) {
            add_dep(node, real_device_barrier);
            util_dynarray_append(&pending_reorder_dev_loads, node);
         } else if (reorder_indep_loads && dep == AGX_SCHEDULE_CLASS_LOAD &&
                    independent_load_candidate(I)) {
            add_dep(node, memory_store[sp]);
            util_dynarray_append(&pending_loads[sp], node);
         } else {
            if (reorder_indep_loads &&
                (dep == AGX_SCHEDULE_CLASS_LOAD ||
                 dep == AGX_SCHEDULE_CLASS_STORE ||
                 dep == AGX_SCHEDULE_CLASS_ATOMIC)) {
               util_dynarray_foreach(&pending_loads[sp], struct sched_node *, l)
                  add_dep(node, *l);
               util_dynarray_clear(&pending_loads[sp]);
               if (cross_subgroup_shared && sp == SCHED_MEM_DEVICE) {
                  util_dynarray_foreach(&pending_reorder_dev_loads,
                                        struct sched_node *, l)
                     add_dep(node, *l);
                  util_dynarray_clear(&pending_reorder_dev_loads);
                  real_device_barrier = node;
               }
            }

            if (dep == AGX_SCHEDULE_CLASS_STORE)
               add_dep(node, memory_load[sp]);
            else if (dep == AGX_SCHEDULE_CLASS_ATOMIC)
               serialize(node, &memory_load[sp]);

            if (dep == AGX_SCHEDULE_CLASS_LOAD ||
                dep == AGX_SCHEDULE_CLASS_STORE ||
                dep == AGX_SCHEDULE_CLASS_ATOMIC)
               serialize(node, &memory_store[sp]);
         }
      }

      if (dep == AGX_SCHEDULE_CLASS_COVERAGE || barrier)
         serialize(node, &coverage);

      /* Make sure externally visible side effects are ordered with discards so
       * neither prior stores move below a discard nor subsequent stores/atomics
       * hoist above it. */
      if (discards)
         serialize(node, &memory_store[SCHED_MEM_DEVICE]);

      /* Keep texture reads below the discard or depth/stencil emit they follow:
       * fragments that end there must not pay for them. choose_instr() hoists
       * these above the reads, but the ILP schedule would then issue the reads
       * early and undo that. */
      if (discards) {
         util_dynarray_foreach(&reads_before_test, struct sched_node *, read)
            add_dep(node, *read);
         util_dynarray_clear(&reads_before_test);
         test = node;
      } else if (is_pressure_tex_read(I)) {
         add_dep(node, test);
         if (reads_own_zs)
            util_dynarray_append(&reads_before_test, node);
      }

      if (order_vary_stores && I->op == AGX_OPCODE_ST_VARY)
         serialize(node, &vary_store);

      if (dep == AGX_SCHEDULE_CLASS_PRELOAD)
         serialize(node, &preload);
      else
         add_dep(node, preload);
   }

   if (early_vary) {
      /* Keep staging-file, non-ID SR, and side-effecting ops ahead of the
       * first vertex output store so the interleaved early-output protocol
       * remains qualified. Immediate-indexed ST_VARY nodes have no dests or
       * outgoing dependents here, so these edges are guaranteed acyclic. */
      for (unsigned i = 0; i < count; ++i) {
         if (!is_early_vary_barrier(ctx, nodes[i].instr))
            continue;
         for (unsigned j = 0; j < count; ++j) {
            if (agx_is_vertex_store(nodes[j].instr))
               add_dep(&nodes[j], &nodes[i]);
         }
      }
   }

   if (native_uniforms && !add_uniform_dependencies(all_nodes, memctx))
      return NULL;
   return dag;
}

static struct dag *
create_dag(agx_context *ctx, agx_block *block, void *memctx,
           bool native_uniforms, struct util_dynarray *all_nodes,
           struct sched_dag_state *state, bool reorder_loads,
           bool reorder_indep_loads)
{
   return create_dag_ex(ctx, block, memctx, native_uniforms, all_nodes, state,
                        reorder_loads, reorder_indep_loads, false);
}

/*
 * Calculate the change in register pressure from scheduling a given
 * instruction. Equivalently, calculate the difference in the number of live
 * registers before and after the instruction, given the live set after the
 * instruction. This calculation follows immediately from the dataflow
 * definition of liveness:
 *
 *      live_in = (live_out - KILL) + GEN
 */
static signed
calculate_pressure_delta_dense(const agx_instr *I, const BITSET_WORD *live)
{
   signed delta = 0;

   /* Destinations must be unique */
   agx_foreach_ssa_dest(I, d) {
      if (BITSET_TEST(live, I->dest[d].value))
         delta -= agx_index_size_16(I->dest[d]);
   }

   agx_foreach_ssa_src(I, src) {
      /* Filter duplicates */
      bool dupe = false;

      for (unsigned i = 0; i < src; ++i) {
         if (agx_is_equiv(I->src[i], I->src[src])) {
            dupe = true;
            break;
         }
      }

      if (!dupe && !BITSET_TEST(live, I->src[src].value))
         delta += agx_index_size_16(I->src[src]);
   }

   return delta;
}

static inline void
sched_liveness_update_dense(BITSET_WORD *live, const agx_instr *I)
{
   agx_foreach_ssa_dest(I, d)
      BITSET_CLEAR(live, I->dest[d].value);

   agx_foreach_ssa_src(I, s)
      BITSET_SET(live, I->src[s].value);
}

/* Pick bottom-up. A non-positive collect beats even a more negative ALU
 * instruction in LIFO mode. Prefer a wide read only when all deltas are
 * positive. Within each class use the smallest delta.
 */
static inline unsigned
ready_class(const struct sched_node *n)
{
   if (n->delta <= 0)
      return n->instr->op == AGX_OPCODE_COLLECT ? 0 : 1;

   return is_pressure_tex_read(n->instr) && n->instr->nr_dests == 1 &&
          agx_index_size_16(n->instr->dest[0]) >= 4 ? 2 : 3;
}

static inline int32_t
vary_producer_delta(const struct sched_ctx *s, const struct sched_node *n)
{
   if (n->instr->nr_srcs >= 2 && n->instr->src[1].type == AGX_INDEX_NORMAL) {
      const struct sched_node *def = s->def_node[n->instr->src[1].value];
      if (def)
         return def->delta;
   }
   return INT32_MAX;
}

/* In a scan, a is always newer than b. In the heap, index records the
 * order in which nodes became heads (including the initial heads).
 */
static inline bool
ready_before(const struct sched_ctx *s, const struct sched_node *a,
             const struct sched_node *b, bool heap)
{
   const bool newer = !heap || a->index > b->index;
   if (a->priority != b->priority)
      return a->priority < b->priority;

   /* Sink the first WAIT_PIX and hoist pixel tests and releases, in FIFO
    * order, to release locks and discard quads as early as possible.
    */
   if (a->priority == READY_WAIT || a->priority == READY_HOIST)
      return !newer;

   /* These stores also depend on the delta of a possibly unready producer.
    * Keep this uncommon vertex mode on the direct scan.
    */
   if (a->priority == READY_VARY) {
      if (a->delta != b->delta)
         return a->delta < b->delta;
      int32_t da = vary_producer_delta(s, a);
      int32_t db = vary_producer_delta(s, b);
      return da != db ? da < db : a->index > b->index;
   }

   if (s->tex_slice) {
      /* Drain pressure reductions across all slices first, newest on ties.
       * When batching anchor device loads per slice, hold anchor loads until
       * their slice's consumers finish so all loads in one slice issue
       * back-to-back in forward order (preserving MLP) before the next slice
       * opens. */
      const bool a_drain = a->delta < 0 && !(s->slice_batch_loads && a->slice_anchor);
      const bool b_drain = b->delta < 0 && !(s->slice_batch_loads && b->slice_anchor);
      if (a_drain || b_drain) {
         if (a_drain != b_drain)
            return a_drain;
         return a->delta != b->delta ? a->delta < b->delta : newer;
      }
      if (a->tex_slice != b->tex_slice)
         return a->tex_slice > b->tex_slice;
      if (s->slice_batch_loads && a->slice_anchor != b->slice_anchor)
         return !a->slice_anchor;
   }

   if (s->lifo_collect) {
      unsigned ca = ready_class(a), cb = ready_class(b);
      if (ca != cb)
         return ca < cb;
   }

   if (a->delta != b->delta)
      return a->delta < b->delta;
   return s->lifo_collect ? newer : !newer;
}

static inline void
ready_put(struct sched_ctx *s, unsigned pos, struct sched_node *n)
{
   s->ready[pos] = n;
   n->heap_pos = pos + 1;
}

static void
ready_up(struct sched_ctx *s, unsigned pos, struct sched_node *n)
{
   while (pos) {
      unsigned parent = (pos - 1) / 2;
      if (!ready_before(s, n, s->ready[parent], true))
         break;
      ready_put(s, pos, s->ready[parent]);
      pos = parent;
   }
   ready_put(s, pos, n);
}

static void
ready_down(struct sched_ctx *s, unsigned pos, struct sched_node *n)
{
   while (pos < s->nr_ready / 2) {
      unsigned child = 2 * pos + 1;
      if (child + 1 < s->nr_ready &&
          ready_before(s, s->ready[child + 1], s->ready[child], true))
         child++;
      if (!ready_before(s, s->ready[child], n, true))
         break;
      ready_put(s, pos, s->ready[child]);
      pos = child;
   }
   ready_put(s, pos, n);
}

static inline void
adjust_delta(struct sched_ctx *s, struct sched_node *n, int32_t change)
{
   n->delta += change;
   if (n->heap_pos) {
      if (change < 0)
         ready_up(s, n->heap_pos - 1, n);
      else
         ready_down(s, n->heap_pos - 1, n);
   }
}

static struct sched_node *
choose_instr(struct sched_ctx *s)
{
   if (!s->next_ready) {
      unsigned count = 0;
      struct sched_node *best = NULL;
      struct sched_node *vary = NULL;
      list_for_each_entry(struct sched_node, n, &s->dag->heads, dag.link) {
         if (s->ready && ++count == 32)
            goto build_heap;

         if (n->priority == READY_WAIT)
            return n;

         if (n->priority == READY_VARY) {
            if (!vary || ready_before(s, n, vary, false))
               vary = n;
         } else if (!best || ready_before(s, n, best, false)) {
            best = n;
         }
      }

      /* A ready store counts as non-deferred for live-in scheduling. */
      if (vary && (!best || best->priority == READY_DEFER_LIVE_IN))
         return vary;
      return best;
   }

build_heap:

   /* dag_prune_head appends newly unblocked children in edge order. Move
    * each head into the heap exactly once. A self-linked node can still
    * be pruned normally.
    */
   list_for_each_entry_safe(struct sched_node, n, &s->dag->heads, dag.link) {
      list_delinit(&n->dag.link);
      n->index = s->next_ready++;
      ready_up(s, s->nr_ready++, n);
   }

   struct sched_node *best = s->ready[0];
   best->heap_pos = 0;
   if (--s->nr_ready)
      ready_down(s, 0, s->ready[s->nr_ready]);
   return best;
}

static inline void
sched_adjust_deltas(struct sched_ctx *s, unsigned v, int32_t sign)
{
   struct sched_node *def = s->def_node[v];
   if (def)
      adjust_delta(s, def, sign * (int32_t)s->def_size[v]);

   const struct sched_use_entry *entries = s->use_pool->data;
   for (int32_t idx = s->use_head[v]; idx >= 0; idx = entries[idx].next)
      adjust_delta(s, entries[idx].node, sign * (int32_t)entries[idx].size16);
}

static inline void
sched_apply_instr(struct sched_ctx *s, const agx_instr *I)
{
   agx_foreach_ssa_dest(I, d) {
      const unsigned v = I->dest[d].value;
      if (BITSET_TEST(s->live, v)) {
         BITSET_CLEAR(s->live, v);
         sched_adjust_deltas(s, v, +1);
      }
   }

   agx_foreach_ssa_src(I, src) {
      const unsigned v = I->src[src].value;
      if (!BITSET_TEST(s->live, v)) {
         BITSET_SET(s->live, v);
         sched_adjust_deltas(s, v, -1);
      }
   }
}

static unsigned agx_ilp_effective_register_budget(agx_context *ctx);
static unsigned agx_remat_register_budget(agx_context *ctx);
static signed ilp_ra_reserved_halves(const agx_context *ctx);
static signed ilp_block_ra_demand_live(agx_context *ctx, agx_block *block,
                                       const uint8_t *ra_size16,
                                       BITSET_WORD *live);
static signed ilp_block_ra_demand_live_ex(agx_context *ctx, agx_block *block,
                                          const uint8_t *ra_size16,
                                          BITSET_WORD *live,
                                          bool coalesce_killed_splits);
static signed ilp_block_ra_demand(agx_context *ctx, agx_block *block,
                                  const uint8_t *ra_size16, void *memctx);
static signed agx_prev_occupancy_tier_max(signed peak);

static uint64_t
shader_ra_demand_upper_bound(const agx_context *ctx)
{
   uint64_t total_ra_halves = 0;
   uint64_t max_floor = 0;
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         if (I->dest[d].value < ctx->alloc)
            total_ra_halves +=
               util_next_power_of_two(agx_index_size_16(I->dest[d]));
      }
      if (I->op == AGX_OPCODE_PRELOAD) {
         uint64_t floor =
            (uint64_t)I->src[0].value + agx_size_align_16(I->src[0].size);
         max_floor = MAX2(max_floor, floor);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         uint64_t floor =
            (uint64_t)I->imm + agx_size_align_16(I->src[0].size);
         max_floor = MAX2(max_floor, floor);
      }
   }
   return MAX2((uint64_t)ilp_ra_reserved_halves(ctx) + total_ra_halves,
               max_floor);
}

static agx_instr **
save_block_order(const agx_block *block, unsigned *out_count)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I)
      n++;
   *out_count = n;
   if (!n)
      return NULL;

   agx_instr **arr = malloc(n * sizeof(*arr));
   if (!arr) {
      *out_count = 0;
      return NULL;
   }
   unsigned i = 0;
   agx_foreach_instr_in_block(block, I)
      arr[i++] = I;
   return arr;
}

static void
restore_block_order(agx_block *block, agx_instr *const *arr, unsigned n)
{
   for (unsigned i = 0; i < n; ++i)
      agx_remove_instruction(arr[i]);
   for (unsigned i = 0; i < n; ++i)
      list_addtail(&arr[i]->link, &block->instructions);
}

static void
clear_block_live(BITSET_WORD *live, const agx_block *block, unsigned alloc)
{
   /* This scratch set is empty on entry to each block walk. For sets up to
    * 16 KiB (131072 SSA values), a contiguous memset is orders of magnitude
    * faster than walking the sparse red-black tree and block instructions. */
   if (alloc <= 131072) {
      memset(live, 0, BITSET_BYTES(alloc));
      return;
   }

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      BITSET_CLEAR(live, v);
   agx_foreach_instr_in_block(block, I) {
      agx_foreach_ssa_src(I, s)
         BITSET_CLEAR(live, I->src[s].value);
   }
}

/* On wide fragment outputs, the pressure order can eliminate copies into
 * export registers even when it does not reduce the peak. Limit the tie
 * break to compact blocks with several projected vectors and arithmetic.
 * GET_SR is the register read in the projection tail. Keep long-latency
 * operations on the existing schedule.
 */
static bool
projective_tail(const agx_context *ctx, agx_block *block, unsigned nodes,
                signed end, signed peak)
{
   if (ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       !ctx->key || ctx->key->is_helper ||
       !agx_isa_is_agx3(ctx->key->dev.encoding) ||
       nodes < 48 || nodes > 192 || end < 16 || peak < 48 || peak > 64)
      return false;

   unsigned projected = 0, fmas = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op != AGX_OPCODE_GET_SR && agx3_is_async(I))
         return false;

      projected += I->op == AGX_OPCODE_PERSP_MUL_AGX3;
      fmas += I->op == AGX_OPCODE_FFMA;
   }

   return projected >= 6 && fmas >= 16;
}

/* The live SSA peak excludes the copies needed to install fragment outputs.
 * For small, export-heavy blocks try a tied order which puts producers next
 * to exports. In projection-heavy arithmetic tails allow one extra scalar
 * when the entire scheduled peak still fits in 40 halves. Both orders must
 * stay within the current spill budget, including fixed suffix uses.
 */
static bool
compact_fragment_order(const agx_context *ctx, agx_block *block, unsigned nodes,
                       signed live_out, signed end, signed peak, signed growth)
{
   if (ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       !ctx->key || ctx->key->is_helper ||
       !agx_isa_is_agx3(ctx->key->dev.encoding) ||
       end <= live_out || peak > 48 || nodes > 128)
      return false;

   const bool tail = !live_out && end >= 16 && peak <= 40 && nodes <= 96;
   const bool projected_input = !growth && live_out >= 32;
   if (!tail && !projected_input)
      return false;

   unsigned exports = 0, projected = 0, fmas = 0, samples = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD)
         samples++;
      else if (I->op != AGX_OPCODE_GET_SR && agx3_is_async(I))
         return false;

      exports += I->op == AGX_OPCODE_EXPORT;
      projected += I->op == AGX_OPCODE_PERSP_MUL_AGX3;
      fmas += I->op == AGX_OPCODE_FFMA;
   }

   const bool wide = projected >= 6 && fmas >= 16;
   if (projected_input)
      return wide && samples == 1;

   if (samples || exports < 12)
      return false;

   return (wide && (growth == 0 || growth == 2)) ||
          (!growth && nodes <= 32 && peak >= 24 && peak <= 32);
}

enum pressure_result {
   PRESSURE_INCOMPLETE,
   PRESSURE_UNCHANGED,
   PRESSURE_APPLIED,
};

static enum pressure_result
pressure_schedule_block(agx_context *ctx, agx_block *block, struct sched_ctx *s,
                        struct util_dynarray *all_nodes, bool break_peak_ties,
                        signed spill_budget, bool lifo_collect,
                        bool defer_live_in,
                        enum pressure_slice_mode slice_mode,
                        bool defer_vary_store, signed *out_peak)
{
   const unsigned nr_dag =
      util_dynarray_num_elements(all_nodes, struct sched_node *);
   if (nr_dag <= 1) {
      if (out_peak)
         *out_peak = 0;
      return PRESSURE_INCOMPLETE;
   }

   /* off by a constant, that's ok */
   signed pressure = 0;
   signed orig_max_pressure = 0;
   int64_t orig_excess = 0;
   signed live_out_halves = 0;

   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(s->live, v);
      live_out_halves += s->def_size[v];
   }

   agx_foreach_instr_in_block_rev(block, I) {
      pressure += calculate_pressure_delta_dense(I, s->live);
      orig_max_pressure = MAX2(pressure, orig_max_pressure);
      if (break_peak_ties && live_out_halves + pressure > spill_budget)
         orig_excess += (int64_t)(live_out_halves + pressure - spill_budget);
      sched_liveness_update_dense(s->live, I);
   }

   clear_block_live(s->live, block, ctx->alloc);
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      BITSET_SET(s->live, v);

   /* The DAG ends before the fixed control-flow and export suffix.  Walk
    * that suffix from live_out so the candidate and the original order
    * account for the same uses, peak and over-budget instructions.
    */
   signed max_pressure = 0;
   int64_t sched_excess = 0;
   pressure = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      if (!instr_after_logical_end(I))
         break;
      pressure += calculate_pressure_delta_dense(I, s->live);
      max_pressure = MAX2(pressure, max_pressure);
      if (break_peak_ties && live_out_halves + pressure > spill_budget)
         sched_excess += (int64_t)(live_out_halves + pressure - spill_budget);
      sched_liveness_update_dense(s->live, I);
   }

   const signed end_pressure = live_out_halves + pressure;

   /* Initialize per-node deltas and incremental def/use tables */
   util_dynarray_foreach(s->touched_defs, unsigned, v)
      s->def_node[*v] = NULL;
   util_dynarray_clear(s->touched_defs);
   util_dynarray_foreach(s->touched_uses, unsigned, v)
      s->use_head[*v] = -1;
   util_dynarray_clear(s->touched_uses);
   util_dynarray_clear(s->use_pool);

   util_dynarray_foreach(all_nodes, struct sched_node *, np) {
      struct sched_node *node = *np;
      const agx_instr *I = node->instr;
      int32_t delta = 0;

      agx_foreach_ssa_dest(I, d) {
         const unsigned v = I->dest[d].value;
         const uint8_t sz = agx_index_size_16(I->dest[d]);
         if (!s->def_node[v])
            util_dynarray_append(s->touched_defs, v);
         s->def_node[v] = node;
         s->def_size[v] = sz;
         if (BITSET_TEST(s->live, v))
            delta -= sz;
      }

      agx_foreach_ssa_src(I, src) {
         bool dupe = false;
         for (unsigned i = 0; i < src; ++i) {
            if (agx_is_equiv(I->src[i], I->src[src])) {
               dupe = true;
               break;
            }
         }
         if (dupe)
            continue;

         const unsigned v = I->src[src].value;
         const uint8_t sz = agx_index_size_16(I->src[src]);
         const int32_t entry_idx =
            util_dynarray_num_elements(s->use_pool, struct sched_use_entry);
         struct sched_use_entry entry = {
            .node = node,
            .next = s->use_head[v],
            .size16 = sz,
         };
         util_dynarray_append(s->use_pool, entry);
         if (s->use_head[v] < 0)
            util_dynarray_append(s->touched_uses, v);
         s->use_head[v] = entry_idx;
         if (!BITSET_TEST(s->live, v))
            delta += sz;
      }

      node->delta = delta;
      if (I->op == AGX_OPCODE_WAIT_PIX)
         node->priority = READY_WAIT;
      else if (I->op == AGX_OPCODE_SAMPLE_MASK ||
               I->op == AGX_OPCODE_SAMPLE_MASK_AGX3 ||
               I->op == AGX_OPCODE_ZS_EMIT || I->op == AGX_OPCODE_ZS_EMIT_AGX3 ||
               (!ctx->any_interlock && I->op == AGX_OPCODE_SIGNAL_PIX))
         node->priority = READY_HOIST;
      else if (defer_vary_store && I->op == AGX_OPCODE_ST_VARY)
         node->priority = READY_VARY;
      else
         node->priority = READY_NORMAL;
   }

   bool complete = true;
   if (defer_live_in) {
      /* Identify SSA values live-in to block and dead on exit (live-in kills).
       * A pure subtree whose descendants kill more live-in halves than its
       * output size shrinks pressure when placed at the top of the block
       * (scheduled last in bottom-up order). */
      if (!s->defined_in_dag)
         s->defined_in_dag = BITSET_CALLOC(ctx->alloc);
      BITSET_WORD *defined_in_dag = s->defined_in_dag;
      uint16_t *kill_in = calloc(nr_dag, sizeof(*kill_in));
      complete = defined_in_dag && kill_in;
      if (complete) {
         util_dynarray_foreach(all_nodes, struct sched_node *, np) {
            const agx_instr *I = (*np)->instr;
            agx_foreach_ssa_dest(I, d)
               BITSET_SET(defined_in_dag, I->dest[d].value);
         }
         struct sched_node **nodes = all_nodes->data;
         for (unsigned u = 0; u < nr_dag; ++u) {
            struct sched_node *nu = nodes[u];
            const agx_instr *I = nu->instr;
            uint32_t kh = 0;
            bool pure_reduce = I->nr_dests == 1 && !agx_is_null(I->dest[0]) &&
                               I->op != AGX_OPCODE_DEVICE_LOAD &&
                               I->op != AGX_OPCODE_LOCAL_LOAD &&
                               I->op != AGX_OPCODE_TEXTURE_SAMPLE &&
                               I->op != AGX_OPCODE_TEXTURE_LOAD &&
                               I->op != AGX_OPCODE_IMAGE_LOAD &&
                               I->op != AGX_OPCODE_PHI;
            if (pure_reduce) {
               agx_foreach_ssa_src(I, src) {
                  bool dupe = false;
                  for (unsigned i = 0; i < src; ++i) {
                     if (agx_is_equiv(I->src[i], I->src[src])) {
                        dupe = true;
                        break;
                     }
                  }
                  if (dupe)
                     continue;
                  const unsigned sv = I->src[src].value;
                  if (!BITSET_TEST(defined_in_dag, sv) &&
                      !BITSET_TEST(s->live, sv) &&
                      s->def_size[sv] > 0) {
                     kh += s->def_size[sv];
                  }
               }
               util_dynarray_foreach(&nu->dag.edges, struct dag_edge, e) {
                  struct sched_node *nv = (struct sched_node *)e->child;
                  if (nv->index < nr_dag)
                     kh += kill_in[nv->index];
               }
               kill_in[u] = (uint16_t)MIN2(kh, 65535u);
               const unsigned dsz = agx_index_size_16(I->dest[0]);
               if (kill_in[u] > dsz && nu->priority == READY_NORMAL)
                  nu->priority = READY_DEFER_LIVE_IN;
            }
         }
         util_dynarray_foreach(all_nodes, struct sched_node *, np) {
            const agx_instr *I = (*np)->instr;
            agx_foreach_ssa_dest(I, d)
               BITSET_CLEAR(defined_in_dag, I->dest[d].value);
         }
      }
      free(kill_in);
   }

   bool tex_slice = slice_mode != PRESSURE_SLICE_NONE;
   const bool k_dist_mode =
      slice_mode == PRESSURE_SLICE_DEV_LOAD_K_COL4 ||
      slice_mode == PRESSURE_SLICE_DEV_LOAD_K_DIST_SINGLE;
   bool slice_batch_loads = slice_mode == PRESSURE_SLICE_DEV_LOAD_BATCH ||
                            slice_mode == PRESSURE_SLICE_DEV_LOAD_K_PAIR ||
                            slice_mode == PRESSURE_SLICE_DEV_LOAD_K_COL4;
   const bool k_slice_mode =
      slice_mode == PRESSURE_SLICE_DEV_LOAD_K_PAIR ||
      k_dist_mode ||
      slice_mode == PRESSURE_SLICE_DEV_LOAD_K_SINGLE;
   const bool dev_load_slice =
      slice_mode == PRESSURE_SLICE_DEV_LOAD ||
      slice_mode == PRESSURE_SLICE_DEV_LOAD_BATCH ||
      k_slice_mode;
   if (tex_slice) {
      /* Topological texture/wide-load slice assignment (zero reassociation):
       * 1. Walk SSA edges in reverse to compute each anchor read's deepest
       *    distance from a sink (`dist`) and latest reachable SSA sink
       *    (`max_sink`). Sorting anchors by (max_sink ASC, dist DESC,
       *    index ASC) recovers the true reduction order even when reads were
       *    hoisted out of order, while keeping disjoint store phases from
       *    interleaving. For wide device loads, exclude high-fanout broadcast
       *    loads (e.g. A-row weights feeding all columns) so per-column wide
       *    loads (e.g. B-tile vectors) form the slices.
       * 2. Propagate the highest reachable anchor rank forward across all DAG
       *    edges so every consumer slice finishes all parallel output chains
       *    for slice k (and kills anchor k) before opening slice k - 1.
       * 3. Pull pure non-anchor producers (coords, weights) into the lowest
       *    slice of their consumers so they schedule right before their use. */
      struct sched_node **nodes = all_nodes->data;
      unsigned nr_tex = 0;
      unsigned min_dev_width16 = 0;
      if (slice_mode == PRESSURE_SLICE_TEX) {
         for (unsigned u = 0; u < nr_dag; ++u) {
            nodes[u]->tex_slice = -1;
            nodes[u]->slice_anchor = false;
            if (is_pressure_tex_read(nodes[u]->instr))
               nr_tex++;
         }
      } else {
         unsigned nr_w8 = 0, nr_w4 = 0;
         for (unsigned u = 0; u < nr_dag; ++u) {
            nodes[u]->tex_slice = -1;
            nodes[u]->slice_anchor = false;
            if (is_pressure_wide_dev_load(nodes[u]->instr, 8))
               nr_w8++;
            if (is_pressure_wide_dev_load(nodes[u]->instr, 4))
               nr_w4++;
         }
         min_dev_width16 = nr_w8 >= 4 ? 8 : (nr_w4 >= 4 ? 4 : 0);
         nr_tex = min_dev_width16 == 8 ? nr_w8 : (min_dev_width16 == 4 ? nr_w4 : 0);
      }

      if (nr_tex >= 4) {
         uint32_t stack_dist[256];
         uint32_t stack_sink[256];
         uint64_t stack_sink_bits[256];
         struct tex_slice_key stack_keys[64];
         bool stack_nontex[256];
         uint32_t *dist =
            nr_dag <= ARRAY_SIZE(stack_dist)
               ? stack_dist
               : calloc(nr_dag, sizeof(*dist));
         uint32_t *max_sink =
            nr_dag <= ARRAY_SIZE(stack_sink)
               ? stack_sink
               : malloc(nr_dag * sizeof(*max_sink));
         uint64_t *sink_bits =
            dev_load_slice
               ? (nr_dag <= ARRAY_SIZE(stack_sink_bits)
                     ? stack_sink_bits
                     : calloc(nr_dag, sizeof(*stack_sink_bits)))
               : NULL;
         struct tex_slice_key *keys =
            nr_tex <= ARRAY_SIZE(stack_keys)
               ? stack_keys
               : malloc(nr_tex * sizeof(*keys));
         bool *is_nontex =
            nr_dag <= ARRAY_SIZE(stack_nontex)
               ? stack_nontex
               : calloc(nr_dag, sizeof(*is_nontex));

         if (dist && max_sink && keys && is_nontex &&
             (!dev_load_slice || sink_bits)) {
            if (dist == stack_dist)
               memset(stack_dist, 0, nr_dag * sizeof(*dist));
            if (sink_bits == stack_sink_bits)
               memset(stack_sink_bits, 0, nr_dag * sizeof(*sink_bits));
            if (is_nontex == stack_nontex)
               memset(stack_nontex, 0, nr_dag * sizeof(*is_nontex));
            for (unsigned u = 0; u < nr_dag; ++u)
               max_sink[u] = u;

            unsigned sink_id = 0;
            for (unsigned u = nr_dag; u > 0; --u) {
               const unsigned idx = u - 1;
               const agx_instr *I = nodes[idx]->instr;
               const uint32_t du = dist[idx] + 1;
               const uint32_t ms = max_sink[idx];
               if (sink_bits && sink_bits[idx] == 0)
                  sink_bits[idx] = BITFIELD64_BIT(sink_id++ & 63u);
               const uint64_t sb = sink_bits ? sink_bits[idx] : 0;
               agx_foreach_ssa_src(I, src) {
                  const unsigned v = I->src[src].value;
                  struct sched_node *def = s->def_node[v];
                  if (def && def->index < nr_dag) {
                     const unsigned vi = def->index;
                     if (du > dist[vi])
                        dist[vi] = du;
                     if (ms > max_sink[vi])
                        max_sink[vi] = ms;
                     if (sink_bits)
                        sink_bits[vi] |= sb;
                  }
               }
            }

            unsigned fanout_limit = UINT_MAX;
            if (dev_load_slice) {
               unsigned hist[65] = {0};
               for (unsigned u = 0; u < nr_dag; ++u) {
                  if (is_pressure_wide_dev_load(nodes[u]->instr, min_dev_width16)) {
                     unsigned fo = util_bitcount64(sink_bits[u]);
                     if (fo > 0)
                        hist[MIN2(fo, 64u)]++;
                  }
               }
               unsigned acc = 0;
               for (unsigned fo = 1; fo <= 64; ++fo) {
                  acc += hist[fo];
                  if (acc >= 4) {
                     fanout_limit = fo;
                     break;
                  }
               }
            }

            unsigned k = 0;
            for (unsigned u = 0; u < nr_dag; ++u) {
               const bool anchor =
                  slice_mode == PRESSURE_SLICE_TEX
                     ? is_pressure_tex_read(nodes[u]->instr)
                     : (is_pressure_wide_dev_load(nodes[u]->instr, min_dev_width16) &&
                        util_bitcount64(sink_bits[u]) <= fanout_limit);
               if (anchor) {
                  nodes[u]->slice_anchor = true;
                  keys[k++] = (struct tex_slice_key){
                     .max_sink = max_sink[u],
                     .dist = dist[u],
                     .node_index = u,
                  };
               }
            }
            int32_t k_col_stride = 0;
            if (k >= 4) {
               qsort(keys, k, sizeof(*keys), cmp_tex_slice_key);
               if (k_slice_mode) {
                  /* Group anchors by column (max_sink, sink_bits), order each
                   * column's loads by (index base, byte offset, SSA id) in
                   * K_PAIR/K_SINGLE (or by topological reduction distance
                   * first in K_COL4/K_DIST_SINGLE to match split-nibble
                   * subtile chains like (+64B, +0B) in iq4_xs and (+16B, +0B)
                   * in nvfp4), and transpose (col, pos) into (pos / pair_div,
                   * col / col_batch). In K_COL4/K_DIST_SINGLE, reserve slot 0
                   * of each K-subtile for shared intra-subtile producers
                   * (decoded A weights) so column B loads do not sit live
                   * across A decoding. */
                  const unsigned pair_div =
                     slice_mode == PRESSURE_SLICE_DEV_LOAD_K_PAIR ? 2u : 1u;
                  const unsigned col_batch =
                     slice_mode == PRESSURE_SLICE_DEV_LOAD_K_COL4 ? 4u : 1u;
                  unsigned nr_cols = 0;
                  for (unsigned r = 0; r < k; ++r) {
                     if (r == 0 ||
                         keys[r].max_sink != keys[r - 1].max_sink ||
                         sink_bits[keys[r].node_index] !=
                            sink_bits[keys[r - 1].node_index])
                        nr_cols++;
                  }
                  const unsigned nr_col_groups =
                     (nr_cols + col_batch - 1u) / col_batch;
                  const unsigned stride =
                     k_dist_mode ? (nr_col_groups + 1u) : nr_cols;
                  k_col_stride = k_dist_mode ? (int32_t)stride : 0;
                  unsigned col_id = 0;
                  unsigned r = 0;
                  while (r < k) {
                     unsigned end = r + 1;
                     while (end < k &&
                            keys[end].max_sink == keys[r].max_sink &&
                            sink_bits[keys[end].node_index] ==
                               sink_bits[keys[r].node_index])
                        end++;
                     for (unsigned i = r + 1; i < end; ++i) {
                        struct tex_slice_key tmp = keys[i];
                        const agx_instr *ti = nodes[tmp.node_index]->instr;
                        unsigned j = i;
                        while (j > r &&
                               (k_dist_mode
                                   ? (tmp.dist > keys[j - 1].dist ||
                                      (tmp.dist == keys[j - 1].dist &&
                                       dev_load_k_order_less(
                                          ti, nodes[keys[j - 1].node_index]->instr)))
                                   : dev_load_k_order_less(
                                        ti, nodes[keys[j - 1].node_index]->instr))) {
                           keys[j] = keys[j - 1];
                           j--;
                        }
                        keys[j] = tmp;
                     }
                     const unsigned col_slot =
                        k_dist_mode ? (col_id / col_batch + 1u) : col_id;
                     for (unsigned i = r; i < end; ++i) {
                        const unsigned k_group = (i - r) / pair_div;
                        nodes[keys[i].node_index]->tex_slice =
                           (int32_t)(k_group * stride + col_slot);
                     }
                     col_id++;
                     r = end;
                  }
               } else if (slice_batch_loads) {
                  int32_t group_rank = 0;
                  for (unsigned r = 0; r < k; ++r) {
                     if (r > 0 &&
                         (keys[r].max_sink != keys[r - 1].max_sink ||
                          sink_bits[keys[r].node_index] !=
                             sink_bits[keys[r - 1].node_index]))
                        group_rank++;
                     nodes[keys[r].node_index]->tex_slice = group_rank;
                  }
               } else {
                  for (unsigned r = 0; r < k; ++r)
                     nodes[keys[r].node_index]->tex_slice = (int32_t)r;
               }

               for (unsigned u = 0; u < nr_dag; ++u) {
                  struct sched_node *nu = nodes[u];
                  int32_t su = nu->tex_slice;
                  util_dynarray_foreach(&nu->dag.edges, struct dag_edge, e) {
                     struct sched_node *nv = (struct sched_node *)e->child;
                     if (nv->index < nr_dag && nv->tex_slice > su)
                        su = nv->tex_slice;
                  }
                  nu->tex_slice = su;
                  is_nontex[u] = su < 0;
               }

               for (unsigned u = nr_dag; u > 0; --u) {
                  struct sched_node *nu = nodes[u - 1];
                  const int32_t su = nu->tex_slice;
                  if (su < 0)
                     continue;
                  util_dynarray_foreach(&nu->dag.edges, struct dag_edge, e) {
                     struct sched_node *nv = (struct sched_node *)e->child;
                     if (nv->index >= nr_dag || !is_nontex[nv->index])
                        continue;
                     if (nv->tex_slice < 0) {
                        nv->tex_slice = su;
                     } else if (k_col_stride > 0 && su != nv->tex_slice &&
                                (su / k_col_stride) ==
                                   (nv->tex_slice / k_col_stride)) {
                        nv->tex_slice = (su / k_col_stride) * k_col_stride;
                     } else if (su < nv->tex_slice) {
                        nv->tex_slice = su;
                     }
                  }
               }
            } else {
               tex_slice = false;
            }
         } else {
            complete = false;
            tex_slice = false;
         }

         if (is_nontex != stack_nontex)
            free(is_nontex);
         if (keys != stack_keys)
            free(keys);
         if (sink_bits && sink_bits != stack_sink_bits)
            free(sink_bits);
         if (max_sink != stack_sink)
            free(max_sink);
         if (dist != stack_dist)
            free(dist);
      } else {
         tex_slice = false;
      }
   }

   struct sched_node *stack_schedule[256];
   struct sched_node **schedule =
      nr_dag <= ARRAY_SIZE(stack_schedule)
         ? stack_schedule
         : malloc(nr_dag * sizeof(struct sched_node *));
   if (!schedule) {
      clear_block_live(s->live, block, ctx->alloc);
      return PRESSURE_INCOMPLETE;
   }
   unsigned nr_ins = 0;

   /* Long reductions can leave thousands of producers ready at once.
    * Reuse the now-dead block order as an indexed heap. Small blocks and
    * producer-sensitive varying stores keep the direct scan.
    */
   s->ready = !defer_vary_store ? all_nodes->data : NULL;
   s->nr_ready = s->next_ready = 0;
   s->lifo_collect = lifo_collect;
   s->tex_slice = tex_slice;
   s->slice_batch_loads = tex_slice && slice_batch_loads;

   while (s->nr_ready || !list_is_empty(&s->dag->heads)) {
      struct sched_node *node = choose_instr(s);
      assert(node->delta == calculate_pressure_delta_dense(node->instr, s->live));
      pressure += node->delta;
      max_pressure = MAX2(pressure, max_pressure);
      if (break_peak_ties && live_out_halves + pressure > spill_budget)
         sched_excess += (int64_t)(live_out_halves + pressure - spill_budget);
      dag_prune_head(s->dag, &node->dag);

      schedule[nr_ins++] = node;
      sched_apply_instr(s, node->instr);
   }

   clear_block_live(s->live, block, ctx->alloc);

   const signed growth = max_pressure - orig_max_pressure;
   const signed peak = live_out_halves + max_pressure;
   const bool compact =
      !defer_live_in && !tex_slice && !lifo_collect && break_peak_ties &&
      !orig_excess && !sched_excess && (growth == 0 || growth == 2) &&
      compact_fragment_order(ctx, block, nr_dag, live_out_halves, end_pressure,
                             peak, growth);

   if (out_peak)
      *out_peak = compact ? peak :
                  live_out_halves + MIN2(orig_max_pressure, max_pressure);

   /* Prefer lower peak pressure, then lower integrated spill-budget excess.
    * When neither order exceeds the budget, account for fragment copies.
    */
   const bool improved =
      defer_live_in || tex_slice || defer_vary_store || compact || growth < 0 ||
      (!lifo_collect && break_peak_ties && !growth &&
       (sched_excess < orig_excess ||
        (!orig_excess && !sched_excess &&
         projective_tail(ctx, block, nr_dag, end_pressure, peak))));
   if (!improved) {
      if (schedule != stack_schedule)
         free(schedule);
      return PRESSURE_UNCHANGED;
   }

   /* Apply the schedule */
   for (unsigned i = 0; i < nr_ins; ++i) {
      agx_remove_instruction(schedule[i]->instr);
      list_add(&schedule[i]->instr->link, &block->instructions);
   }

   if (schedule != stack_schedule)
      free(schedule);

   return complete ? PRESSURE_APPLIED : PRESSURE_INCOMPLETE;
}

/* Top-down LIFO pressure schedule on the reversed dependency DAG.
 *
 * Bottom-up scheduling drains fan-in trees well, but on wide fan-out DAGs
 * (where shared producers feed multiple independent state chains) every
 * bottom-up root order can keep multiple chains live simultaneously. Walking
 * forward with LIFO tie-breaking on pressure delta drains one chain before
 * opening the next. Invoked only as a fallback on blocks that still exceed the
 * spill budget after bottom-up scheduling.
 */
static bool
pressure_schedule_block_topdown(agx_context *ctx, agx_block *block,
                                struct sched_ctx *s,
                                struct util_dynarray *all_nodes,
                                signed *out_peak)
{
   const unsigned nr_dag =
      util_dynarray_num_elements(all_nodes, struct sched_node *);
   if (nr_dag <= 1)
      return false;

   struct sched_node **nodes = all_nodes->data;

   unsigned total_edges = 0;
   for (unsigned u = 0; u < nr_dag; ++u)
      total_edges +=
         util_dynarray_num_elements(&nodes[u]->dag.edges, struct dag_edge);

   unsigned *indeg = calloc(nr_dag, sizeof(*indeg));
   unsigned *succ_cnt = calloc(nr_dag, sizeof(*succ_cnt));
   unsigned *succ_off = malloc((nr_dag + 1) * sizeof(*succ_off));
   unsigned *succ_idx = total_edges ? malloc(total_edges * sizeof(*succ_idx)) : NULL;
   unsigned *dist = calloc(nr_dag, sizeof(*dist));
   unsigned *rem_uses = calloc(ctx->alloc, sizeof(*rem_uses));
   unsigned *ready = malloc(nr_dag * sizeof(*ready));
   unsigned *ready_step = malloc(nr_dag * sizeof(*ready_step));
   struct sched_node **schedule = malloc(nr_dag * sizeof(*schedule));
   if (!indeg || !succ_cnt || !succ_off || (total_edges && !succ_idx) ||
       !dist || !rem_uses || !ready || !ready_step || !schedule) {
      free(indeg);
      free(succ_cnt);
      free(succ_off);
      free(succ_idx);
      free(dist);
      free(rem_uses);
      free(ready);
      free(ready_step);
      free(schedule);
      return false;
   }

   /* Reverse bottom-up edges (after -> before) into execution order
    * (before -> after). */
   for (unsigned u = 0; u < nr_dag; ++u) {
      util_dynarray_foreach(&nodes[u]->dag.edges, struct dag_edge, e) {
         struct sched_node *pred = (struct sched_node *)e->child;
         assert(pred->index < nr_dag);
         succ_cnt[pred->index]++;
         indeg[u]++;
      }
   }

   succ_off[0] = 0;
   for (unsigned u = 0; u < nr_dag; ++u) {
      succ_off[u + 1] = succ_off[u] + succ_cnt[u];
      succ_cnt[u] = 0;
   }
   for (unsigned u = 0; u < nr_dag; ++u) {
      util_dynarray_foreach(&nodes[u]->dag.edges, struct dag_edge, e) {
         struct sched_node *pred = (struct sched_node *)e->child;
         const unsigned p = pred->index;
         succ_idx[succ_off[p] + succ_cnt[p]++] = u;
      }
   }

   /* Longest distance to any sink in execution order: nodes are already in
    * valid program (topological) order, so one reverse pass suffices. */
   for (unsigned u = nr_dag; u-- > 0;) {
      unsigned d = 0;
      for (unsigned e = succ_off[u]; e < succ_off[u + 1]; ++e) {
         const unsigned w = succ_idx[e];
         if (dist[w] + 1 > d)
            d = dist[w] + 1;
      }
      dist[u] = d;
   }

   /* Count remaining SSA uses (live-out + tail after logical end + DAG body). */
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      if (v < ctx->alloc)
         rem_uses[v]++;
   }
   unsigned seen = 0;
   agx_foreach_instr_in_block(block, I) {
      if (seen++ < nr_dag)
         continue;
      agx_foreach_ssa_src(I, src) {
         if (I->src[src].value < ctx->alloc)
            rem_uses[I->src[src].value]++;
      }
   }
   for (unsigned u = 0; u < nr_dag; ++u) {
      const agx_instr *I = nodes[u]->instr;
      agx_foreach_ssa_src(I, src) {
         if (I->src[src].value < ctx->alloc)
            rem_uses[I->src[src].value]++;
      }
   }

   signed cur_pressure = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, v) {
      if (v < ctx->alloc && rem_uses[v] > 0)
         cur_pressure += s->def_size[v];
   }
   signed max_pressure = cur_pressure;

   unsigned nr_ready = 0;
   for (unsigned u = 0; u < nr_dag; ++u) {
      if (indeg[u] == 0) {
         ready[nr_ready++] = u;
         ready_step[u] = 0;
      }
   }

   unsigned step = 1;
   unsigned nr_ins = 0;
   while (nr_ready > 0) {
      unsigned best_pos = 0;
      int32_t best_delta = INT32_MAX;
      unsigned best_step = 0;
      unsigned best_dist = 0;

      for (unsigned r = 0; r < nr_ready; ++r) {
         const unsigned u = ready[r];
         const agx_instr *I = nodes[u]->instr;
         int32_t delta = 0;

         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v < ctx->alloc && rem_uses[v] > 0)
               delta += s->def_size[v];
         }
         agx_foreach_ssa_src(I, src) {
            const unsigned v = I->src[src].value;
            if (v >= ctx->alloc)
               continue;
            bool dup = false;
            for (unsigned prev = 0; prev < src; ++prev) {
               if (I->src[prev].type == AGX_INDEX_NORMAL &&
                   I->src[prev].value == v) {
                  dup = true;
                  break;
               }
            }
            if (dup)
               continue;
            unsigned occ = 1;
            for (unsigned nxt = src + 1; nxt < I->nr_srcs; ++nxt) {
               if (I->src[nxt].type == AGX_INDEX_NORMAL &&
                   I->src[nxt].value == v)
                  occ++;
            }
            if (rem_uses[v] == occ)
               delta -= s->def_size[v];
         }

         const unsigned st = ready_step[u];
         const unsigned du = dist[u];
         if (delta < best_delta ||
             (delta == best_delta &&
              (st > best_step || (st == best_step && du > best_dist)))) {
            best_delta = delta;
            best_step = st;
            best_dist = du;
            best_pos = r;
         }
      }

      const unsigned u = ready[best_pos];
      ready[best_pos] = ready[--nr_ready];
      schedule[nr_ins++] = nodes[u];

      const agx_instr *I = nodes[u]->instr;
      signed transient = 0;
      agx_foreach_ssa_dest(I, d) {
         const unsigned v = I->dest[d].value;
         if (v < ctx->alloc)
            transient += s->def_size[v];
      }
      max_pressure = MAX2(max_pressure, cur_pressure + transient);
      cur_pressure += best_delta;
      max_pressure = MAX2(max_pressure, cur_pressure);

      agx_foreach_ssa_src(I, src) {
         const unsigned v = I->src[src].value;
         if (v < ctx->alloc && rem_uses[v] > 0)
            rem_uses[v]--;
      }

      const unsigned cur_step = step++;
      const unsigned start = succ_off[u];
      const unsigned end = succ_off[u + 1];
      for (unsigned e = start; e < end; ++e) {
         const unsigned w = succ_idx[e];
         assert(indeg[w] > 0);
         if (--indeg[w] == 0) {
            ready[nr_ready++] = w;
            ready_step[w] = cur_step;
         }
      }
   }

   assert(nr_ins == nr_dag);
   for (unsigned i = nr_dag; i-- > 0;) {
      agx_remove_instruction(schedule[i]->instr);
      list_add(&schedule[i]->instr->link, &block->instructions);
   }

   if (out_peak)
      *out_peak = max_pressure;

   free(indeg);
   free(succ_cnt);
   free(succ_off);
   free(succ_idx);
   free(dist);
   free(rem_uses);
   free(ready);
   free(ready_step);
   free(schedule);
   return true;
}

static int64_t
block_remat_excess(const agx_context *ctx, const agx_block *block,
                   const uint8_t *weight16, signed budget, BITSET_WORD *live)
{
   signed cur = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      cur += weight16[v];
   }
   int64_t excess = cur > budget ? (int64_t)(cur - budget) : 0;
   agx_foreach_instr_in_block_rev(block, I) {
      agx_foreach_ssa_dest(I, d) {
         const unsigned v = I->dest[d].value;
         if (BITSET_TEST(live, v)) {
            BITSET_CLEAR(live, v);
            cur -= weight16[v];
         }
      }
      agx_foreach_ssa_src(I, s) {
         const unsigned v = I->src[s].value;
         if (!BITSET_TEST(live, v)) {
            BITSET_SET(live, v);
            cur += weight16[v];
         }
      }
      if (cur > budget)
         excess += (int64_t)(cur - budget);
   }
   clear_block_live(live, block, ctx->alloc);
   return excess;
}

/* The combined sampler LOD is materialized during instruction selection,
 * after NIR LICM. When multiple samples reuse the same immutable uniform,
 * pack it once on entry, before scheduling and liveness analysis.
 */
static void
hoist_sample_lod(agx_block *header)
{
   if (!header->loop_header || !header->index)
      return;

   agx_block *pre = agx_prev_block(header);
   if (pre->successors[0] != header || pre->successors[1])
      return;

   agx_foreach_predecessor(header, pred) {
      if (*pred != pre && (*pred)->index < header->index)
         return;
   }

   agx_instr *prev = NULL, *lod = NULL, *mov = NULL;
   unsigned samples = 0;
   agx_foreach_instr_in_block(header, I) {
      if (I->op == AGX_OPCODE_PACK_SAMPLER_LOD_AGX3) {
         if (lod || !prev || prev->op != AGX_OPCODE_MOV ||
             prev->src[0].type != AGX_INDEX_UNIFORM ||
             prev->dest[0].type != AGX_INDEX_NORMAL ||
             I->dest[0].type != AGX_INDEX_NORMAL ||
             !agx_is_equiv(I->src[0], prev->dest[0]))
            return;

         lod = I;
         mov = prev;
      }

      if (lod && I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          agx_is_equiv(I->src[1], lod->dest[0]))
         samples++;

      prev = I;
   }

   if (samples >= 4) {
      agx_cursor pos = agx_after_block_logical(pre);
      agx_remove_instruction(mov);
      agx_remove_instruction(lod);
      agx_builder_insert(&pos, mov);
      agx_builder_insert(&pos, lod);
   }
}

void
agx_pressure_schedule(agx_context *ctx)
{
   void *memctx = ralloc_context(ctx);
   struct sched_dag_state dag_state = {0};

   bool native_uniforms = false;
   agx_foreach_instr_global(ctx, I) {
      native_uniforms |= native_uniform_write(I) ||
                         I->op == AGX_OPCODE_UNIFORM_STORE;
   }

   if (!native_uniforms && !ctx->is_preamble && ctx->loop_count &&
       ctx->stage == MESA_SHADER_COMPUTE && ctx->key && !ctx->key->is_helper &&
       ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) {
      agx_foreach_block(ctx, block)
         hoist_sample_lod(block);
   }

   agx_compute_liveness(ctx);
   BITSET_DECLARE(stack_live, 4096);
   BITSET_WORD *live;
   if (ctx->alloc <= 4096) {
      memset(stack_live, 0, BITSET_BYTES(ctx->alloc));
      live = stack_live;
   } else {
      live = BITSET_CALLOC(ctx->alloc);
   }
   struct sched_node *stack_def_node[1024];
   uint8_t stack_def_size[1024];
   int32_t stack_use_head[1024];
   struct sched_node **def_node =
      ctx->alloc <= ARRAY_SIZE(stack_def_node)
         ? stack_def_node
         : calloc(ctx->alloc, sizeof(*def_node));
   uint8_t *def_size = ctx->alloc <= ARRAY_SIZE(stack_def_size)
                          ? stack_def_size
                          : calloc(ctx->alloc, sizeof(*def_size));
   int32_t *use_head = ctx->alloc <= ARRAY_SIZE(stack_use_head)
                          ? stack_use_head
                          : malloc(ctx->alloc * sizeof(*use_head));
   if (!live || !def_node || !def_size || !use_head) {
      if (use_head != stack_use_head)
         free(use_head);
      if (def_size != stack_def_size)
         free(def_size);
      if (def_node != stack_def_node)
         free(def_node);
      if (live != stack_live)
         free(live);
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_src(I, s)
            I->src[s].kill = false;
      }
      ralloc_free(memctx);
      return;
   }
   if (def_node == stack_def_node)
      memset(stack_def_node, 0, ctx->alloc * sizeof(*def_node));
   if (def_size == stack_def_size)
      memset(stack_def_size, 0, ctx->alloc * sizeof(*def_size));
   uint64_t total_ra_halves = 0;
   uint64_t max_floor = 0;
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         const uint8_t sz = agx_index_size_16(I->dest[d]);
         def_size[I->dest[d].value] = sz;
         total_ra_halves += util_next_power_of_two(sz);
      }
      if (I->op == AGX_OPCODE_PRELOAD) {
         uint64_t floor =
            (uint64_t)I->src[0].value + agx_size_align_16(I->src[0].size);
         max_floor = MAX2(max_floor, floor);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         uint64_t floor =
            (uint64_t)I->imm + agx_size_align_16(I->src[0].size);
         max_floor = MAX2(max_floor, floor);
      }
   }
   memset(use_head, -1, ctx->alloc * sizeof(*use_head));
   struct util_dynarray use_pool = UTIL_DYNARRAY_INIT;
   struct util_dynarray all_nodes;
   struct util_dynarray touched_defs = UTIL_DYNARRAY_INIT;
   struct util_dynarray touched_uses = UTIL_DYNARRAY_INIT;

   struct sched_ctx sctx = {
      .live = live,
      .def_node = def_node,
      .def_size = def_size,
      .use_head = use_head,
      .use_pool = &use_pool,
      .touched_defs = &touched_defs,
      .touched_uses = &touched_uses,
   };

   const bool is_agx3 =
      ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding);
   const bool has_spill_budget = ctx->key && !ctx->is_preamble;
   const signed spill_budget =
      is_agx3 ? (signed)agx_ilp_effective_register_budget(ctx)
              : (has_spill_budget ? (signed)agx_remat_register_budget(ctx) : 0);
   const signed pressure_budget =
      (is_agx3 && ctx->stage == MESA_SHADER_VERTEX &&
       ctx->early_vertex_outputs && ctx->occupancy_remat_cap > 0 &&
       ctx->m5_dense_sample_cap == 0)
         ? MIN2(spill_budget, (signed)ctx->occupancy_remat_cap)
         : spill_budget;
   const signed ssa_spill_budget =
      has_spill_budget ? pressure_budget - ilp_ra_reserved_halves(ctx) : 0;

   const unsigned nr_blocks = ctx->num_blocks;
   bool stack_block_has_matmad[128];
   bool *block_has_matmad = NULL;
   if (is_agx3 && !ctx->is_preamble && nr_blocks) {
      if (nr_blocks <= ARRAY_SIZE(stack_block_has_matmad)) {
         memset(stack_block_has_matmad, 0,
                nr_blocks * sizeof(*block_has_matmad));
         block_has_matmad = stack_block_has_matmad;
      } else {
         block_has_matmad = calloc(nr_blocks, sizeof(*block_has_matmad));
      }
   }
   uint8_t *ra_size16 = NULL;
   uint8_t *remat_size16 = NULL;
   signed program_peak = 0;

   agx_foreach_block(ctx, block) {
      block->dev_load_sliced = false;
      if (list_is_empty(&block->instructions) ||
          list_is_singular(&block->instructions))
         continue;

      bool has_matmad = false;
      if (is_agx3) {
         agx_foreach_instr_in_block(block, I) {
            if (I->op == AGX_OPCODE_MATMAD16_AGX3 ||
                I->op == AGX_OPCODE_MATMAD8_AGX3) {
               has_matmad = true;
               break;
            }
         }
      }
      if (block_has_matmad && block->index < nr_blocks)
         block_has_matmad[block->index] = has_matmad;

      const bool early_vary = is_early_vary_block(ctx, block);
      if (early_vary) {
         if (!ra_size16 || !remat_size16) {
            free(ra_size16);
            free(remat_size16);
            ra_size16 = calloc(ctx->alloc, sizeof(*ra_size16));
            remat_size16 = calloc(ctx->alloc, sizeof(*remat_size16));
            if (ra_size16 && remat_size16) {
               agx_foreach_instr_global(ctx, I) {
                  const bool is_remat =
                     I->op == AGX_OPCODE_MOV_IMM ||
                     (!native_uniforms && agx_can_rematerialize_uniform(ctx, I));
                  agx_foreach_ssa_dest(I, d) {
                     const unsigned v = I->dest[d].value;
                     const uint8_t w =
                        util_next_power_of_two(agx_index_size_16(I->dest[d]));
                     ra_size16[v] = w;
                     remat_size16[v] = is_remat ? 0 : w;
                  }
               }
            }
         }
         const signed early_budget =
            ctx->occupancy_remat_cap ? (signed)ctx->occupancy_remat_cap
                                     : spill_budget;
         unsigned nr_orig = 0;
         agx_instr **orig_order =
            (ra_size16 && remat_size16) ? save_block_order(block, &nr_orig) : NULL;
         if (orig_order) {
            signed best_ra =
               ilp_block_ra_demand_live(ctx, block, ra_size16, live);
            signed best_remat =
               ilp_block_ra_demand_live(ctx, block, remat_size16, live);
            signed best_peak = best_ra;
            agx_instr **best_order = NULL;
            unsigned best_nr = 0;

            static const struct {
               bool reorder;
               bool lifo;
            } early_modes[4] = {
               {false, false},
               {false, true},
               {true, false},
               {true, true},
            };
            for (unsigned m = 0; m < ARRAY_SIZE(early_modes); ++m) {
               restore_block_order(block, orig_order, nr_orig);
               sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                     &all_nodes, &dag_state, false,
                                     early_modes[m].reorder);
               if (!sctx.dag)
                  continue;
               signed tmp_peak = 0;
               pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                       early_budget, early_modes[m].lifo, false,
                                       PRESSURE_SLICE_NONE, true, &tmp_peak);
               const signed cand_ra =
                  ilp_block_ra_demand_live(ctx, block, ra_size16, live);
               const signed cand_remat =
                  ilp_block_ra_demand_live(ctx, block, remat_size16, live);
               const bool cand_fits =
                  ctx->occupancy_remat_cap > 0 && cand_ra <= early_budget;
               const bool best_fits =
                  ctx->occupancy_remat_cap > 0 && best_ra <= early_budget;
               const bool better =
                  !best_order ||
                  (cand_fits && !best_fits) ||
                  (cand_fits == best_fits &&
                   (cand_ra < best_ra ||
                    (cand_ra == best_ra && cand_remat < best_remat)));
               if (better) {
                  free(best_order);
                  best_order = save_block_order(block, &best_nr);
                  best_ra = cand_ra;
                  best_remat = cand_remat;
                  best_peak = tmp_peak;
               }
            }
            if (best_order) {
               restore_block_order(block, best_order, best_nr);
               free(best_order);
               program_peak = MAX2(program_peak, best_peak);
            } else {
               restore_block_order(block, orig_order, nr_orig);
               program_peak = MAX2(program_peak, best_ra);
            }
            free(orig_order);
            continue;
         }
      }

      sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                            &dag_state, false, has_matmad);
      /* Preserve the original order if a complete dependency graph cannot be
       * built (invalid range or workspace allocation failure). */
      if (!sctx.dag)
         continue;

      signed block_peak = 0;
      const bool break_peak_ties = is_agx3;
      const enum pressure_result initial =
         pressure_schedule_block(ctx, block, &sctx, &all_nodes, break_peak_ties,
                                 pressure_budget, false, false,
                                 PRESSURE_SLICE_NONE, false, &block_peak);
      bool same_deps = false;
      bool retry_reorder = !has_matmad;

      /* If a block still exceeds the active register budget and would spill,
       * retry with LIFO collect/texture-sample draining and independent
       * non-coherent load reordering so pressure scheduling can shrink live
       * load ranges before RA. Non-spilling blocks skip these retries. */
      if (has_spill_budget && block_peak > pressure_budget) {
         sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                               &dag_state, false, has_matmad);
         if (sctx.dag) {
            const enum pressure_result lifo =
               pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                       pressure_budget, true, false,
                                       PRESSURE_SLICE_NONE, false, &block_peak);

            /* Without independent loads, the pending lists stay empty and
             * reordering cannot change an edge. Both retries would repeat
             * their earlier objective only if the first used peak ties and
             * neither attempt applied a schedule or failed.
             */
            if (retry_reorder && block_peak > pressure_budget &&
                ctx->stage == MESA_SHADER_COMPUTE) {
               same_deps = !has_independent_load_candidate(block);
               if (same_deps && break_peak_ties &&
                   initial == PRESSURE_UNCHANGED && lifo == PRESSURE_UNCHANGED)
                  retry_reorder = false;
            }
         }
      }
      if (has_spill_budget && retry_reorder && block_peak > pressure_budget) {
         sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                               &dag_state, false, true);
         if (sctx.dag)
            pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                    pressure_budget, false, false,
                                    PRESSURE_SLICE_NONE, false, &block_peak);
         if (block_peak > pressure_budget) {
            sctx.dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                                  &dag_state, false, true);
            if (sctx.dag)
               pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                       pressure_budget, true, false,
                                       PRESSURE_SLICE_NONE, false, &block_peak);
         }
      }

      if (has_spill_budget && block_peak > ssa_spill_budget &&
          (!ra_size16 || !remat_size16)) {
         free(ra_size16);
         free(remat_size16);
         ra_size16 = calloc(ctx->alloc, sizeof(*ra_size16));
         remat_size16 = calloc(ctx->alloc, sizeof(*remat_size16));
         if (ra_size16 && remat_size16) {
            agx_foreach_instr_global(ctx, I) {
               const bool is_remat =
                  I->op == AGX_OPCODE_MOV_IMM ||
                  (!native_uniforms && agx_can_rematerialize_uniform(ctx, I));
               agx_foreach_ssa_dest(I, d) {
                  const unsigned v = I->dest[d].value;
                  const uint8_t w =
                     util_next_power_of_two(agx_index_size_16(I->dest[d]));
                  ra_size16[v] = w;
                  remat_size16[v] = is_remat ? 0 : w;
               }
            }
         }
      }

      if (has_spill_budget && block_peak > ssa_spill_budget &&
          ra_size16 && remat_size16) {
         signed best_remat =
            ilp_block_ra_demand_live(ctx, block, remat_size16, live);
         unsigned nr_orig = 0;
         agx_instr **orig_order =
            (block_peak > pressure_budget || best_remat > pressure_budget)
               ? save_block_order(block, &nr_orig)
               : NULL;
         if (orig_order) {
            int64_t best_excess = block_remat_excess(
               ctx, block, remat_size16, pressure_budget, live);
            signed best_ra =
               ilp_block_ra_demand_live(ctx, block, ra_size16, live);
            signed best_peak = block_peak;
            agx_instr **best_order = NULL;
            unsigned best_nr = 0;

            for (unsigned pass = 0; pass < (has_matmad ? 1u : 2u); ++pass) {
               const bool reorder = pass == 1 || has_matmad;
               restore_block_order(block, orig_order, nr_orig);
               sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                     &all_nodes, &dag_state, false, reorder);
               if (!sctx.dag)
                  continue;
               signed tmp_peak = 0;
               const enum pressure_result remat =
                  pressure_schedule_block(ctx, block, &sctx, &all_nodes, true,
                                          pressure_budget, false, true,
                                          PRESSURE_SLICE_NONE, false,
                                          &tmp_peak);
               const signed cand_remat =
                  ilp_block_ra_demand_live(ctx, block, remat_size16, live);
               const int64_t cand_excess = block_remat_excess(
                  ctx, block, remat_size16, pressure_budget, live);
               const signed cand_ra =
                  ilp_block_ra_demand_live(ctx, block, ra_size16, live);
               if (cand_remat < best_remat ||
                   (cand_remat == best_remat &&
                    (cand_excess < best_excess ||
                     (cand_excess == best_excess && cand_ra < best_ra)))) {
                  free(best_order);
                  best_order = save_block_order(block, &best_nr);
                  best_remat = cand_remat;
                  best_excess = cand_excess;
                  best_ra = cand_ra;
                  best_peak = tmp_peak;
                  if (!best_order)
                     continue;
               }

               /* Both remat passes restore orig_order and use the same
                * objective. Keep the retry after an incomplete attempt.
                */
               if (same_deps && remat == PRESSURE_APPLIED)
                  break;
            }

            if (best_remat > pressure_budget) {
               unsigned nr_tex = 0;
               unsigned nr_wide_dev = 0;
               agx_foreach_instr_in_block(block, I) {
                  if (instr_after_logical_end(I))
                     break;
                  if (is_pressure_tex_read(I))
                     nr_tex++;
                  else if (is_pressure_wide_dev_load(I, 4))
                     nr_wide_dev++;
               }
               if (nr_tex >= 4) {
                  restore_block_order(block, orig_order, nr_orig);
                  sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                        &all_nodes, &dag_state, false, true);
                  if (sctx.dag) {
                     signed tmp_peak = 0;
                     pressure_schedule_block(ctx, block, &sctx, &all_nodes,
                                             true, pressure_budget, true, false,
                                             PRESSURE_SLICE_TEX, false,
                                             &tmp_peak);
                     const signed cand_remat =
                        ilp_block_ra_demand_live(ctx, block, remat_size16, live);
                     const int64_t cand_excess = block_remat_excess(
                        ctx, block, remat_size16, pressure_budget, live);
                     const signed cand_ra =
                        ilp_block_ra_demand_live(ctx, block, ra_size16, live);
                     if (cand_remat < best_remat ||
                         (cand_remat == best_remat &&
                          (cand_excess < best_excess ||
                           (cand_excess == best_excess && cand_ra < best_ra)))) {
                        free(best_order);
                        best_order = save_block_order(block, &best_nr);
                        best_remat = cand_remat;
                        best_excess = cand_excess;
                        best_ra = cand_ra;
                        best_peak = tmp_peak;
                     }
                  }
               }
               /* Wide device-load slicing serializes independent output columns
                * to collapse peak pressure, so only invoke it when non-remat
                * demand exceeds pressure_budget by more than the 24-half
                * window that agx_remat_high_pressure_chains() and RA can
                * absorb without spilling. First try column-batched slicing so
                * all loads feeding one reduction group issue back-to-back
                * (preserving memory-level parallelism). If column batching
                * still exceeds the 24-half remat window (e.g. 4-row quantized
                * GEMM where decoded A weights across all K-subtiles overflow
                * registers), try K-subtile-major slicing (paired loads first,
                * then single-load when > 32 halves over budget), falling back
                * to per-load column slicing only if demand still exceeds
                * budget. */
               if (best_remat > pressure_budget + 24 &&
                   ctx->stage == MESA_SHADER_COMPUTE && nr_wide_dev >= 4) {
                  const enum pressure_slice_mode dev_modes[6] = {
                     PRESSURE_SLICE_DEV_LOAD_BATCH,
                     PRESSURE_SLICE_DEV_LOAD_K_PAIR,
                     PRESSURE_SLICE_DEV_LOAD_K_COL4,
                     PRESSURE_SLICE_DEV_LOAD_K_DIST_SINGLE,
                     PRESSURE_SLICE_DEV_LOAD_K_SINGLE,
                     PRESSURE_SLICE_DEV_LOAD,
                  };
                  for (unsigned dm = 0;
                       dm < ARRAY_SIZE(dev_modes) && best_remat > pressure_budget;
                       ++dm) {
                     const bool is_k_dist =
                        dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_COL4 ||
                        dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_DIST_SINGLE;
                     const bool is_k_slice =
                        dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_PAIR ||
                        is_k_dist ||
                        dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_SINGLE;
                     if (is_k_slice && ctx->key && ctx->key->fast_compile)
                        continue;
                     if ((dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_PAIR ||
                          is_k_dist) &&
                         best_remat <= pressure_budget + 24)
                        continue;
                     if (dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_SINGLE &&
                         best_remat <= pressure_budget + 32)
                        continue;
                     restore_block_order(block, orig_order, nr_orig);
                     sctx.dag = create_dag_ex(ctx, block, memctx,
                                              native_uniforms, &all_nodes,
                                              &dag_state, false, true, true);
                     if (!sctx.dag)
                        continue;
                     signed tmp_peak = 0;
                     pressure_schedule_block(ctx, block, &sctx, &all_nodes,
                                             true, pressure_budget, true, false,
                                             dev_modes[dm], false, &tmp_peak);
                     const signed cand_remat =
                        ilp_block_ra_demand_live(ctx, block, remat_size16, live);
                     const int64_t cand_excess = block_remat_excess(
                        ctx, block, remat_size16, pressure_budget, live);
                     const signed cand_ra =
                        ilp_block_ra_demand_live(ctx, block, ra_size16, live);
                     /* K-subtile transposition scatters column accesses across
                      * cache lines, so only adopt it when it brings demand
                      * into the 24-half remat window or cuts demand by at
                      * least 16 halves (two vec4 loads). */
                     const bool k_slice_worthwhile =
                        !is_k_slice ||
                        cand_remat <= pressure_budget + 24 ||
                        cand_remat + 16 <= best_remat;
                     if (k_slice_worthwhile &&
                         (cand_remat < best_remat ||
                          (cand_remat == best_remat &&
                           (cand_excess < best_excess ||
                            (cand_excess == best_excess &&
                             cand_ra < best_ra))))) {
                        free(best_order);
                        best_order = save_block_order(block, &best_nr);
                        best_remat = cand_remat;
                        best_excess = cand_excess;
                        best_ra = cand_ra;
                        best_peak = tmp_peak;
                        block->dev_load_sliced =
                           dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_BATCH ||
                           dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_PAIR ||
                           dev_modes[dm] == PRESSURE_SLICE_DEV_LOAD_K_COL4;
                     }
                  }
               }
            }

            if (best_remat > pressure_budget &&
                ctx->stage == MESA_SHADER_VERTEX) {
               unsigned nr_vary = 0;
               agx_foreach_instr_in_block(block, I) {
                  if (instr_after_logical_end(I))
                     break;
                  if (I->op == AGX_OPCODE_ST_VARY && ++nr_vary >= 16)
                     break;
               }
               if (nr_vary >= 16) {
                  restore_block_order(block, orig_order, nr_orig);
                  sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                        &all_nodes, &dag_state, false, true);
                  if (sctx.dag) {
                     signed tmp_peak = 0;
                     pressure_schedule_block(ctx, block, &sctx, &all_nodes,
                                             true, pressure_budget, true, false,
                                             PRESSURE_SLICE_NONE, true,
                                             &tmp_peak);
                     const signed cand_remat =
                        ilp_block_ra_demand_live(ctx, block, remat_size16, live);
                     const int64_t cand_excess = block_remat_excess(
                        ctx, block, remat_size16, pressure_budget, live);
                     const signed cand_ra =
                        ilp_block_ra_demand_live(ctx, block, ra_size16, live);
                     if (cand_remat < best_remat ||
                         (cand_remat == best_remat &&
                          (cand_excess < best_excess ||
                           (cand_excess == best_excess && cand_ra < best_ra)))) {
                        free(best_order);
                        best_order = save_block_order(block, &best_nr);
                        best_remat = cand_remat;
                        best_excess = cand_excess;
                        best_ra = cand_ra;
                        best_peak = tmp_peak;
                     }
                  }
               }
            }

            if (best_remat > pressure_budget) {
               for (unsigned pass = 0; pass < (has_matmad ? 1u : 2u); ++pass) {
                  const bool reorder = pass == 1 || has_matmad;
                  restore_block_order(block, orig_order, nr_orig);
                  sctx.dag = create_dag(ctx, block, memctx, native_uniforms,
                                        &all_nodes, &dag_state, false, reorder);
                  if (!sctx.dag)
                     continue;
                  signed tmp_peak = 0;
                  if (!pressure_schedule_block_topdown(
                         ctx, block, &sctx, &all_nodes, &tmp_peak))
                     continue;
                  const signed cand_remat =
                     ilp_block_ra_demand_live(ctx, block, remat_size16, live);
                  const int64_t cand_excess = block_remat_excess(
                     ctx, block, remat_size16, pressure_budget, live);
                  const signed cand_ra =
                     ilp_block_ra_demand_live(ctx, block, ra_size16, live);
                  if (cand_remat < best_remat ||
                      (cand_remat == best_remat &&
                       (cand_excess < best_excess ||
                        (cand_excess == best_excess && cand_ra < best_ra)))) {
                     free(best_order);
                     best_order = save_block_order(block, &best_nr);
                     best_remat = cand_remat;
                     best_excess = cand_excess;
                     best_ra = cand_ra;
                     best_peak = tmp_peak;
                     if (!best_order)
                        continue;
                  }
                  if (same_deps)
                     break;
               }
            }

            if (best_order) {
               restore_block_order(block, best_order, best_nr);
               free(best_order);
               block_peak = MIN2(block_peak, best_peak);
            } else {
               restore_block_order(block, orig_order, nr_orig);
            }
            free(orig_order);
         }
      }

      /* On G18G compute, wide multi-column blocks that barely fit below the
       * 248-half spill ceiling can still land in the lowest 384-thread
       * occupancy tier (> 232 halves) by holding all independent columns live
       * at once. Try column-batched wide device-load slicing (preserving full
       * intra-column MLP), then column-batched slicing across compiler-only
       * subgroup-shared barriers for non-spilling 384-thread blocks, and
       * finally K-paired slicing (accounting for in-place coalesced killed
       * splits when no texture bank constraints are present). */
      if (has_spill_budget && ctx->key && agx_is_agx3d(&ctx->key->dev) &&
          !ctx->is_preamble && !ctx->key->is_helper && !ctx->key->fast_compile &&
          ctx->stage == MESA_SHADER_COMPUTE && !has_matmad &&
          block_peak > 232) {
         unsigned nr_wide_dev = 0;
         bool has_subgroup_bar = false;
         bool has_tex = false;
         agx_foreach_instr_in_block(block, I) {
            if (instr_after_logical_end(I))
               break;
            if (is_pressure_wide_dev_load(I, 4))
               nr_wide_dev++;
            else if (I->op == AGX_OPCODE_SCOPED_BARRIER_AGX3 &&
                     I->imm == AGX3_BARRIER_SCOPE_SUBGROUP_SHARED)
               has_subgroup_bar = true;
            else if (is_pressure_tex_read(I))
               has_tex = true;
         }
         if (nr_wide_dev >= 4) {
            if (!ra_size16 && ctx->alloc > 0) {
               ra_size16 = calloc(ctx->alloc, sizeof(*ra_size16));
               if (ra_size16) {
                  agx_foreach_instr_global(ctx, I) {
                     agx_foreach_ssa_dest(I, d) {
                        const unsigned v = I->dest[d].value;
                        if (v < ctx->alloc) {
                           ra_size16[v] = util_next_power_of_two(
                              agx_index_size_16(I->dest[d]));
                        }
                     }
                  }
               }
            }
            if (ra_size16) {
               const signed cur_ra =
                  ilp_block_ra_demand_live(ctx, block, ra_size16, live);
               if (cur_ra > 232) {
                  unsigned nr_orig = 0;
                  agx_instr **orig_order = save_block_order(block, &nr_orig);
                  if (orig_order) {
                     /* Column-batched slicing preserves intra-column cache
                      * locality, so any escape out of the 384-thread tier
                      * (<= 232 halves) pays off. Crossing a subgroup-shared
                      * barrier or K-paired slicing carries extra ordering /
                      * cache-line cost, so require at least a two-tier jump
                      * into >= 512 threads (<= 208 halves). */
                     const struct {
                        enum pressure_slice_mode mode;
                        bool cross_subgroup_shared;
                        bool coalesce_splits;
                        signed target_ra;
                     } rescue_tries[3] = {
                        {PRESSURE_SLICE_DEV_LOAD_BATCH, false, false, 232},
                        {PRESSURE_SLICE_DEV_LOAD_BATCH, true, false, 208},
                        {PRESSURE_SLICE_DEV_LOAD_K_PAIR, false, !has_tex, 208},
                     };
                     bool accepted = false;
                     for (unsigned rm = 0; rm < ARRAY_SIZE(rescue_tries); ++rm) {
                        if (rescue_tries[rm].mode ==
                               PRESSURE_SLICE_DEV_LOAD_BATCH &&
                            block->dev_load_sliced)
                           continue;
                        if (rescue_tries[rm].cross_subgroup_shared &&
                            (!has_subgroup_bar || cur_ra > pressure_budget))
                           continue;
                        restore_block_order(block, orig_order, nr_orig);
                        sctx.dag = create_dag_ex(
                           ctx, block, memctx, native_uniforms, &all_nodes,
                           &dag_state, false, true,
                           rescue_tries[rm].cross_subgroup_shared);
                        if (!sctx.dag)
                           continue;
                        signed tmp_peak = 0;
                        pressure_schedule_block(ctx, block, &sctx, &all_nodes,
                                                true, pressure_budget, true,
                                                false, rescue_tries[rm].mode,
                                                false, &tmp_peak);
                        const signed cand_ra = ilp_block_ra_demand_live_ex(
                           ctx, block, ra_size16, live,
                           rescue_tries[rm].coalesce_splits);
                        if (cand_ra <= rescue_tries[rm].target_ra) {
                           block_peak = MIN2(block_peak, tmp_peak);
                           block->dev_load_sliced = true;
                           accepted = true;
                           break;
                        }
                     }
                     if (!accepted)
                        restore_block_order(block, orig_order, nr_orig);
                     free(orig_order);
                  }
               }
            }
         }
      }

      program_peak = MAX2(program_peak, block_peak);
   }

   /* Occupancy-cliff retry on AGX3: measure exact allocator-compatible demand
    * (including vector power-of-two rounding and rematerializable constants).
    * When the whole shader fits in its active budget but sits above a higher
    * occupancy tier, retry every bottleneck block above that tier. Commit
    * all-or-nothing only when EVERY bottleneck block drops to <= target_tier
    * in exact RA demand without raising non-rematerializable demand. */
   const bool remat_trial = ctx->occupancy_remat_cap > 0;
   const signed cliff_thresh =
      remat_trial ? MIN2((signed)ctx->occupancy_remat_cap, 104) : 104;
   const uint64_t max_ra_bound =
      MAX2((uint64_t)ilp_ra_reserved_halves(ctx) + total_ra_halves, max_floor);
   if (block_has_matmad && program_peak <= spill_budget &&
       (cliff_thresh <= 0 || max_ra_bound > (uint64_t)cliff_thresh)) {
      if (!ra_size16) {
         ra_size16 = calloc(ctx->alloc, sizeof(*ra_size16));
         if (ra_size16) {
            for (unsigned v = 0; v < ctx->alloc; ++v) {
               if (def_size[v])
                  ra_size16[v] = util_next_power_of_two(def_size[v]);
            }
         }
      }

      signed stack_ra_peaks[128];
      signed *ra_peaks =
         nr_blocks <= ARRAY_SIZE(stack_ra_peaks)
            ? stack_ra_peaks
            : calloc(nr_blocks, sizeof(*ra_peaks));
      if (ra_peaks == stack_ra_peaks)
         memset(stack_ra_peaks, 0, nr_blocks * sizeof(*ra_peaks));

      if (ra_size16 && ra_peaks) {
         bool has_loop = false;
         signed prog_ra_peak = 0;
         agx_foreach_block(ctx, block) {
            has_loop |= block->loop_header;
            if (block->index >= nr_blocks)
               continue;
            ra_peaks[block->index] =
               ilp_block_ra_demand_live(ctx, block, ra_size16, live);
            prog_ra_peak = MAX2(prog_ra_peak, ra_peaks[block->index]);
         }

         const bool ra_spill_rescue =
            !remat_trial && spill_budget > 0 && prog_ra_peak > spill_budget;
         const signed raw_target_tier =
            remat_trial && prog_ra_peak > (signed)ctx->occupancy_remat_cap
               ? (signed)ctx->occupancy_remat_cap
               : (ra_spill_rescue
                     ? spill_budget
                     : ((prog_ra_peak > 104 && prog_ra_peak <= spill_budget)
                           ? agx_prev_occupancy_tier_max(prog_ra_peak)
                           : 0));
         /* Leave 4 halves of RA/ILP headroom below the tier top so
          * agx_ilp_schedule keeps its strict step clamp armed instead of
          * falling back to uncapped dynamic growth. */
         const signed target_tier =
            (remat_trial || ra_spill_rescue)
               ? raw_target_tier
               : ((ctx->stage == MESA_SHADER_COMPUTE && raw_target_tier > 4)
                     ? raw_target_tier - 4
                     : raw_target_tier);

         if (target_tier > 0) {
            if (!remat_size16) {
               remat_size16 = calloc(ctx->alloc, sizeof(*remat_size16));
               if (remat_size16) {
                  agx_foreach_instr_global(ctx, I) {
                     const bool is_remat =
                        I->op == AGX_OPCODE_MOV_IMM ||
                        (!native_uniforms &&
                         agx_can_rematerialize_uniform(ctx, I));
                     agx_foreach_ssa_dest(I, d) {
                        const unsigned v = I->dest[d].value;
                        remat_size16[v] = is_remat ? 0 : ra_size16[v];
                     }
                  }
               }
            }

            signed stack_remat_peaks[128];
            signed *remat_peaks =
               nr_blocks <= ARRAY_SIZE(stack_remat_peaks)
                  ? stack_remat_peaks
                  : calloc(nr_blocks, sizeof(*remat_peaks));
            if (remat_peaks == stack_remat_peaks)
               memset(stack_remat_peaks, 0, nr_blocks * sizeof(*remat_peaks));

            if (remat_size16 && remat_peaks) {
               signed prog_remat_peak = 0;
               agx_foreach_block(ctx, block) {
                  if (block->index >= nr_blocks)
                     continue;
                  remat_peaks[block->index] =
                     ilp_block_ra_demand_live(ctx, block, remat_size16, live);
                  prog_remat_peak =
                     MAX2(prog_remat_peak, remat_peaks[block->index]);
               }

               /* Skip when RA's own remat-only occupancy pass already reaches
                * target_tier or better on a loop-free shader. */
               const signed remat_slack =
                  4 + (signed)MAX2(2u, agx_reserved_registers(ctx));
               const bool ra_remat_already_reaches =
                  !remat_trial && !has_loop && !ctx->key->is_helper &&
                  prog_remat_peak + remat_slack <= target_tier;

               if (!ra_remat_already_reaches) {
                  struct saved_blk {
                     agx_block *block;
                     agx_instr **orig;
                     unsigned nr_orig;
                  };
                  struct util_dynarray saved = UTIL_DYNARRAY_INIT;
                  bool all_promoted = true;

                  agx_foreach_block(ctx, block) {
                     if (block->index >= nr_blocks ||
                         ra_peaks[block->index] <= target_tier)
                        continue;

                     const bool has_matmad = block_has_matmad[block->index];
                     const bool early_vary = is_early_vary_block(ctx, block);
                     unsigned nr_tex = 0, nr_dev = 0;
                     agx_foreach_instr_in_block(block, I) {
                        if (is_pressure_tex_read(I))
                           nr_tex++;
                        else if (I->op == AGX_OPCODE_DEVICE_LOAD ||
                                 I->op == AGX_OPCODE_LOCAL_LOAD)
                           nr_dev++;
                     }
                     /* Uncapped dynamic compute sample hoisting in
                      * agx_ilp_schedule() rewrites texture-sample-only compute
                      * blocks immediately after pressure scheduling; avoid
                      * perturbing their pre-ILP order. A pressure-first trial
                      * never runs that uncapped hoist, but the retry shortens
                      * the overlap of the samples, so only do it on request. */
                     if (ctx->stage == MESA_SHADER_COMPUTE &&
                         ctx->sample_sched_mode !=
                            AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES &&
                         nr_tex >= 4 && nr_dev == 0) {
                        ctx->skipped_texture_cliff = true;
                        all_promoted = false;
                        break;
                     }
                     const signed orig_ra = ra_peaks[block->index];
                     const signed orig_remat = remat_peaks[block->index];

                     unsigned nr_orig = 0;
                     agx_instr **orig_order = save_block_order(block, &nr_orig);
                     if (!orig_order) {
                        all_promoted = false;
                        break;
                     }

                     agx_instr **best_order = NULL;
                     unsigned best_nr = 0;
                     signed best_ra = orig_ra;
                     signed best_remat = orig_remat;

                     const struct {
                        bool reorder_loads;
                        bool lifo_collect;
                        bool defer_live_in;
                     } modes[5] = {
                        {has_matmad, true, false},
                        {has_matmad, false, true},
                        {true, false, false},
                        {true, true, false},
                        {true, false, true},
                     };

                     for (unsigned m = 0; m < 5; ++m) {
                        if (m >= 2 && has_matmad)
                           break;
                        restore_block_order(block, orig_order, nr_orig);
                        sctx.dag = create_dag(ctx, block, memctx,
                                              native_uniforms, &all_nodes,
                                              &dag_state, false,
                                              modes[m].reorder_loads);
                        if (!sctx.dag)
                           continue;

                        signed tmp_peak = 0;
                        pressure_schedule_block(
                           ctx, block, &sctx, &all_nodes, true, target_tier,
                           modes[m].lifo_collect, modes[m].defer_live_in,
                           PRESSURE_SLICE_NONE, early_vary, &tmp_peak);
                        const signed cand_ra = ilp_block_ra_demand_live(
                           ctx, block, ra_size16, live);
                        const signed cand_remat = ilp_block_ra_demand_live(
                           ctx, block, remat_size16, live);

                        const bool better =
                           remat_trial
                              ? (cand_ra <= orig_ra &&
                                 (cand_remat < best_remat ||
                                  (cand_remat == best_remat &&
                                   cand_ra < best_ra)))
                              : (cand_ra <= target_tier &&
                                 cand_remat <= orig_remat &&
                                 (cand_ra < best_ra ||
                                  (cand_ra == best_ra &&
                                   cand_remat < best_remat)));
                        if (better) {
                           free(best_order);
                           best_order = save_block_order(block, &best_nr);
                           best_ra = cand_ra;
                           best_remat = cand_remat;
                        }
                     }

                     const bool need_tex_slice =
                        nr_tex >= 4 &&
                        (!best_order ||
                         (remat_trial
                             ? (best_remat > target_tier ||
                                (ctx->sample_sched_mode ==
                                    AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES &&
                                 best_ra > target_tier))
                             : best_ra > target_tier));
                     const bool allow_tex_slice =
                        ra_spill_rescue || ctx->stage != MESA_SHADER_COMPUTE ||
                        ctx->sample_sched_mode ==
                           AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES;
                     if (need_tex_slice && !allow_tex_slice) {
                        ctx->skipped_texture_cliff = true;
                     } else if (need_tex_slice) {
                        restore_block_order(block, orig_order, nr_orig);
                        sctx.dag = create_dag(ctx, block, memctx,
                                              native_uniforms, &all_nodes,
                                              &dag_state, false, true);
                        if (sctx.dag) {
                           signed tmp_peak = 0;
                           pressure_schedule_block(ctx, block, &sctx,
                                                   &all_nodes, true,
                                                   target_tier, true, false,
                                                   PRESSURE_SLICE_TEX, false,
                                                   &tmp_peak);
                           const signed cand_ra = ilp_block_ra_demand_live(
                              ctx, block, ra_size16, live);
                           const signed cand_remat = ilp_block_ra_demand_live(
                              ctx, block, remat_size16, live);

                           /* Accept texture-slice rescheduling only when it
                            * reaches target_tier (avoiding gratuitous
                            * latency-hiding loss when unavoidable live
                            * accumulators prevent crossing up a tier). */
                           const bool better =
                              remat_trial
                                 ? (cand_remat <= target_tier &&
                                    cand_ra <= orig_ra &&
                                    ((ctx->sample_sched_mode ==
                                         AGX_M5_SAMPLE_SCHED_PRESSURE_FIRST_TEXTURES &&
                                      cand_ra <= target_tier &&
                                      best_ra > target_tier) ||
                                     cand_remat < best_remat ||
                                     (cand_remat == best_remat &&
                                      cand_ra < best_ra)))
                                 : (cand_ra <= target_tier &&
                                    cand_remat <= orig_remat &&
                                    (cand_ra < best_ra ||
                                     (cand_ra == best_ra &&
                                      cand_remat < best_remat)));
                           if (better) {
                              free(best_order);
                              best_order = save_block_order(block, &best_nr);
                              best_ra = cand_ra;
                              best_remat = cand_remat;
                           }
                        }
                     }

                     /* In a remat trial, best_order may still be above
                      * target_tier. Keep it: agx_remat_high_pressure_chains()
                      * and RA often free the last registers, and only when the
                      * block gets close enough here. If the finished program
                      * misses the tier, agx_compile.c drops the whole trial, so
                      * no overlap is lost for nothing. */
                     if (!best_order) {
                        restore_block_order(block, orig_order, nr_orig);
                        free(orig_order);
                        if (remat_trial)
                           continue;
                        all_promoted = false;
                        break;
                     }

                     restore_block_order(block, best_order, best_nr);
                     free(best_order);
                     struct saved_blk sb = {block, orig_order, nr_orig};
                     util_dynarray_append(&saved, sb);
                  }

                  util_dynarray_foreach(&saved, struct saved_blk, sb) {
                     if (!all_promoted)
                        restore_block_order(sb->block, sb->orig, sb->nr_orig);
                     free(sb->orig);
                  }
                  util_dynarray_fini(&saved);
               }
            }

            if (remat_peaks != stack_remat_peaks)
               free(remat_peaks);
         }
      }

      if (ra_peaks != stack_ra_peaks)
         free(ra_peaks);
   }
   free(ra_size16);
   free(remat_size16);
   if (block_has_matmad != stack_block_has_matmad)
      free(block_has_matmad);

   /* Clean up after liveness analysis */
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   free(sctx.defined_in_dag);
   util_dynarray_fini(&touched_uses);
   util_dynarray_fini(&touched_defs);
   util_dynarray_fini(&use_pool);
   if (use_head != stack_use_head)
      free(use_head);
   if (def_size != stack_def_size)
      free(def_size);
   if (def_node != stack_def_node)
      free(def_node);
   if (live != stack_live)
      free(live);
   if (dag_state.last_write)
      util_dynarray_fini(&dag_state.touched_writes);
   free(dag_state.last_write);
   ralloc_free(memctx);
}

void
agx_ilp_schedule(agx_context *ctx)
{
   agx_ilp_schedule_ex(ctx, false);
}

/*
 * Latency list scheduling for G17P.
 *
 * Measured on Neo, Mesa's ALU-bound loops (compute128, heavy fragment) retire
 * exactly one instruction per lane per clock on 5 cores x 128 lanes, while
 * Apple's code for the same 13-instruction loop retires 1.13-1.20. Apple's
 * compiler interleaves the independent induction-variable chain (i + c, i++,
 * i == n) between the dependent xorshift steps; Mesa's pressure scheduler
 * leaves the dependent chain back to back. This pass is a latency-aware
 * top-down list scheduler over the same dependency DAG: at each step it
 * issues the ready instruction whose operands are available soonest, breaking
 * ties by the longest remaining critical path. It never adds or removes
 * instructions and keeps every ordering edge of create_dag(). A block whose
 * register pressure would rise by more than AGX_ILP_SLACK halves keeps its
 * original order.
 *
 * Latencies are a model, not measured G17P numbers: AGX_ILP_ALU_LATENCY for
 * ALU results, 4x that for memory, texture and tile loads.
 */
#define AGX_ILP_ALU_LATENCY 4
#define AGX_ILP_SLACK 2
/* Register pressure a G17P constant-program schedule may reach (of 192). */
#define AGX_ILP_CPROG_HALVES 128
/* A G17P fragment block with at least this many samples issues them ahead of
 * their consumers; hoisting the samples of a three-sample fragment program
 * was measured slower (Subnautica pass 74272). */
#define AGX_ILP_FS_MIN_SAMPLES 4
/* Register halves such a schedule may add to the block's pressure, and the
 * forward cap on the halves its own definitions hold. */
#define AGX_ILP_FS_SAMPLE_SLACK 16
#define AGX_ILP_FS_SAMPLE_HALVES 88
/* Samples a fragment block may issue ahead of the first unissued one. */
#define AGX_ILP_FS_HOIST_SAMPLES 6

/* Whether an AGX3B sample or texel fetch can allocate disjoint
 * staging banks in agx3_pack_binary.c and genuinely overlap in flight.
 * Non-relocatable forms (register-descriptor 2D_ARRAY samples outside
 * AGX_DENSE_CAP_AGX3B_SUBPEAK fragment trials, 3D or cube samples,
 * gradient/min-lod/dynamic-offset samples, and register-LOD fetches) stay
 * pinned to staging bank 0, where hoisting only inflates GPR pressure and
 * forces serializing result-wait barriers between consecutive samples. */
static bool
ilp_agx3b_sample_relocatable(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE: {
      if (I->nr_srcs < 5 || I->query_lod || (I->offset && !I->offset_xyz))
         return false;

      const bool lod_ok =
         I->lod_mode == AGX_LOD_MODE_AUTO_LOD ||
         I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS ||
         I->lod_mode == AGX_LOD_MODE_LOD_MIN;
      if (!lod_ok)
         return false;

      return I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY;
   }
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      if (I->nr_srcs < 2 ||
          (I->dim != AGX_DIM_2D && I->dim != AGX_DIM_2D_ARRAY &&
           I->dim != AGX_DIM_2D_MS && I->dim != AGX_DIM_2D_MS_ARRAY &&
           I->dim != AGX_DIM_3D))
         return false;

      return !(I->lod_mode == AGX_LOD_MODE_LOD_MIN &&
               I->src[1].type != AGX_INDEX_IMMEDIATE);
   default:
      return false;
   }
}

/* Traversal pressure affects the amount of work in flight. Fragment
 * programs also retain their tuned policy: sample staging and constrained
 * operands can exhaust their low banks well before the full file fills. */
static bool
ilp_m5_compute(const agx_context *ctx)
{
   return ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
          !ctx->key->dev.emit_agx3d && ctx->stage == MESA_SHADER_COMPUTE &&
          !ctx->is_preamble;
}

static bool
ilp_dynamic_caching(const agx_context *ctx)
{
   return agx_isa_is_agx3(ctx->key->dev.encoding) &&
          !ctx->key->dev.emit_agx3d && !ctx->is_preamble &&
          ctx->stage != MESA_SHADER_FRAGMENT && !ctx->key->is_helper && !(ctx->out && ctx->out->uses_ray_traversal);
}

static bool
ilp_g18g_sample_relocatable(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_TEXTURE_SAMPLE:
      if (I->query_lod || I->sparse || I->agx3_tex_coords_staged ||
          I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
          I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN ||
          I->lod_mode == AGX_LOD_MODE_AUTO_LOD_BIAS_MIN)
         return false;
      if (I->gather != AGX_GATHER_NONE)
         return I->dim == AGX_DIM_2D && (!I->offset || I->offset_xyz > 0);
      return I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
             I->dim == AGX_DIM_3D;
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
      return (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY ||
              I->dim == AGX_DIM_3D) &&
             !I->offset && !I->shadow && !I->query_lod && !I->sparse &&
             I->gather == AGX_GATHER_NONE;
   default:
      return false;
   }
}

static bool
ilp_agx3b_is_bank0_grad_sample(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          (I->dim == AGX_DIM_2D || I->dim == AGX_DIM_2D_ARRAY) &&
          !agx_texture_resource(I) && !I->agx3_tex_coords_staged &&
          !I->agx3_inline_stage && !I->shadow && !I->sparse && !I->query_lod &&
          I->gather == AGX_GATHER_NONE &&
          (I->dim == AGX_DIM_2D ? (!I->offset || I->offset_xyz) : !I->offset) &&
          I->lod_mode == AGX_LOD_MODE_LOD_GRAD &&
          I->nr_srcs >= 6 && I->nr_dests >= 1 &&
          I->dest[0].type == AGX_INDEX_NORMAL;
}

static bool
ilp_agx3b_grad_samples_share_bank0(const agx_instr *a, const agx_instr *b)
{
   if (!ilp_agx3b_is_bank0_grad_sample(a) ||
       !ilp_agx3b_is_bank0_grad_sample(b))
      return false;
   if (a->dim != b->dim || a->offset != b->offset ||
       a->offset_xyz != b->offset_xyz || a->nr_srcs != b->nr_srcs ||
       a->agx3_split_coords != b->agx3_split_coords)
      return false;
   if (!agx_is_equiv(a->src[0], b->src[0]) ||
       !agx_is_equiv(a->src[1], b->src[1]))
      return false;
   if (a->nr_srcs >= 7 && !agx_is_equiv(a->src[6], b->src[6]))
      return false;
   if (a->nr_srcs >= 8 && !agx_is_equiv(a->src[7], b->src[7]))
      return false;
   return true;
}

static bool
ilp_agx3b_sample_relocatable_ctx(const agx_context *ctx, const agx_instr *I)
{
   const bool allow_reg_2d_array =
      ctx->stage == MESA_SHADER_FRAGMENT &&
      (ctx->m5_dense_sample_cap & AGX_DENSE_CAP_AGX3B_SUBPEAK);
   if (!allow_reg_2d_array &&
       I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
       I->dim == AGX_DIM_2D_ARRAY &&
       !((I->src[3].type == AGX_INDEX_UNIFORM ||
          I->src[3].type == AGX_INDEX_IMMEDIATE) &&
         (I->src[4].type == AGX_INDEX_UNIFORM ||
          I->src[4].type == AGX_INDEX_IMMEDIATE)))
      return false;
   return ilp_agx3b_sample_relocatable(I);
}

/* A sample for the sample-issue schedule. AGX3 encodes a storage-image read as
 * the same native SMP as a texture fetch (Apple's texture.read), so it has
 * the same latency to hide and is batched the same way. */
static bool
ilp_is_sample(const agx_context *ctx, const agx_instr *I)
{
   if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
       (ctx->stage == MESA_SHADER_FRAGMENT || ilp_dynamic_caching(ctx) ||
        ctx->m5_dense_sample_cap > 0))
      return ilp_agx3b_sample_relocatable_ctx(ctx, I);
   if (ctx->key->dev.emit_agx3d &&
       (ctx->stage == MESA_SHADER_COMPUTE ||
        ((ctx->stage == MESA_SHADER_FRAGMENT ||
          ctx->stage == MESA_SHADER_VERTEX) &&
         ctx->m5_dense_sample_cap > 0)))
      return ilp_g18g_sample_relocatable(I);

   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD ||
          (agx_isa_is_agx3(ctx->key->dev.encoding) &&
           I->op == AGX_OPCODE_IMAGE_LOAD);
}

/* What the sample-issue schedule moves up: samples, and with `loads` device
 * and threadgroup local loads too (see agx_ilp_schedule). */
static bool
ilp_is_hoisted(const agx_context *ctx, const agx_instr *I, bool loads)
{
   return ilp_is_sample(ctx, I) ||
          (loads && (I->op == AGX_OPCODE_DEVICE_LOAD ||
                     I->op == AGX_OPCODE_LOCAL_LOAD));
}

static unsigned
ilp_latency(const agx_context *ctx, const agx_instr *I, unsigned alu,
            unsigned load, bool sfu_ilp, bool vertex_sfu_ilp)
{
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_LD_TILE:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_LOCAL_ATOMIC:
      return load;
   case AGX_OPCODE_RSQRT:
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble)
         return MAX2(3 * alu, 5u);
      if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
           !ctx->is_preamble &&
           ((vertex_sfu_ilp && ctx->stage == MESA_SHADER_VERTEX) ||
            ctx->stage == MESA_SHADER_COMPUTE)) ||
          ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C ||
          sfu_ilp)
         return 3 * alu;
      return alu;
   case AGX_OPCODE_SRSQRT:
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble)
         return MAX2(3 * alu, 5u);
      return sfu_ilp ? 3 * alu : alu;
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_2:
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble)
         return MAX2(2 * alu, 4u);
      if ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
           !ctx->is_preamble &&
           ((vertex_sfu_ilp && ctx->stage == MESA_SHADER_VERTEX) ||
            ctx->stage == MESA_SHADER_COMPUTE)) ||
          ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C ||
          sfu_ilp)
         return 2 * alu;
      return alu;
   case AGX_OPCODE_PERSP_RCP_AGX3:
   case AGX_OPCODE_SINC_AGX3:
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->stage == MESA_SHADER_FRAGMENT && !ctx->is_preamble)
         return MAX2(2 * alu, 4u);
      return sfu_ilp ? 2 * alu : alu;
   case AGX_OPCODE_SPLIT:
      return 0;
   default:
      return alu;
   }
}

static signed
ilp_max_pressure(struct sched_node **order, unsigned n,
                 const BITSET_WORD *live_end, BITSET_WORD *scratch,
                 size_t live_bytes)
{
   memcpy(scratch, live_end, live_bytes);
   signed pressure = 0, max_pressure = 0;
   for (unsigned i = n; i-- > 0;) {
      pressure += calculate_pressure_delta_dense(order[i]->instr, scratch);
      max_pressure = MAX2(pressure, max_pressure);
      sched_liveness_update_dense(scratch, order[i]->instr);
   }
   return max_pressure;
}

static signed
ilp_ra_reserved_halves(const agx_context *ctx)
{
   /* Round odd reservations (such as r0l for any_cf) up to a 32-bit alignment
    * boundary so 32-bit / vector allocations above it are accounted for. */
   return (signed)ALIGN_POT(agx_reserved_registers(ctx), 2);
}

/* Allocator-compatible register demand (in 16-bit halves) for an ordered
 * instruction slice, matching agx_calc_register_demand(): power-of-two vector
 * widths, reserved low registers, preload/export floors, and late-kill
 * sources overlapping destinations. */
static signed
ilp_order_ra_demand(const agx_context *ctx, struct sched_node **order,
                    unsigned n, const BITSET_WORD *live_end,
                    const uint8_t *ra_size16, BITSET_WORD *scratch,
                    size_t live_bytes)
{
   memcpy(scratch, live_end, live_bytes);
   signed live_after = ilp_ra_reserved_halves(ctx);
   unsigned v;
   BITSET_FOREACH_SET(v, scratch, ctx->alloc)
      live_after += ra_size16[v];

   signed max_demand = live_after;
   for (unsigned i = n; i-- > 0;) {
      const agx_instr *I = order[i]->instr;
      if (I->op == AGX_OPCODE_PHI)
         continue;

      signed killed_w = 0;
      agx_foreach_ssa_src(I, src) {
         bool dupe = false;
         for (unsigned k = 0; k < src; ++k) {
            if (agx_is_equiv(I->src[k], I->src[src])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !BITSET_TEST(scratch, I->src[src].value))
            killed_w += ra_size16[I->src[src].value];
      }

      signed read_dest_w = 0, unread_dest_w = 0;
      agx_foreach_ssa_dest(I, d) {
         const unsigned dv = I->dest[d].value;
         if (BITSET_TEST(scratch, dv))
            read_dest_w += ra_size16[dv];
         else
            unread_dest_w += ra_size16[dv];
      }

      signed demand_at_i = live_after + unread_dest_w + killed_w;
      if (I->op == AGX_OPCODE_PRELOAD) {
         signed floor = (signed)(I->src[0].value + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         signed floor = (signed)(I->imm + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      }
      max_demand = MAX2(max_demand, demand_at_i);

      live_after = live_after - read_dest_w + killed_w;
      sched_liveness_update_dense(scratch, I);
      max_demand = MAX2(max_demand, live_after);
   }
   return max_demand;
}

static signed
ilp_block_ra_demand_live_ex(agx_context *ctx, agx_block *block,
                            const uint8_t *ra_size16, BITSET_WORD *live,
                            bool coalesce_killed_splits)
{
   signed live_after = ilp_ra_reserved_halves(ctx);
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      live_after += ra_size16[v];
   }

   signed max_demand = live_after;
   agx_foreach_instr_in_block_rev(block, I) {
      if (I->op == AGX_OPCODE_PHI)
         continue;

      signed killed_w = 0;
      agx_foreach_ssa_src(I, src) {
         bool dupe = false;
         for (unsigned k = 0; k < src; ++k) {
            if (agx_is_equiv(I->src[k], I->src[src])) {
               dupe = true;
               break;
            }
         }
         if (!dupe && !BITSET_TEST(live, I->src[src].value))
            killed_w += ra_size16[I->src[src].value];
      }

      signed read_dest_w = 0, unread_dest_w = 0;
      agx_foreach_ssa_dest(I, d) {
         const unsigned dv = I->dest[d].value;
         if (BITSET_TEST(live, dv))
            read_dest_w += ra_size16[dv];
         else
            unread_dest_w += ra_size16[dv];
      }

      /* RA coalesces a killed SPLIT in place into its source vector, so the
       * destinations do not simultaneously occupy separate registers from the
       * killed source. */
      const bool coalesced_split =
         coalesce_killed_splits && I->op == AGX_OPCODE_SPLIT && killed_w > 0;
      signed demand_at_i = coalesced_split
                              ? (live_after + unread_dest_w)
                              : (live_after + unread_dest_w + killed_w);
      if (I->op == AGX_OPCODE_PRELOAD) {
         signed floor = (signed)(I->src[0].value + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      } else if (I->op == AGX_OPCODE_EXPORT) {
         signed floor = (signed)(I->imm + agx_size_align_16(I->src[0].size));
         demand_at_i = MAX2(demand_at_i, floor);
      }
      max_demand = MAX2(max_demand, demand_at_i);

      live_after = live_after - read_dest_w + killed_w;
      sched_liveness_update_dense(live, I);
      max_demand = MAX2(max_demand, live_after);
   }
   clear_block_live(live, block, ctx->alloc);
   return max_demand;
}

static signed
ilp_block_ra_demand_live(agx_context *ctx, agx_block *block,
                         const uint8_t *ra_size16, BITSET_WORD *live)
{
   return ilp_block_ra_demand_live_ex(ctx, block, ra_size16, live, false);
}

static agx_ra_demand_alloc_fn ilp_ra_demand_alloc_hook;

void
agx_set_ra_demand_alloc_for_test(agx_ra_demand_alloc_fn fn)
{
   ilp_ra_demand_alloc_hook = fn;
}

static signed
ilp_block_ra_demand_ex(agx_context *ctx, agx_block *block,
                       const uint8_t *ra_size16, void *memctx,
                       bool coalesce_killed_splits)
{
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   BITSET_WORD live_stack[BITSET_WORDS(2048)];
   BITSET_WORD *live =
      live_words <= ARRAY_SIZE(live_stack)
         ? live_stack
         : (ilp_ra_demand_alloc_hook
               ? ilp_ra_demand_alloc_hook(memctx, live_words)
               : ralloc_array(memctx, BITSET_WORD, live_words));
   if (!live)
      return -1;
   memset(live, 0, live_words * sizeof(BITSET_WORD));
   signed max_demand = ilp_block_ra_demand_live_ex(
      ctx, block, ra_size16, live, coalesce_killed_splits);
   if (live != live_stack)
      ralloc_free(live);
   return max_demand;
}

static signed
ilp_block_ra_demand(agx_context *ctx, agx_block *block,
                    const uint8_t *ra_size16, void *memctx)
{
   const signed demand =
      ilp_block_ra_demand_ex(ctx, block, ra_size16, memctx, false);
   return demand < 0 ? 0 : demand;
}

static bool
ilp_tile_store_live_fits(const BITSET_WORD *live, unsigned alloc,
                         const uint8_t *tile_width,
                         const uint64_t *preload_mask, unsigned bank,
                         unsigned reserved, unsigned *peak_out)
{
   unsigned buckets[4] = {0};
   unsigned exact_halves = 0;
   unsigned extra_halves = 0;
   uint64_t busy = reserved >= 64 ? ~0ULL :
                   (reserved ? ((1ULL << reserved) - 1ULL) : 0ULL);
   unsigned v;
   BITSET_FOREACH_SET(v, live, alloc) {
      if (preload_mask)
         busy |= preload_mask[v];
      const unsigned w = tile_width[v];
      if (!w)
         continue;
      exact_halves += w;
      const unsigned aligned = util_next_power_of_two(w);
      if (aligned <= 8)
         buckets[util_logbase2(aligned)]++;
      else
         extra_halves += aligned;
   }
   if (exact_halves > *peak_out)
      *peak_out = exact_halves;
   if (exact_halves > bank || extra_halves > 0)
      return false;
   for (int b = 3; b >= 0; --b) {
      const unsigned align = 1u << b;
      const uint64_t mask = (1ULL << align) - 1ULL;
      for (unsigned k = 0; k < buckets[b]; ++k) {
         bool placed = false;
         for (unsigned pos = 0; pos + align <= bank; pos += align) {
            if ((busy & (mask << pos)) == 0) {
               busy |= mask << pos;
               placed = true;
               break;
            }
         }
         if (!placed)
            return false;
      }
   }
   return true;
}

static unsigned
ilp_tile_store_bank_demand(struct sched_node **order, unsigned n,
                           const BITSET_WORD *live_end, BITSET_WORD *scratch,
                           unsigned alloc, const uint8_t *tile_width,
                           const uint64_t *preload_mask,
                           unsigned bank, unsigned reserved, bool *overflows)
{
   memcpy(scratch, live_end, BITSET_WORDS(alloc) * sizeof(BITSET_WORD));
   unsigned peak = 0;
   bool ovf = !ilp_tile_store_live_fits(scratch, alloc, tile_width,
                                        preload_mask, bank, reserved, &peak);
   for (unsigned i = n; i-- > 0;) {
      sched_liveness_update_dense(scratch, order[i]->instr);
      ovf |= !ilp_tile_store_live_fits(scratch, alloc, tile_width,
                                       preload_mask, bank, reserved, &peak);
   }
   *overflows = ovf;
   return peak;
}

/* On AGX3, ST_TILE reads its payload from a bounded low-register bank
 * (agx3_tile_store_bank(), 16/32/64 halves) with natural power-of-two
 * alignment above agx_reserved_registers(). Reject any candidate schedule
 * whose simultaneously live ST_TILE payloads overflow that bank (when the
 * original order fits, or with higher peak demand than the original order). */
static bool
ilp_tile_store_bank_overflows(agx_context *ctx, struct sched_node **nodes,
                              struct sched_node **order, unsigned n,
                              const BITSET_WORD *live_end,
                              BITSET_WORD *scratch, void *memctx,
                              struct sched_dag_state *dag_state)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble)
      return false;

   if (!dag_state->tile_bank_ready) {
      dag_state->tile_bank_ready = true;
      /* A split channel takes its vector's register, and RA places the whole
       * vector of a stored channel in the bank (see low_gpr in agx_ra()): a
       * per-sample reload of an R32 target stores channel 0 of each eight-half
       * 2D_MS texel fetch. Count the vector while it is live, not only the
       * stored channel.
       *
       * After copy sinking and DCE, ILP scheduling only reorders instructions
       * within blocks while preserving SSA dominance, so the shader-wide
       * ST_TILE payload widths, tile-store bank size, reserved registers, and
       * PRELOAD register masks are invariant across all blocks and retries. */
      uint8_t *tile_width = NULL;
      agx_index *split_parent = NULL;
      agx_foreach_instr_global(ctx, I) {
         if (I->op == AGX_OPCODE_SPLIT && I->src[0].type == AGX_INDEX_NORMAL &&
             I->src[0].value < ctx->alloc) {
            if (!split_parent) {
               split_parent =
                  rzalloc_array(memctx, agx_index, MAX2(ctx->alloc, 1));
               if (!split_parent) {
                  free(tile_width);
                  dag_state->tile_bank_oom = true;
                  return true;
               }
            }
            agx_foreach_ssa_dest(I, d) {
               if (I->dest[d].value < ctx->alloc)
                  split_parent[I->dest[d].value] = I->src[0];
            }
         }
         if (I->op != AGX_OPCODE_ST_TILE || I->src[0].type != AGX_INDEX_NORMAL ||
             I->src[0].value >= ctx->alloc)
            continue;
         if (!tile_width) {
            tile_width = calloc(MAX2(ctx->alloc, 1), sizeof(*tile_width));
            if (!tile_width) {
               ralloc_free(split_parent);
               dag_state->tile_bank_oom = true;
               return true;
            }
         }
         tile_width[I->src[0].value] = agx_index_size_16(I->src[0]);
         if (split_parent && split_parent[I->src[0].value].type ==
                                AGX_INDEX_NORMAL) {
            const agx_index vec = split_parent[I->src[0].value];
            tile_width[vec.value] =
               MAX2(tile_width[vec.value], agx_index_size_16(vec));
         }
      }
      ralloc_free(split_parent);
      if (!tile_width)
         return false;

      const unsigned bank = agx3_tile_store_bank(ctx);
      const unsigned reserved = agx_reserved_registers(ctx);
      uint64_t *preload_mask = NULL;
      if (bank <= 64) {
         agx_foreach_instr_global(ctx, I) {
            if (I->op != AGX_OPCODE_PRELOAD ||
                I->dest[0].type != AGX_INDEX_NORMAL ||
                I->dest[0].value >= ctx->alloc ||
                I->src[0].type != AGX_INDEX_REGISTER)
               continue;
            const unsigned start = I->src[0].value;
            const unsigned sz = agx_index_size_16(I->src[0]);
            if (start >= bank)
               continue;
            const unsigned end = MIN2(start + sz, bank);
            if (!preload_mask) {
               preload_mask =
                  calloc(MAX2(ctx->alloc, 1), sizeof(*preload_mask));
               if (!preload_mask) {
                  free(tile_width);
                  dag_state->tile_bank_oom = true;
                  return true;
               }
            }
            preload_mask[I->dest[0].value] |=
               BITFIELD64_RANGE(start, end - start);
         }
      }

      dag_state->tile_width = tile_width;
      dag_state->preload_mask = preload_mask;
      dag_state->tile_bank = bank;
      dag_state->tile_reserved = reserved;
   }

   if (dag_state->tile_bank_oom)
      return true;
   if (!dag_state->tile_width)
      return false;

   bool before_ovf = false, after_ovf = false;
   const unsigned before_peak = ilp_tile_store_bank_demand(
      nodes, n, live_end, scratch, ctx->alloc, dag_state->tile_width,
      dag_state->preload_mask, dag_state->tile_bank, dag_state->tile_reserved,
      &before_ovf);
   const unsigned after_peak = ilp_tile_store_bank_demand(
      order, n, live_end, scratch, ctx->alloc, dag_state->tile_width,
      dag_state->preload_mask, dag_state->tile_bank, dag_state->tile_reserved,
      &after_ovf);
   return after_ovf && (!before_ovf || after_peak > before_peak);
}

/*
 * Loop-exit compare placement.
 *
 * On Apple's own loop, moving the `icmp` next to its
 * `cndlt` keeps only 38% of Apple's advantage over Mesa, and Mesa's order
 * (counter work at the end) keeps 8%; Apple's order puts the counter's
 * update and compare `sll, xor, srl, c+i, i++, icmp, xor, iadd, iadd, xor,
 * x+=, cndlt` exactly five instructions ahead of the CND.
 *
 * Rule, applied to the order the ILP scheduler produced for a loop block
 * whose trailing control flow is an integer compare T:
 *  - the cone of T = the block's instructions T's sources depend on; it must
 *    be small (<= 3) and depend only on values from outside the block (the
 *    counter increment, not the loop's main chain);
 *  - readers = cone-independent instructions with no in-block dependency
 *    that read a value the cone also reads from outside the block (the old
 *    counter, e.g. c+i), kept just ahead of the cone so both uses of the old
 *    value end together;
 *  - everything else keeps its relative order, and the group [readers, cone]
 *    goes where `distance` of those instructions still follow it, or earlier
 *    if one of them uses a group result. The packer's early compare then
 *    emits T's compare right after the cone.
 * This is placement by dependency and distance, not a pattern: nothing
 * depends on the shift/xor opcodes. Pressure is checked by the caller. */
#define AGX_EXIT_COMPARE_DISTANCE 5

static bool
ilp_defines(const agx_instr *I, unsigned ssa)
{
   agx_foreach_ssa_dest(I, d) {
      if (I->dest[d].value == ssa)
         return true;
   }
   return false;
}

/* Whether a DAG edge from `user` to `producer` carries data. The others only
 * order the two (memory order, uniform-file access), and the later one may
 * issue on the next cycle. */
static bool
ilp_reads_result(const agx_instr *user, const agx_instr *producer)
{
   agx_foreach_ssa_src(user, s) {
      if (ilp_defines(producer, user->src[s].value))
         return true;
   }
   return false;
}

/* Values produced by a non-phi instruction of this block. Phis stay at the
 * top and their values count as loop inputs. */
static bool
ilp_block_value(struct sched_node **nodes, unsigned n, unsigned ssa)
{
   for (unsigned k = 0; k < n; ++k) {
      if (nodes[k]->instr->op != AGX_OPCODE_PHI &&
          ilp_defines(nodes[k]->instr, ssa))
         return true;
   }
   return false;
}

static bool
ilp_place_exit_compare(agx_block *block, struct sched_node **nodes,
                       struct sched_node **order, unsigned n,
                       const struct util_dynarray *dependents, void *memctx)
{
   const unsigned distance = AGX_EXIT_COMPARE_DISTANCE;

   agx_instr *T = agx_last_instr(block);
   if (!T || (T->op != AGX_OPCODE_IF_ICMP && T->op != AGX_OPCODE_WHILE_ICMP &&
              T->op != AGX_OPCODE_BREAK_IF_ICMP))
      return false;

   bool *cone = rzalloc_array(memctx, bool, n);
   bool *group = rzalloc_array(memctx, bool, n);
   if (!cone || !group)
      return false;

   unsigned cone_n = 0;
   agx_foreach_ssa_src(T, s) {
      for (unsigned i = 0; i < n; ++i) {
         if (!cone[i] && nodes[i]->instr->op != AGX_OPCODE_PHI &&
             ilp_defines(nodes[i]->instr, T->src[s].value)) {
            cone[i] = true;
            cone_n++;
         }
      }
   }
   if (cone_n == 0)
      return false;

   /* Close over in-block dependencies other than phis. */
   for (bool grew = true; grew;) {
      grew = false;
      for (unsigned i = 0; i < n; ++i) {
         if (!cone[i])
            continue;
         util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, edge) {
            const struct sched_node *child =
               (const struct sched_node *)edge->child;
            if (child->instr->op != AGX_OPCODE_PHI && !cone[child->index]) {
               cone[child->index] = true;
               cone_n++;
               grew = true;
            }
         }
      }
   }
   if (cone_n > 3)
      return false;

   /* Readers: other instructions whose only in-block dependencies are phis
    * and which read a loop input the cone also reads (the old counter). */
   unsigned readers = 0;
   for (unsigned j = 0; j < n; ++j) {
      group[j] = cone[j];
      if (cone[j] || nodes[j]->instr->op == AGX_OPCODE_PHI)
         continue;
      bool independent = true;
      util_dynarray_foreach(&nodes[j]->dag.edges, struct dag_edge, edge) {
         const struct sched_node *child = (const struct sched_node *)edge->child;
         independent &= child->instr->op == AGX_OPCODE_PHI;
      }
      if (!independent)
         continue;
      bool shares = false;
      agx_foreach_ssa_src(nodes[j]->instr, sj) {
         const unsigned v = nodes[j]->instr->src[sj].value;
         if (ilp_block_value(nodes, n, v))
            continue;
         for (unsigned i = 0; i < n && !shares; ++i) {
            if (!cone[i])
               continue;
            agx_foreach_ssa_src(nodes[i]->instr, si)
               shares |= nodes[i]->instr->src[si].value == v;
         }
      }
      if (shares && readers < 2) {
         group[j] = true;
         readers++;
      }
   }

   struct sched_node **rest = rzalloc_array(memctx, struct sched_node *, n);
   struct sched_node **grp = rzalloc_array(memctx, struct sched_node *, n);
   struct sched_node **out = rzalloc_array(memctx, struct sched_node *, n);
   if (!rest || !grp || !out)
      return false;
   unsigned nr = 0, ng = 0, phis = 0;
   /* Readers first, then the cone, each in the scheduled order. */
   for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < n; ++i) {
         const unsigned idx = order[i]->index;
         if (group[idx] && cone[idx] == (pass == 1))
            grp[ng++] = order[i];
      }
   }
   for (unsigned i = 0; i < n; ++i) {
      if (!group[order[i]->index]) {
         phis += order[i]->instr->op == AGX_OPCODE_PHI;
         rest[nr++] = order[i];
      }
   }

   const unsigned movable = nr - phis;
   unsigned p = phis + (movable > distance ? movable - distance : 0);
   for (unsigned q = 0; q < nr; ++q) {
      bool uses_group = false;
      for (unsigned g = 0; g < ng && !uses_group; ++g) {
         util_dynarray_foreach(&dependents[grp[g]->index], unsigned, d)
            uses_group |= *d == rest[q]->index;
      }
      if (uses_group) {
         p = MIN2(p, q);
         break;
      }
   }
   /* Phis stay first; a group user among them means no valid placement. */
   if (p < phis)
      return false;

   unsigned k = 0;
   for (unsigned i = 0; i < p; ++i)
      out[k++] = rest[i];
   for (unsigned i = 0; i < ng; ++i)
      out[k++] = grp[i];
   for (unsigned i = p; i < nr; ++i)
      out[k++] = rest[i];
   assert(k == n);

   bool changed = false;
   for (unsigned i = 0; i < n; ++i) {
      changed |= out[i] != order[i];
      order[i] = out[i];
   }
   return changed;
}

/*
 * Pixel-wait placement.
 *
 * WAIT_PIX has no SSA result; the list scheduler above gives it an ALU
 * latency and ranks it by the critical path to the tile access it guards, so
 * it tends to be hoisted as early as its barrier edges allow. In the colour
 * block of the light fragment it placed the class-4 (write) wait twelve
 * instructions ahead of LSTCOL, and the class-8 (read) wait three ahead of
 * LLDCOL, so the in-order warp could block on the pixel protocol before
 * independent arithmetic. Apple's G17P fragments put each wait immediately
 * ahead of the tile access it orders (the class-8 wait right before LLDCOL,
 * the class-4 wait right before LSTCOL), which is also what the pressure
 * scheduler's own "sink wait_pix" heuristic does.
 *
 * Move each WAIT_PIX down to just before its first dependent in the chosen
 * order. It only moves later, never past anything that depends on it, and
 * every instruction it depends on stays earlier, so all DAG edges hold.
 */
static void
ilp_sink_pixel_waits(struct sched_node **order, unsigned n,
                     const struct util_dynarray *dependents)
{
   for (unsigned p = 0; p < n; ++p) {
      if (order[p]->instr->op != AGX_OPCODE_WAIT_PIX)
         continue;

      const unsigned w = order[p]->index;
      unsigned q = p + 1;
      for (; q < n; ++q) {
         bool depends = false;
         util_dynarray_foreach(&dependents[w], unsigned, d)
            depends |= *d == order[q]->index;
         if (depends)
            break;
      }

      /* No dependent inside the block: leave it where it is. */
      if (q == n || q == p + 1)
         continue;

      struct sched_node *wait = order[p];
      memmove(&order[p], &order[p + 1], (q - 1 - p) * sizeof(order[0]));
      order[q - 1] = wait;
      /* The instruction now at p has not been examined yet. */
      --p;
   }
}

/*
 * Pixel-release placement (dual of ilp_sink_pixel_waits).
 *
 * SIGNAL_PIX has no SSA operands; move each SIGNAL_PIX up to immediately after
 * its last DAG dependency in the chosen order so pixel locks (such as class-1
 * depth writes) are released right after the guarded operation rather than
 * being held across subsequent independent texture samples or arithmetic.
 * Moving earlier never crosses any instruction it depends on, and every
 * dependent stays later, so all DAG edges hold and register pressure is
 * unchanged.
 */
static void
ilp_hoist_pixel_releases(struct sched_node **order, unsigned n,
                         const struct util_dynarray *dependents)
{
   for (unsigned p = 0; p < n; ++p) {
      if (order[p]->instr->op != AGX_OPCODE_SIGNAL_PIX)
         continue;

      const unsigned sig = order[p]->index;
      unsigned q = p;
      while (q > 0) {
         const agx_instr *prev = order[q - 1]->instr;
         if (prev->op == AGX_OPCODE_PHI || prev->op == AGX_OPCODE_PRELOAD)
            break;
         const unsigned prev_idx = order[q - 1]->index;
         bool is_dep = false;
         util_dynarray_foreach(&dependents[prev_idx], unsigned, d) {
            if (*d == sig) {
               is_dep = true;
               break;
            }
         }
         if (is_dep)
            break;
         --q;
      }

      if (q == p)
         continue;

      struct sched_node *release = order[p];
      memmove(&order[q + 1], &order[q], (p - q) * sizeof(order[0]));
      order[q] = release;
   }
}

enum ilp_alu_pipe {
   ILP_PIPE_OTHER = 0,
   ILP_PIPE_F16,
   ILP_PIPE_F32,
   ILP_PIPE_SCIB,
   ILP_PIPE_IC,
};

static enum ilp_alu_pipe
ilp_instr_pipe(const agx_instr *I, bool split_int_pipes)
{
   switch (I->op) {
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
      return ILP_PIPE_F16;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
      return ILP_PIPE_F32;
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMPSEL:
      return ILP_PIPE_SCIB;
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
      return split_int_pipes ? ILP_PIPE_IC : ILP_PIPE_SCIB;
   default:
      return ILP_PIPE_OTHER;
   }
}

/* True only for pure integer/bitwise/control/SSA ops so no FP, SFU, conversion,
 * matrix, subgroup, or memory instruction can ever qualify for AGX3B compute
 * integer-ALU loop lookahead or IC/SCIB pipe splitting. */
static bool
ilp_is_pure_int_loop_op(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_INTL:
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_PHI:
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_SPLIT:
   case AGX_OPCODE_SWAP:
   case AGX_OPCODE_JMP_EXEC_ANY:
   case AGX_OPCODE_JMP_EXEC_NONE:
   case AGX_OPCODE_JMP_EXEC_NONE_AFTER:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_IF_ICMP:
   case AGX_OPCODE_ELSE_ICMP:
   case AGX_OPCODE_WHILE_ICMP:
   case AGX_OPCODE_BEGIN_CF:
   case AGX_OPCODE_BREAK:
   case AGX_OPCODE_BREAK_IF_ICMP:
   case AGX_OPCODE_UNIT_TEST:
      return true;
   default:
      return false;
   }
}

static bool
agx3_instr_is_async_load(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_TEXTURE_SAMPLE:
   case AGX_OPCODE_TEXTURE_LOAD:
   case AGX_OPCODE_IMAGE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_STACK_LOAD:
      return true;
   default:
      return false;
   }
}

/* Return true when `block` ends in an IF_ICMP / IF_FCMP whose condition
 * transitively depends on an in-block async load. Also populate
 * `branch_cone_ssa` (SSA defs feeding the branch condition) and
 * `consumed_in_block` (SSA defs consumed before logical_end, traced back
 * through SPLITs), so load hoisters can avoid lifting independent live-out
 * loads ahead of a load-dependent conditional branch. */
static bool
agx3_block_has_load_dependent_if(const agx_context *ctx, const agx_block *block,
                                 BITSET_WORD *branch_cone_ssa,
                                 BITSET_WORD *consumed_in_block)
{
   if (!ctx->alloc || list_is_empty(&block->instructions))
      return false;

   const agx_instr *branch = NULL;
   agx_foreach_instr_in_block_rev(block, I) {
      if (!instr_after_logical_end(I))
         break;
      if (I->op == AGX_OPCODE_IF_ICMP || I->op == AGX_OPCODE_IF_FCMP) {
         branch = I;
         break;
      }
   }
   if (!branch)
      return false;

   const unsigned words = BITSET_WORDS(ctx->alloc);
   memset(branch_cone_ssa, 0, words * sizeof(BITSET_WORD));
   memset(consumed_in_block, 0, words * sizeof(BITSET_WORD));

   agx_foreach_ssa_src(branch, s)
      BITSET_SET(branch_cone_ssa, branch->src[s].value);

   bool has_load_cond = false;
   agx_foreach_instr_in_block_rev(block, I) {
      if (instr_after_logical_end(I))
         continue;

      bool in_cone = false;
      agx_foreach_ssa_dest(I, d) {
         if (BITSET_TEST(branch_cone_ssa, I->dest[d].value)) {
            in_cone = true;
            break;
         }
      }
      if (in_cone) {
         if (agx3_instr_is_async_load(I))
            has_load_cond = true;
         agx_foreach_ssa_src(I, s)
            BITSET_SET(branch_cone_ssa, I->src[s].value);
      }

      if (I->op == AGX_OPCODE_SPLIT) {
         bool split_consumed = false;
         agx_foreach_ssa_dest(I, d) {
            if (BITSET_TEST(consumed_in_block, I->dest[d].value)) {
               split_consumed = true;
               break;
            }
         }
         if (split_consumed && I->nr_srcs == 1 &&
             I->src[0].type == AGX_INDEX_NORMAL)
            BITSET_SET(consumed_in_block, I->src[0].value);
      } else {
         agx_foreach_ssa_src(I, s)
            BITSET_SET(consumed_in_block, I->src[s].value);
      }
   }

   return has_load_cond;
}

static bool
agx3_load_is_independent_live_out(const agx_instr *I,
                                  const BITSET_WORD *branch_cone_ssa,
                                  const BITSET_WORD *consumed_in_block)
{
   bool has_ssa_dest = false;
   agx_foreach_ssa_dest(I, d) {
      has_ssa_dest = true;
      const unsigned v = I->dest[d].value;
      if (BITSET_TEST(branch_cone_ssa, v) || BITSET_TEST(consumed_in_block, v))
         return false;
   }
   return has_ssa_dest;
}

/* Scheduling hint for nearby non-coherent device loads: two loads share a
 * nearby stream when they use the same base pointer, index expression, and
 * effective byte scale with byte offsets strictly less than 64 B apart.
 * Distance < 64 B cannot prove a common cache line; this is used solely as a
 * scheduling hint and never alters DAG, alias, fence, or wait-slot logic. */
#define AGX_ILP_NEARBY_STREAM_BYTES 64
#define AGX_ILP_MAX_SAME_STREAM_NARROW 2
#define AGX_ILP_MAX_SAME_STREAM_WIDE 4

static bool
ilp_device_load_byte_shift(const agx_instr *I, unsigned *shift_out)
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

   *shift_out = (unsigned)I->shift + (I->memory_index_is_bytes ? 0u : w);
   return true;
}

static bool
ilp_nearby_load_stream(const agx_instr *a, const agx_instr *b)
{
   if (a->op != AGX_OPCODE_DEVICE_LOAD || b->op != AGX_OPCODE_DEVICE_LOAD ||
       a->coherent || b->coherent)
      return false;

   if (!agx_is_equiv(a->src[0], b->src[0]))
      return false;

   unsigned shift_a = 0, shift_b = 0;
   if (!ilp_device_load_byte_shift(a, &shift_a) ||
       !ilp_device_load_byte_shift(b, &shift_b))
      return false;

   if (a->src[1].type == AGX_INDEX_IMMEDIATE &&
       b->src[1].type == AGX_INDEX_IMMEDIATE) {
      if (shift_a >= 32 || shift_b >= 32)
         return false;
      const int64_t off_a =
         (int64_t)a->memory_byte_offset + ((int64_t)a->src[1].value << shift_a);
      const int64_t off_b =
         (int64_t)b->memory_byte_offset + ((int64_t)b->src[1].value << shift_b);
      const int64_t diff = off_a - off_b;
      return diff > -AGX_ILP_NEARBY_STREAM_BYTES &&
             diff < AGX_ILP_NEARBY_STREAM_BYTES;
   }

   if (!agx_is_equiv(a->src[1], b->src[1]) ||
       a->src[1].abs != b->src[1].abs ||
       a->src[1].neg != b->src[1].neg ||
       a->src[1].size != b->src[1].size ||
       shift_a != shift_b)
      return false;

   const int diff = (int)a->memory_byte_offset - (int)b->memory_byte_offset;
   return diff > -AGX_ILP_NEARBY_STREAM_BYTES &&
          diff < AGX_ILP_NEARBY_STREAM_BYTES;
}

/* True for pure, non-coherent device-load blocks (>= 2 non-coherent
 * device_loads, no stores, atomics, barriers, coherent loads, textures,
 * tile ops, discards, or wait_pix). */
static bool
ilp_is_pure_noncoherent_load_block(const agx_block *block)
{
   unsigned dev_loads = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      switch (I->op) {
      case AGX_OPCODE_DEVICE_LOAD:
         if (I->coherent)
            return false;
         dev_loads++;
         break;
      case AGX_OPCODE_DEVICE_STORE:
      case AGX_OPCODE_ATOMIC:
      case AGX_OPCODE_LOCAL_LOAD:
      case AGX_OPCODE_LOCAL_STORE:
      case AGX_OPCODE_LOCAL_ATOMIC:
      case AGX_OPCODE_TEXTURE_LOAD:
      case AGX_OPCODE_TEXTURE_SAMPLE:
      case AGX_OPCODE_IMAGE_LOAD:
      case AGX_OPCODE_IMAGE_WRITE:
      case AGX_OPCODE_STACK_LOAD:
      case AGX_OPCODE_STACK_STORE:
      case AGX_OPCODE_STACK_ADJUST:
      case AGX_OPCODE_LD_TILE:
      case AGX_OPCODE_ST_TILE:
      case AGX_OPCODE_BLOCK_IMAGE_STORE:
      case AGX_OPCODE_SAMPLE_MASK:
      case AGX_OPCODE_SAMPLE_MASK_AGX3:
      case AGX_OPCODE_ZS_EMIT:
      case AGX_OPCODE_ZS_EMIT_AGX3:
      case AGX_OPCODE_WAIT_PIX:
         return false;
      default: {
         const enum agx_schedule_class cls =
            agx_opcodes_info[I->op].schedule_class;
         if (cls == AGX_SCHEDULE_CLASS_LOAD ||
             cls == AGX_SCHEDULE_CLASS_STORE ||
             cls == AGX_SCHEDULE_CLASS_ATOMIC ||
             cls == AGX_SCHEDULE_CLASS_BARRIER)
            return false;
         break;
      }
      }
   }
   return dev_loads >= 2;
}

/* Count distinct in-block-consumed SSA results/split channels belonging to
 * each hoisted sample so multi-channel samples (e.g. vec4 texture gathers) do
 * not advance the in-flight window until every used channel has been consumed. */
static void
ilp_count_consumed_ssa(unsigned v, const int *load_node,
                       agx_instr *const *collect_def, const bool *drain_load,
                       BITSET_WORD *ssa_seen, unsigned *load_chans_left)
{
   const int l = load_node[v];
   if (l >= 0) {
      if (drain_load && !drain_load[l])
         return;
      if (!BITSET_TEST(ssa_seen, v)) {
         BITSET_SET(ssa_seen, v);
         load_chans_left[l]++;
      }
      return;
   }
   const agx_instr *col = collect_def[v];
   if (!col)
      return;
   agx_foreach_ssa_src(col, cj) {
      ilp_count_consumed_ssa(col->src[cj].value, load_node, collect_def,
                             drain_load, ssa_seen, load_chans_left);
   }
}

static bool
ilp_ssa_reads_unconsumed_load(unsigned v, const int *load_node,
                              agx_instr *const *collect_def,
                              const bool *consumed)
{
   const int l = load_node[v];
   if (l >= 0)
      return !consumed[l];
   const agx_instr *col = collect_def[v];
   if (!col)
      return false;
   agx_foreach_ssa_src(col, cj) {
      if (ilp_ssa_reads_unconsumed_load(col->src[cj].value, load_node,
                                        collect_def, consumed))
         return true;
   }
   return false;
}

static bool
ilp_reads_unconsumed_load(const agx_instr *I, const int *load_node,
                          agx_instr *const *collect_def, const bool *consumed)
{
   agx_foreach_ssa_src(I, si) {
      if (ilp_ssa_reads_unconsumed_load(I->src[si].value, load_node,
                                        collect_def, consumed))
         return true;
   }
   return false;
}

static bool
ilp_ssa_from_load(unsigned v, const int *load_node,
                  agx_instr *const *collect_def, const bool *drain_load,
                  const BITSET_WORD *from_load)
{
   if (BITSET_TEST(from_load, v))
      return true;
   const int l = load_node[v];
   if (l >= 0)
      return !drain_load || drain_load[l];
   const agx_instr *col = collect_def[v];
   if (!col)
      return false;
   agx_foreach_ssa_src(col, cj) {
      if (ilp_ssa_from_load(col->src[cj].value, load_node, collect_def,
                            drain_load, from_load))
         return true;
   }
   return false;
}

static bool
ilp_reads_from_load(const agx_instr *I, const int *load_node,
                    agx_instr *const *collect_def, const bool *drain_load,
                    const BITSET_WORD *from_load)
{
   agx_foreach_ssa_src(I, si) {
      if (ilp_ssa_from_load(I->src[si].value, load_node, collect_def,
                            drain_load, from_load))
         return true;
   }
   return false;
}

/* Mark hoisted loads feeding SSA value v as consumed, walking through any
 * transitive COLLECT chains (which regroup split/collected channels without
 * consuming them). */
static void
ilp_mark_consumed_ssa(unsigned v, const int *load_node,
                      agx_instr *const *collect_def, bool *consumed,
                      unsigned *consumed_loads,
                      unsigned *load_chans_left,
                      BITSET_WORD *ssa_consumed,
                      const unsigned *next_drain_idx,
                      unsigned *drain_until_idx,
                      const unsigned *first_sample,
                      const unsigned *sample_stream,
                      unsigned *stream_in_flight,
                      unsigned *active_streams)
{
   const int l = load_node[v];
   if (l >= 0) {
      if (load_chans_left && ssa_consumed && load_chans_left[l] > 0) {
         if (BITSET_TEST(ssa_consumed, v))
            return;
         BITSET_SET(ssa_consumed, v);
         if (--load_chans_left[l] > 0)
            return;
      }
      if (!consumed[l]) {
         consumed[l] = true;
         if (consumed_loads)
            (*consumed_loads)++;
         if (next_drain_idx && drain_until_idx &&
             next_drain_idx[l] > *drain_until_idx)
            *drain_until_idx = next_drain_idx[l];
         if (stream_in_flight && sample_stream) {
            const unsigned ord = first_sample ? first_sample[l] : (unsigned)l;
            if (ord != ~0u) {
               const unsigned s = sample_stream[ord];
               if (stream_in_flight[s] > 0 && --stream_in_flight[s] == 0 &&
                   active_streams)
                  (*active_streams)--;
            }
         }
      }
      return;
   }
   const agx_instr *col = collect_def[v];
   if (!col)
      return;
   agx_foreach_ssa_src(col, cj) {
      ilp_mark_consumed_ssa(col->src[cj].value, load_node, collect_def,
                            consumed, consumed_loads, load_chans_left,
                            ssa_consumed, next_drain_idx, drain_until_idx,
                            first_sample, sample_stream, stream_in_flight,
                            active_streams);
   }
}

static void
ilp_mark_consumed_with_dist(unsigned v, const int *load_id,
                            agx_instr *const *collect_def, bool *consumed,
                            unsigned *in_flight, const unsigned *issue_pos,
                            unsigned cur_pos, uint32_t *issue_dist_sum)
{
   const int l = load_id[v];
   if (l >= 0) {
      if (!consumed[l]) {
         consumed[l] = true;
         if (*in_flight > 0)
            (*in_flight)--;
         if (issue_dist_sum && issue_pos) {
            const unsigned dist =
               cur_pos > issue_pos[l] ? cur_pos - issue_pos[l] : 0u;
            *issue_dist_sum += MIN2(dist, 64u);
         }
      }
      return;
   }
   const agx_instr *col = collect_def[v];
   if (!col)
      return;
   agx_foreach_ssa_src(col, cj) {
      ilp_mark_consumed_with_dist(col->src[cj].value, load_id, collect_def,
                                  consumed, in_flight, issue_pos, cur_pos,
                                  issue_dist_sum);
   }
}

/* Measure simultaneous in-flight sample overlap and issue-to-use distance
 * across non-loop and loop blocks (ignoring SPLIT/COLLECT plumbing). */
/* Count how many device_load instructions in `block` issue while at least one
 * earlier device_load in the same block is still unconsumed. A serialized loop
 * (where each load is consumed before the next issues) returns 0 or near-0. */
static unsigned
ilp_block_device_load_overlaps(const agx_context *ctx, const agx_block *block,
                               void *memctx)
{
   if (!ctx->alloc)
      return 0;

   unsigned nloads = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      if (I->op == AGX_OPCODE_DEVICE_LOAD)
         nloads++;
   }
   if (nloads < 2)
      return 0;

   int *load_id = ralloc_array(memctx, int, ctx->alloc);
   agx_instr **load_collect = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   bool *consumed = rzalloc_array(memctx, bool, nloads);
   if (!load_id || !load_collect || !consumed) {
      ralloc_free(load_id);
      ralloc_free(load_collect);
      ralloc_free(consumed);
      return 0;
   }
   for (unsigned v = 0; v < ctx->alloc; ++v)
      load_id[v] = -1;

   unsigned lid = 0, in_flight = 0, overlapping = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      if (I->op == AGX_OPCODE_PHI)
         continue;
      if (I->op == AGX_OPCODE_SPLIT && I->src[0].type == AGX_INDEX_NORMAL) {
         const unsigned sv = I->src[0].value;
         if (sv < ctx->alloc) {
            if (load_id[sv] >= 0) {
               agx_foreach_ssa_dest(I, d)
                  load_id[I->dest[d].value] = load_id[sv];
            } else if (load_collect[sv]) {
               agx_foreach_ssa_dest(I, d)
                  load_collect[I->dest[d].value] = load_collect[sv];
            }
         }
         continue;
      }
      if (I->op == AGX_OPCODE_COLLECT) {
         bool from_load = false;
         agx_foreach_ssa_src(I, si) {
            const unsigned sv = I->src[si].value;
            if (sv < ctx->alloc && (load_id[sv] >= 0 || load_collect[sv])) {
               from_load = true;
               break;
            }
         }
         if (from_load) {
            agx_foreach_ssa_dest(I, d)
               load_collect[I->dest[d].value] = I;
         }
         continue;
      }

      agx_foreach_ssa_src(I, si) {
         const unsigned sv = I->src[si].value;
         if (sv < ctx->alloc) {
            ilp_mark_consumed_with_dist(sv, load_id, load_collect, consumed,
                                        &in_flight, NULL, 0, NULL);
         }
      }

      if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         if (in_flight > 0)
            overlapping++;
         in_flight++;
         agx_foreach_ssa_dest(I, d)
            load_id[I->dest[d].value] = (int)lid;
         lid++;
      }
   }

   ralloc_free(load_id);
   ralloc_free(load_collect);
   ralloc_free(consumed);
   return overlapping;
}

void
agx_measure_sample_overlaps(const agx_context *ctx,
                            struct agx_sample_overlap_stats *out)
{
   *out = (struct agx_sample_overlap_stats){0};
   if (!ctx->alloc)
      return;

   void *memctx = ralloc_context(NULL);
   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   bool *in_loop = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   int *sample_id = ralloc_array(memctx, int, ctx->alloc);
   int *mem_id = ralloc_array(memctx, int, ctx->alloc);
   agx_instr **sample_collect = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   agx_instr **mem_collect = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   if (!in_loop || !sample_id || !mem_id || !sample_collect || !mem_collect) {
      ralloc_free(memctx);
      return;
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index) {
            for (unsigned i = succ->index; i <= block->index; ++i)
               in_loop[i] = true;
         }
      }
   }

   agx_foreach_block(ctx, block) {
      const bool loop = block->index < nr_blocks && in_loop[block->index];
      const bool track_agx3b_grad =
         ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;
      unsigned nsamples = 0, nmem = 0, ngrad = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         if (ilp_is_sample(ctx, I)) {
            nsamples++;
            nmem++;
         } else if (track_agx3b_grad && ilp_agx3b_is_bank0_grad_sample(I)) {
            ngrad++;
            nmem++;
         } else if (I->op == AGX_OPCODE_DEVICE_LOAD ||
                    I->op == AGX_OPCODE_LOCAL_LOAD) {
            nmem++;
         }
      }
      if (!loop && nsamples >= 2)
         out->has_nonloop_multi_sample = true;
      if (nmem < 2)
         continue;
      out->has_multi_mem_block = true;

      bool *s_consumed = rzalloc_array(memctx, bool, MAX2(nsamples, 1));
      unsigned *s_issue = rzalloc_array(memctx, unsigned, MAX2(nsamples, 1));
      bool *m_consumed = rzalloc_array(memctx, bool, MAX2(nmem, 1));
      unsigned *m_issue = rzalloc_array(memctx, unsigned, MAX2(nmem, 1));
      const agx_instr **g_instrs =
         ngrad >= 2 ? rzalloc_array(memctx, const agx_instr *, ngrad) : NULL;
      bool *g_consumed =
         ngrad >= 2 ? rzalloc_array(memctx, bool, ngrad) : NULL;
      int *grad_id =
         ngrad >= 2 ? ralloc_array(memctx, int, MAX2(ctx->alloc, 1)) : NULL;
      agx_instr **grad_collect =
         ngrad >= 2
            ? rzalloc_array(memctx, agx_instr *, MAX2(ctx->alloc, 1))
            : NULL;
      if (!s_consumed || !s_issue || !m_consumed || !m_issue)
         continue;

      for (unsigned v = 0; v < ctx->alloc; ++v) {
         sample_id[v] = -1;
         mem_id[v] = -1;
         sample_collect[v] = NULL;
         mem_collect[v] = NULL;
         if (grad_id)
            grad_id[v] = -1;
      }

      unsigned sid = 0, mid = 0, gid = 0;
      unsigned s_in_flight = 0, m_in_flight = 0, g_in_flight = 0;
      unsigned pos = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         if (I->op == AGX_OPCODE_PHI)
            continue;
         if (I->op == AGX_OPCODE_SPLIT &&
             I->src[0].type == AGX_INDEX_NORMAL) {
            const unsigned sv = I->src[0].value;
            if (sv < ctx->alloc) {
               if (sample_id[sv] >= 0) {
                  agx_foreach_ssa_dest(I, d)
                     sample_id[I->dest[d].value] = sample_id[sv];
               } else if (sample_collect[sv]) {
                  agx_foreach_ssa_dest(I, d)
                     sample_collect[I->dest[d].value] = sample_collect[sv];
               }
               if (mem_id[sv] >= 0) {
                  agx_foreach_ssa_dest(I, d)
                     mem_id[I->dest[d].value] = mem_id[sv];
               } else if (mem_collect[sv]) {
                  agx_foreach_ssa_dest(I, d)
                     mem_collect[I->dest[d].value] = mem_collect[sv];
               }
               if (grad_id) {
                  if (grad_id[sv] >= 0) {
                     agx_foreach_ssa_dest(I, d)
                        grad_id[I->dest[d].value] = grad_id[sv];
                  } else if (grad_collect[sv]) {
                     agx_foreach_ssa_dest(I, d)
                        grad_collect[I->dest[d].value] = grad_collect[sv];
                  }
               }
            }
            continue;
         }
         if (I->op == AGX_OPCODE_COLLECT) {
            bool from_s = false, from_m = false, from_g = false;
            agx_foreach_ssa_src(I, si) {
               const unsigned sv = I->src[si].value;
               if (sv < ctx->alloc) {
                  if (sample_id[sv] >= 0 || sample_collect[sv])
                     from_s = true;
                  if (mem_id[sv] >= 0 || mem_collect[sv])
                     from_m = true;
                  if (grad_id && (grad_id[sv] >= 0 || grad_collect[sv]))
                     from_g = true;
               }
            }
            if (from_s) {
               agx_foreach_ssa_dest(I, d)
                  sample_collect[I->dest[d].value] = I;
            }
            if (from_m) {
               agx_foreach_ssa_dest(I, d)
                  mem_collect[I->dest[d].value] = I;
            }
            if (from_g) {
               agx_foreach_ssa_dest(I, d)
                  grad_collect[I->dest[d].value] = I;
            }
            continue;
         }

         /* Mark any SSA sources consumed before issuing a new sample/load so
          * dependent fetches do not count as overlapping their producer. */
         agx_foreach_ssa_src(I, si) {
            const unsigned sv = I->src[si].value;
            if (sv < ctx->alloc) {
               ilp_mark_consumed_with_dist(sv, sample_id, sample_collect,
                                           s_consumed, &s_in_flight, s_issue,
                                           pos,
                                           loop ? NULL : &out->nonloop_issue_dist);
               ilp_mark_consumed_with_dist(sv, mem_id, mem_collect,
                                           m_consumed, &m_in_flight, m_issue,
                                           pos,
                                           loop ? &out->loop_mem_issue_dist
                                                : &out->nonloop_mem_issue_dist);
               if (grad_id) {
                  ilp_mark_consumed_with_dist(sv, grad_id, grad_collect,
                                              g_consumed, &g_in_flight, NULL,
                                              pos, NULL);
               }
            }
         }

         if (ilp_is_sample(ctx, I)) {
            const uint32_t s_ov = MIN2(s_in_flight, 8u);
            const uint32_t m_ov = MIN2(m_in_flight, 8u);
            if (!loop) {
               out->nonloop_overlaps += s_ov;
               out->nonloop_mem_overlaps += m_ov;
            } else {
               out->loop_overlaps += s_ov;
               out->loop_mem_overlaps += m_ov;
            }
            s_issue[sid] = pos;
            m_issue[mid] = pos;
            s_in_flight++;
            m_in_flight++;
            agx_foreach_ssa_dest(I, d) {
               sample_id[I->dest[d].value] = (int)sid;
               mem_id[I->dest[d].value] = (int)mid;
            }
            sid++;
            mid++;
         } else if (grad_id && ilp_agx3b_is_bank0_grad_sample(I)) {
            /* AGX3B LOD_GRAD samples share sampler staging bank 0, so only
             * consecutive/in-flight samples with identical coords, layer, and
             * gradients overlap via stage_cache without a bank-0 stall. */
            unsigned matching_grads = 0;
            for (unsigned gi = 0; gi < gid; ++gi) {
               if (!g_consumed[gi] &&
                   ilp_agx3b_grad_samples_share_bank0(g_instrs[gi], I))
                  matching_grads++;
            }
            const uint32_t g_ov = MIN2(matching_grads, 8u);
            if (!loop) {
               out->nonloop_overlaps += g_ov;
               out->nonloop_mem_overlaps += g_ov;
            } else {
               out->loop_overlaps += g_ov;
               out->loop_mem_overlaps += g_ov;
            }
            g_instrs[gid] = I;
            g_in_flight++;
            agx_foreach_ssa_dest(I, d)
               grad_id[I->dest[d].value] = (int)gid;
            gid++;
         } else if (I->op == AGX_OPCODE_DEVICE_LOAD ||
                    I->op == AGX_OPCODE_LOCAL_LOAD) {
            const uint32_t m_ov = MIN2(m_in_flight, 8u);
            if (!loop)
               out->nonloop_mem_overlaps += m_ov;
            else
               out->loop_mem_overlaps += m_ov;
            m_issue[mid] = pos;
            m_in_flight++;
            agx_foreach_ssa_dest(I, d)
               mem_id[I->dest[d].value] = (int)mid;
            mid++;
         }
         pos++;
      }

      if (!loop) {
         for (unsigned s = 0; s < sid; ++s) {
            if (!s_consumed[s]) {
               const unsigned dist = pos > s_issue[s] ? pos - s_issue[s] : 0u;
               out->nonloop_issue_dist += MIN2(dist, 64u);
            }
         }
      }
      uint32_t *mem_dist_out =
         loop ? &out->loop_mem_issue_dist : &out->nonloop_mem_issue_dist;
      for (unsigned m = 0; m < mid; ++m) {
         if (!m_consumed[m]) {
            const unsigned dist = pos > m_issue[m] ? pos - m_issue[m] : 0u;
            *mem_dist_out += MIN2(dist, 64u);
         }
      }
   }

   ralloc_free(memctx);
}

/* Count pure, non-coherent load blocks (>= 3 device loads) that keep at least
 * two independent nearby-load streams simultaneously in flight before their
 * first real consumer (ignoring SPLIT/COLLECT plumbing). */
uint32_t
agx_count_pure_load_stream_overlaps(const agx_context *ctx)
{
   if (!ctx->alloc)
      return 0;

   void *memctx = ralloc_context(NULL);
   int *load_id = ralloc_array(memctx, int, ctx->alloc);
   agx_instr **collect_def = rzalloc_array(memctx, agx_instr *, ctx->alloc);
   if (!load_id || !collect_def) {
      ralloc_free(memctx);
      return 0;
   }

   uint32_t overlapping_blocks = 0;
   agx_foreach_block(ctx, block) {
      if (!ilp_is_pure_noncoherent_load_block(block))
         continue;

      unsigned nloads = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD)
            nloads++;
      }
      if (nloads < 3)
         continue;

      const agx_instr **anchors =
         rzalloc_array(memctx, const agx_instr *, nloads);
      unsigned *load_stream = rzalloc_array(memctx, unsigned, nloads);
      unsigned *stream_active = rzalloc_array(memctx, unsigned, nloads);
      bool *consumed = rzalloc_array(memctx, bool, nloads);
      if (!anchors || !load_stream || !stream_active || !consumed)
         continue;

      for (unsigned v = 0; v < ctx->alloc; ++v) {
         load_id[v] = -1;
         collect_def[v] = NULL;
      }

      unsigned nstreams = 0, lid = 0;
      unsigned active_streams = 0, max_active_streams = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         if (I->op == AGX_OPCODE_DEVICE_LOAD) {
            unsigned s = nstreams;
            for (unsigned k = 0; k < nstreams; ++k) {
               if (ilp_nearby_load_stream(anchors[k], I)) {
                  s = k;
                  break;
               }
            }
            if (s == nstreams)
               anchors[nstreams++] = I;
            load_stream[lid] = s;
            if (stream_active[s]++ == 0) {
               active_streams++;
               max_active_streams = MAX2(max_active_streams, active_streams);
            }
            agx_foreach_ssa_dest(I, d)
               load_id[I->dest[d].value] = (int)lid;
            lid++;
         } else if (I->op == AGX_OPCODE_SPLIT &&
                    I->src[0].type == AGX_INDEX_NORMAL) {
            const unsigned sv = I->src[0].value;
            if (load_id[sv] >= 0) {
               agx_foreach_ssa_dest(I, d)
                  load_id[I->dest[d].value] = load_id[sv];
            } else if (collect_def[sv]) {
               agx_foreach_ssa_dest(I, d)
                  collect_def[I->dest[d].value] = collect_def[sv];
            }
         } else if (I->op == AGX_OPCODE_COLLECT) {
            bool from_load = false;
            agx_foreach_ssa_src(I, si) {
               const unsigned sv = I->src[si].value;
               if (load_id[sv] >= 0 || collect_def[sv]) {
                  from_load = true;
                  break;
               }
            }
            if (from_load) {
               agx_foreach_ssa_dest(I, d)
                  collect_def[I->dest[d].value] = I;
            }
         } else {
            agx_foreach_ssa_src(I, si) {
               ilp_mark_consumed_ssa(I->src[si].value, load_id, collect_def,
                                     consumed, NULL, NULL, NULL, NULL, NULL,
                                     NULL, load_stream, stream_active,
                                     &active_streams);
            }
         }
      }

      if (max_active_streams >= 2)
         overlapping_blocks++;
   }

   ralloc_free(memctx);
   return overlapping_blocks;
}

/* Count simultaneous in-flight DEVICE_LOAD overlaps across an instruction order
 * (ignoring SPLIT/COLLECT plumbing), mirroring agx_measure_sample_overlaps().
 * Used to ensure ILP rescheduling does not break batched wide device-load
 * groups produced by spill rescue. */
static unsigned
ilp_order_dev_load_overlaps(const agx_context *ctx,
                            struct sched_node *const *arr, unsigned n)
{
   if (!ctx->alloc || n < 2)
      return 0;

   unsigned nmem = 0;
   for (unsigned i = 0; i < n; ++i) {
      if (arr[i]->instr->op == AGX_OPCODE_DEVICE_LOAD)
         nmem++;
   }
   if (nmem < 2)
      return 0;

   int *mem_id = malloc(ctx->alloc * sizeof(*mem_id));
   const agx_instr **mem_collect = calloc(ctx->alloc, sizeof(*mem_collect));
   bool *consumed = calloc(nmem, sizeof(*consumed));
   if (!mem_id || !mem_collect || !consumed) {
      free(mem_id);
      free(mem_collect);
      free(consumed);
      return 0;
   }
   for (unsigned v = 0; v < ctx->alloc; ++v)
      mem_id[v] = -1;

   unsigned mid = 0, in_flight = 0, overlaps = 0;
   for (unsigned i = 0; i < n; ++i) {
      const agx_instr *I = arr[i]->instr;
      if (I->op == AGX_OPCODE_PHI)
         continue;
      if (I->op == AGX_OPCODE_SPLIT && I->src[0].type == AGX_INDEX_NORMAL) {
         const unsigned sv = I->src[0].value;
         if (sv < ctx->alloc) {
            if (mem_id[sv] >= 0) {
               agx_foreach_ssa_dest(I, d)
                  mem_id[I->dest[d].value] = mem_id[sv];
            } else if (mem_collect[sv]) {
               agx_foreach_ssa_dest(I, d)
                  mem_collect[I->dest[d].value] = mem_collect[sv];
            }
         }
         continue;
      }
      if (I->op == AGX_OPCODE_COLLECT) {
         bool from_m = false;
         agx_foreach_ssa_src(I, si) {
            const unsigned sv = I->src[si].value;
            if (sv < ctx->alloc && (mem_id[sv] >= 0 || mem_collect[sv])) {
               from_m = true;
               break;
            }
         }
         if (from_m) {
            agx_foreach_ssa_dest(I, d)
               mem_collect[I->dest[d].value] = I;
         }
         continue;
      }
      agx_foreach_ssa_src(I, si) {
         const unsigned sv = I->src[si].value;
         if (sv >= ctx->alloc)
            continue;
         if (mem_id[sv] >= 0 && !consumed[mem_id[sv]]) {
            consumed[mem_id[sv]] = true;
            in_flight--;
         } else if (mem_collect[sv]) {
            const agx_instr *col = mem_collect[sv];
            agx_foreach_ssa_src(col, ci) {
               const unsigned cv = col->src[ci].value;
               if (cv < ctx->alloc && mem_id[cv] >= 0 && !consumed[mem_id[cv]]) {
                  consumed[mem_id[cv]] = true;
                  in_flight--;
               }
            }
         }
      }
      if (I->op == AGX_OPCODE_DEVICE_LOAD) {
         overlaps += in_flight;
         agx_foreach_ssa_dest(I, d)
            mem_id[I->dest[d].value] = (int)mid;
         mid++;
         in_flight++;
      }
   }

   free(mem_id);
   free(mem_collect);
   free(consumed);
   return overlaps;
}

static bool
ilp_schedule_block_with_width(agx_context *ctx, agx_block *block, void *memctx,
                              bool native_uniforms, unsigned alu_latency,
                              unsigned load_latency, signed slack, signed cap,
                              const uint8_t *size16, bool place_exit_compare,
                              bool order_edges_free, signed fwd_cap,
                              unsigned hoist_samples, bool hoist_past_writes,
                              bool hoist_loads, bool loads_in_flight,
                              bool interleave_alu, bool split_int_pipes,
                              bool interleave_in_flight, bool chained_loads,
                              bool sfu_ilp, bool pin_tile_loads,
                              bool strict_ra_cap, bool vertex_sfu_ilp,
                              unsigned width_budget_halves,
                              bool drain_samples,
                              bool drain_over_cap,
                              struct sched_dag_state *dag_state)
{
   struct util_dynarray all;
   const bool reorder_indep_loads =
      (chained_loads && hoist_loads && loads_in_flight) ||
      (ctx->is_preamble && chained_loads);
   struct dag *dag = create_dag(ctx, block, memctx, native_uniforms, &all,
                                dag_state, hoist_past_writes,
                                reorder_indep_loads);
   if (!dag)
      return false;

   /* The ILP tables also expire when the next DAG is built. */
   memctx = dag;
   const unsigned n = util_dynarray_num_elements(&all, struct sched_node *);
   if (n < 3)
      return false;
   struct sched_node **nodes = all.data;

   if (pin_tile_loads) {
      bool has_load = false;
      unsigned last_load = 0;
      for (unsigned i = 0; i < n; ++i) {
         const enum agx_opcode op = nodes[i]->instr->op;
         if (op == AGX_OPCODE_LD_TILE || op == AGX_OPCODE_TEXTURE_SAMPLE ||
             op == AGX_OPCODE_TEXTURE_LOAD || op == AGX_OPCODE_IMAGE_LOAD) {
            last_load = i;
            has_load = true;
         }
      }
      if (has_load) {
         /* Keep the prefix through the last tile/texture read in pressure order
          * so loads and their immediate format conversions never hoist across
          * each other, reorder across a preceding WAIT_PIX, or grow live load
          * state; schedule the post-load SFU/ALU body strictly inside the
          * block's register granule. */
         for (unsigned i = 1; i <= last_load; ++i)
            add_dep(nodes[i], nodes[i - 1]);
         for (unsigned i = last_load + 1; i < n; ++i)
            add_dep(nodes[i], nodes[last_load]);
      }
   }

   unsigned *ndeps = rzalloc_array(memctx, unsigned, n);
   unsigned *height = rzalloc_array(memctx, unsigned, n);
   unsigned *ready = rzalloc_array(memctx, unsigned, n);
   const unsigned ready_words = BITSET_WORDS(n);
   BITSET_WORD ready_bits_stack[BITSET_WORDS(2048)];
   BITSET_WORD *ready_bits =
      ready_words <= ARRAY_SIZE(ready_bits_stack)
         ? ready_bits_stack
         : ralloc_array(memctx, BITSET_WORD, ready_words);
   bool *has_alu_dep = rzalloc_array(memctx, bool, n);
   struct util_dynarray *dependents =
      rzalloc_array(memctx, struct util_dynarray, n);
   struct sched_node **order = rzalloc_array(memctx, struct sched_node *, n);
   if (!ndeps || !height || !ready || !ready_bits || !has_alu_dep ||
       !dependents || !order)
      return false;
   memset(ready_bits, 0, ready_words * sizeof(BITSET_WORD));

   for (unsigned i = 0; i < n; ++i)
      util_dynarray_init(&dependents[i], memctx);

   /* Edges run from a dependent (parent) to its dependency (child). */
   for (unsigned i = 0; i < n; ++i) {
      util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, edge) {
         const struct sched_node *child = (const struct sched_node *)edge->child;
         ndeps[i]++;
         util_dynarray_append(&dependents[child->index], i);
      }
   }

   /* Defer colour tile reads (WAIT_PIX(0x8/0xC) -> LD_TILE) and everything
    * reachable from them until independent work in the block has issued.
    *
    * WAIT_PIX(0x8) acquires the per-pixel colour read interlock, stalling the
    * warp behind any older overlapping fragment at the same pixel until that
    * fragment completes ST_TILE. Because LD_TILE has no shading SSA inputs and
    * WAIT_PIX has only non-data ordering edges from prior samples, with
    * order_edges_free the list scheduler otherwise makes WAIT_PIX(0x8) and
    * LD_TILE ready immediately after the last texture sample, pulling texture
    * scoreboard waits and post-sample shading inside the pixel lock.
    *
    * Depth/stencil waits (writeout == 1), pure-store MRT blocks without
    * LD_TILE, and pin_tile_loads are unaffected. */
   bool *tile_read_tail = NULL;
   if (!pin_tile_loads) {
      bool *after_read_wait = NULL;
      bool has_guarded_tile_read = false;
      for (unsigned i = 0; i < n; ++i) {
         const agx_instr *I = nodes[i]->instr;
         if (I->op == AGX_OPCODE_WAIT_PIX && (I->writeout & 0x8)) {
            if (!after_read_wait) {
               after_read_wait = rzalloc_array(memctx, bool, n);
               if (!after_read_wait)
                  return false;
            }
            after_read_wait[i] = true;
         }
         if (after_read_wait && after_read_wait[i]) {
            if (I->op == AGX_OPCODE_LD_TILE)
               has_guarded_tile_read = true;
            util_dynarray_foreach(&dependents[i], unsigned, d)
               after_read_wait[*d] = true;
         }
      }
      if (has_guarded_tile_read)
         tile_read_tail = after_read_wait;
   }

   /* Dependents always follow their dependencies in the original order, so
    * a reverse sweep computes the critical-path height. */
   for (unsigned i = n; i-- > 0;) {
      const unsigned lat =
         ilp_latency(ctx, nodes[i]->instr, alu_latency, load_latency, sfu_ilp,
                     vertex_sfu_ilp);
      unsigned h = lat;
      util_dynarray_foreach(&dependents[i], unsigned, d) {
         const bool data = !order_edges_free ||
            ilp_reads_result(nodes[*d]->instr, nodes[i]->instr);
         h = MAX2(h, (data ? lat : 1) + height[*d]);
      }
      height[i] = h;
   }

   /* With hoist_samples, the order is the original one except that each
    * sample, together with the instructions it depends on, moves up as far as
    * its dependencies allow, at most hoist_samples samples ahead of the
    * first unissued one. first_sample[i] is the ordinal of the first sample
    * that node i feeds (itself for a sample). */
   const bool in_flight = hoist_samples && loads_in_flight;
   const bool width_mode = in_flight && width_budget_halves > 0;
   unsigned *first_sample = NULL;
   unsigned *sample_halves = NULL;
   unsigned *sample_stream = NULL;
   unsigned *sample_node = NULL;
   bool *sample_is_vec = NULL;
   bool *sample_is_wide = NULL;
   bool *sample_has_consumer = NULL;
   unsigned num_samples = 0;
   bool chained_depth_order = false;
   unsigned num_streams = 0;
   unsigned last_vec_ord = ~0u;
   int prev_vec_node = -1;
   unsigned issued_samples = 0;
   /* With hoist_past_writes the window instead starts at the number of
    * memory writes already issued: a copy loop then keeps hoist_samples
    * reads in flight ahead of the write that consumes the oldest one. */
   unsigned issued_writes = 0;
   if (hoist_samples) {
      first_sample = rzalloc_array(memctx, unsigned, n);
      if (!first_sample)
         return false;
      const agx_instr **stream_anchor = NULL;
      if (width_mode) {
         sample_halves = rzalloc_array(memctx, unsigned, n);
         sample_stream = rzalloc_array(memctx, unsigned, n);
         sample_node = rzalloc_array(memctx, unsigned, n);
         sample_is_vec = rzalloc_array(memctx, bool, n);
         sample_is_wide = rzalloc_array(memctx, bool, n);
         sample_has_consumer = rzalloc_array(memctx, bool, n);
         stream_anchor = rzalloc_array(memctx, const agx_instr *, n);
         if (!sample_halves || !sample_stream || !sample_node ||
             !sample_is_vec || !sample_is_wide || !sample_has_consumer ||
             !stream_anchor)
            return false;
      }
      const bool agx3b =
         ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;
      BITSET_WORD *branch_cone_ssa = NULL;
      BITSET_WORD *consumed_in_block = NULL;
      bool load_dep_if = false;
      if (agx3b && ctx->alloc) {
         branch_cone_ssa =
            rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
         consumed_in_block =
            rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
         if (branch_cone_ssa && consumed_in_block) {
            load_dep_if = agx3_block_has_load_dependent_if(
               ctx, block, branch_cone_ssa, consumed_in_block);
         }
      }
      unsigned ordinal = 0;
      for (unsigned i = 0; i < n; ++i) {
         const agx_instr *I = nodes[i]->instr;
         const bool skip_indep =
            load_dep_if && agx3_instr_is_async_load(I) &&
            agx3_load_is_independent_live_out(I, branch_cone_ssa,
                                              consumed_in_block);
         if (!skip_indep && ilp_is_hoisted(ctx, I, hoist_loads)) {
            if (width_mode) {
               unsigned raw_h = 0, ra_h = 0;
               agx_foreach_ssa_dest(I, d) {
                  const unsigned sz = agx_index_size_16(I->dest[d]);
                  raw_h += sz;
                  ra_h += util_next_power_of_two(sz);
               }
               sample_halves[ordinal] = MAX2(ra_h, 1u);
               sample_node[ordinal] = i;
               sample_is_vec[ordinal] = raw_h >= 4;
               sample_is_wide[ordinal] = raw_h >= 6;
               unsigned s = num_streams;
               if (I->op == AGX_OPCODE_DEVICE_LOAD && !I->coherent) {
                  for (unsigned k = 0; k < num_streams; ++k) {
                     if (ilp_nearby_load_stream(stream_anchor[k], I)) {
                        s = k;
                        break;
                     }
                  }
               }
               if (s == num_streams)
                  stream_anchor[num_streams++] = I;
               sample_stream[ordinal] = s;
            }
            first_sample[i] = ordinal++;
         } else {
            first_sample[i] = ~0u;
         }
      }
      num_samples = ordinal;
      if (ctx->stage == MESA_SHADER_VERTEX && in_flight && chained_loads &&
          !width_mode && num_samples > 1) {
         /* For pure device/local load chains (no texture samples, whose
          * bindless descriptor->sample schedules keep their interleaved
          * source order), order loads by pointer-chase depth so independent
          * outer loads (depth 0) enter the hoist window ahead of deeper
          * dependent loads. Within each depth, prioritize longer remaining
          * pointer-chase chains (load_height descending) and then consumers
          * of earlier-issued parent loads (parent_ord ascending) so parent
          * registers die quickly and multi-hop chains launch first. At depth
          * 0, share the highest chain height across same-base device loads
          * so ascending-offset bursts stay grouped in original order. */
         bool any_tex_sample = false;
         for (unsigned i = 0; i < n; ++i) {
            if (first_sample[i] != ~0u && ilp_is_sample(ctx, nodes[i]->instr)) {
               any_tex_sample = true;
               break;
            }
         }
         unsigned *load_depth =
            !any_tex_sample ? rzalloc_array(memctx, unsigned, n) : NULL;
         unsigned *load_height =
            !any_tex_sample ? rzalloc_array(memctx, unsigned, n) : NULL;
         if (load_depth && load_height) {
            unsigned max_depth = 0;
            for (unsigned i = 0; i < n; ++i) {
               const bool is_h = first_sample[i] != ~0u;
               if (is_h)
                  max_depth = MAX2(max_depth, load_depth[i]);
               const unsigned next_d = load_depth[i] + is_h;
               util_dynarray_foreach(&dependents[i], unsigned, d)
                  load_depth[*d] = MAX2(load_depth[*d], next_d);
            }
            if (max_depth > 0) {
               for (unsigned i = n; i-- > 0;) {
                  unsigned h = 0;
                  util_dynarray_foreach(&dependents[i], unsigned, d) {
                     const bool d_is_h = first_sample[*d] != ~0u;
                     h = MAX2(h, load_height[*d] + d_is_h);
                  }
                  load_height[i] = h;
               }

               unsigned *lvl_nodes = ralloc_array(memctx, unsigned, num_samples);
               unsigned *lvl_prio = ralloc_array(memctx, unsigned, num_samples);
               unsigned *lvl_parent = ralloc_array(memctx, unsigned, num_samples);
               unsigned *parent_ord = ralloc_array(memctx, unsigned, n);
               if (lvl_nodes && lvl_prio && lvl_parent && parent_ord) {
                  chained_depth_order = true;
                  for (unsigned i = 0; i < n; ++i)
                     parent_ord[i] = ~0u;
                  unsigned depth_ord = 0;
                  for (unsigned d = 0; d <= max_depth; ++d) {
                     unsigned nr_lvl = 0;
                     for (unsigned i = 0; i < n; ++i) {
                        if (first_sample[i] != ~0u && load_depth[i] == d) {
                           lvl_nodes[nr_lvl] = i;
                           lvl_prio[nr_lvl] = load_height[i];
                           lvl_parent[nr_lvl] =
                              d == 0 ? 0u : parent_ord[i];
                           nr_lvl++;
                        }
                     }
                     if (d == 0) {
                        for (unsigned a = 0; a < nr_lvl; ++a) {
                           const agx_instr *Ia = nodes[lvl_nodes[a]]->instr;
                           if (Ia->op != AGX_OPCODE_DEVICE_LOAD)
                              continue;
                           for (unsigned b = a + 1; b < nr_lvl; ++b) {
                              const agx_instr *Ib = nodes[lvl_nodes[b]]->instr;
                              if (Ib->op == AGX_OPCODE_DEVICE_LOAD &&
                                  agx_is_equiv(Ia->src[0], Ib->src[0])) {
                                 const unsigned m =
                                    MAX2(lvl_prio[a], lvl_prio[b]);
                                 lvl_prio[a] = m;
                                 lvl_prio[b] = m;
                              }
                           }
                        }
                     }
                     /* Stable selection sort by (prio desc, parent_ord asc,
                      * original block order asc). */
                     for (unsigned a = 0; a < nr_lvl; ++a) {
                        unsigned best_idx = a;
                        for (unsigned b = a + 1; b < nr_lvl; ++b) {
                           if (lvl_prio[b] > lvl_prio[best_idx] ||
                               (lvl_prio[b] == lvl_prio[best_idx] &&
                                lvl_parent[b] < lvl_parent[best_idx]) ||
                               (lvl_prio[b] == lvl_prio[best_idx] &&
                                lvl_parent[b] == lvl_parent[best_idx] &&
                                lvl_nodes[b] < lvl_nodes[best_idx]))
                              best_idx = b;
                        }
                        if (best_idx != a) {
                           unsigned tn = lvl_nodes[a];
                           unsigned tp = lvl_prio[a];
                           unsigned tpar = lvl_parent[a];
                           lvl_nodes[a] = lvl_nodes[best_idx];
                           lvl_prio[a] = lvl_prio[best_idx];
                           lvl_parent[a] = lvl_parent[best_idx];
                           lvl_nodes[best_idx] = tn;
                           lvl_prio[best_idx] = tp;
                           lvl_parent[best_idx] = tpar;
                        }
                        first_sample[lvl_nodes[a]] = depth_ord++;
                     }
                     /* Propagate newly assigned depth-d ordinals forward to
                      * descendants so depth-(d+1) loads know their earliest
                      * parent load ordinal. */
                     if (d < max_depth) {
                        for (unsigned i = 0; i < n; ++i) {
                           unsigned p = parent_ord[i];
                           if (first_sample[i] != ~0u && load_depth[i] == d)
                              p = MIN2(p, first_sample[i]);
                           if (p != ~0u) {
                              util_dynarray_foreach(&dependents[i], unsigned,
                                                    dep) {
                                 parent_ord[*dep] = MIN2(parent_ord[*dep], p);
                              }
                           }
                        }
                     }
                  }
               }
            }
         }
      }
      for (unsigned i = n; i-- > 0;) {
         util_dynarray_foreach(&dependents[i], unsigned, d)
            first_sample[i] = MIN2(first_sample[i], first_sample[*d]);
      }
   }

   /* With a register cap, track pressure forward: a value defined in this
    * block occupies its halves from its definition until its last use here,
    * or to the end when it is live out. Values from earlier blocks are not
    * counted, so the cap applies to what this block adds. While the cap is
    * reached, prefer instructions that define nothing (stores) and then the
    * smallest definitions; the final check below still measures the result
    * exactly. */
   unsigned *uses_left = NULL;
   bool *dies = NULL;
   signed live = 0;
   signed eff_fwd_cap = fwd_cap;
   if (fwd_cap > 0 || width_mode) {
      uses_left = rzalloc_array(memctx, unsigned, MAX2(ctx->alloc, 1));
      dies = rzalloc_array(memctx, bool, MAX2(ctx->alloc, 1));
      if (!uses_left || !dies)
         return false;
      for (unsigned i = 0; i < n; ++i) {
         agx_foreach_ssa_src(nodes[i]->instr, si)
            uses_left[nodes[i]->instr->src[si].value]++;
         agx_foreach_ssa_dest(nodes[i]->instr, d) {
            dies[nodes[i]->instr->dest[d].value] =
               !u_sparse_bitset_test(&block->live_out,
                                     nodes[i]->instr->dest[d].value);
         }
      }
      /* Trailing control flow keeps its operands alive. */
      agx_foreach_instr_in_block(block, I) {
         if (!instr_after_logical_end(I))
            continue;
         agx_foreach_ssa_src(I, si)
            dies[I->src[si].value] = false;
      }
      /* Loop-carried PHIs in loop headers are already live on block entry; do
       * not charge live ones against the forward budget for temporaries added
       * inside this block. Dead PHIs contribute 0 net live halves, and non-loop
       * merge PHIs keep the original fwd_cap brake intact. */
      if (fwd_cap > 0 && block->loop_header) {
         for (unsigned i = 0; i < n; ++i) {
            if (nodes[i]->instr->op != AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_dest(nodes[i]->instr, d) {
               const unsigned v = nodes[i]->instr->dest[d].value;
               if (uses_left[v] > 0 || !dies[v])
                  eff_fwd_cap += agx_index_size_16(nodes[i]->instr->dest[d]);
            }
         }
      }
   }

   /* With loads_in_flight, the window starts at the number of hoisted loads
    * whose results something scheduled has already read, so it bounds the
    * loads in flight. Counting the loads issued instead lets every issued
    * load extend the window, which hoists all of the block's loads to its
    * top. */
   unsigned consumed_loads = 0;
   unsigned drain_until_idx = 0;
   int *load_node = NULL;
   agx_instr **collect_def = NULL;
   bool *consumed = NULL;
   bool *drain_load = NULL;
   unsigned *load_chans_left = NULL;
   unsigned *next_drain_idx = NULL;
   BITSET_WORD *ssa_consumed = NULL;
   BITSET_WORD *from_load = NULL;
   uint8_t *load_live_halves = NULL;
   uint8_t *addr_live_halves = NULL;
   unsigned *addr_uses_left = NULL;
   unsigned *stream_in_flight = NULL;
   bool *addr_started = NULL;
   signed outstanding_dest_halves = 0;
   signed in_flight_addr_halves = 0;
   if (in_flight) {
      load_node = ralloc_array(memctx, int, MAX2(ctx->alloc, 1));
      collect_def = rzalloc_array(memctx, agx_instr *, MAX2(ctx->alloc, 1));
      consumed = rzalloc_array(memctx, bool, n);
      if (!load_node || !collect_def || !consumed)
         return false;
      if (width_mode) {
         load_live_halves = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
         addr_live_halves = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
         addr_uses_left = rzalloc_array(memctx, unsigned, MAX2(ctx->alloc, 1));
         stream_in_flight = rzalloc_array(memctx, unsigned, MAX2(num_streams, 1));
         addr_started = rzalloc_array(memctx, bool, MAX2(num_samples, 1));
         if (!load_live_halves || !addr_live_halves || !addr_uses_left ||
             !stream_in_flight || !addr_started)
            return false;
      }
      for (unsigned v = 0; v < ctx->alloc; ++v)
         load_node[v] = -1;
      for (unsigned i = 0; i < n; ++i) {
         if (ilp_is_hoisted(ctx, nodes[i]->instr, hoist_loads)) {
            agx_foreach_ssa_dest(nodes[i]->instr, d) {
               const unsigned dv = nodes[i]->instr->dest[d].value;
               load_node[dv] = i;
               if (width_mode)
                  load_live_halves[dv] =
                     util_next_power_of_two(agx_index_size_16(nodes[i]->instr->dest[d]));
            }
         } else if (nodes[i]->instr->op == AGX_OPCODE_SPLIT &&
                    nodes[i]->instr->src[0].type == AGX_INDEX_NORMAL) {
            const unsigned sv = nodes[i]->instr->src[0].value;
            const int l = load_node[sv];
            if (l >= 0) {
               agx_foreach_ssa_dest(nodes[i]->instr, d) {
                  const unsigned dv = nodes[i]->instr->dest[d].value;
                  load_node[dv] = l;
                  if (width_mode)
                     load_live_halves[dv] =
                        util_next_power_of_two(agx_index_size_16(nodes[i]->instr->dest[d]));
               }
            } else if (collect_def[sv]) {
               agx_instr *col = collect_def[sv];
               bool exact_channels = col->nr_srcs == nodes[i]->instr->nr_dests;
               if (exact_channels) {
                  agx_foreach_ssa_dest(nodes[i]->instr, d) {
                     if (agx_index_size_16(col->src[d]) !=
                         agx_index_size_16(nodes[i]->instr->dest[d])) {
                        exact_channels = false;
                        break;
                     }
                  }
               }
               if (exact_channels) {
                  agx_foreach_ssa_dest(nodes[i]->instr, d) {
                     if (col->src[d].type != AGX_INDEX_NORMAL)
                        continue;
                     const unsigned cv = col->src[d].value;
                     const unsigned dv = nodes[i]->instr->dest[d].value;
                     if (load_node[cv] >= 0) {
                        load_node[dv] = load_node[cv];
                        if (width_mode)
                           load_live_halves[dv] =
                              util_next_power_of_two(agx_index_size_16(nodes[i]->instr->dest[d]));
                     } else if (collect_def[cv]) {
                        collect_def[dv] = collect_def[cv];
                        if (width_mode && load_live_halves[cv] > 0)
                           load_live_halves[dv] =
                              util_next_power_of_two(agx_index_size_16(nodes[i]->instr->dest[d]));
                     }
                  }
               } else {
                  agx_foreach_ssa_dest(nodes[i]->instr, d) {
                     const unsigned dv = nodes[i]->instr->dest[d].value;
                     collect_def[dv] = col;
                     if (width_mode && load_live_halves[sv] > 0)
                        load_live_halves[dv] =
                           util_next_power_of_two(agx_index_size_16(nodes[i]->instr->dest[d]));
                  }
               }
            }
         } else if (nodes[i]->instr->op == AGX_OPCODE_COLLECT) {
            bool from_load = false;
            unsigned sum_h = 0;
            agx_foreach_ssa_src(nodes[i]->instr, si) {
               const unsigned sv = nodes[i]->instr->src[si].value;
               if (load_node[sv] >= 0 || collect_def[sv]) {
                  from_load = true;
                  if (width_mode) {
                     bool seen = false;
                     agx_foreach_ssa_src(nodes[i]->instr, sj) {
                        if (sj < si && nodes[i]->instr->src[sj].value == sv) {
                           seen = true;
                           break;
                        }
                     }
                     if (!seen)
                        sum_h += load_live_halves[sv];
                  } else {
                     break;
                  }
               }
            }
            if (from_load) {
               agx_foreach_ssa_dest(nodes[i]->instr, d) {
                  const unsigned dv = nodes[i]->instr->dest[d].value;
                  collect_def[dv] = nodes[i]->instr;
                  if (width_mode && sum_h > 0) {
                     const unsigned cap_h =
                        util_next_power_of_two(agx_index_size_16(nodes[i]->instr->dest[d]));
                     load_live_halves[dv] = (uint8_t)MIN2(sum_h, cap_h);
                  }
               }
            }
         }
      }
      if (width_mode) {
         /* Only loads with a real in-block consumer (past SPLIT/COLLECT
          * plumbing) are hoisted ahead of in-block ALU; pure live-out loads
          * stay deferred until in-block pressure drains. */
         bool *node_has_consumer = rzalloc_array(memctx, bool, n);
         if (!node_has_consumer)
            return false;
         for (unsigned i = 0; i < n; ++i) {
            const agx_instr *I = nodes[i]->instr;
            if (I->op == AGX_OPCODE_SPLIT || I->op == AGX_OPCODE_COLLECT)
               continue;
            agx_foreach_ssa_src(I, si) {
               ilp_mark_consumed_ssa(I->src[si].value, load_node, collect_def,
                                     node_has_consumer, NULL, NULL, NULL, NULL,
                                     NULL, NULL, NULL, NULL, NULL);
            }
         }
         unsigned vec_count = 0;
         unsigned prev_ord = ~0u;
         for (unsigned ord = 0; ord < num_samples; ++ord) {
            sample_has_consumer[ord] = node_has_consumer[sample_node[ord]];
            if (sample_has_consumer[ord] && sample_is_vec[ord]) {
               prev_ord = last_vec_ord;
               last_vec_ord = ord;
               vec_count++;
            }
         }
         if (vec_count >= 2 && prev_ord != ~0u)
            prev_vec_node = (int)sample_node[prev_ord];
         else
            last_vec_ord = ~0u;

         /* Charge in-block address-setup lifetimes separately from load
          * destination lifetimes (disjoint from load_live_halves). */
         for (unsigned i = 0; i < n; ++i) {
            const agx_instr *I = nodes[i]->instr;
            if (ilp_is_hoisted(ctx, I, hoist_loads) ||
                first_sample[i] >= num_samples || I->op == AGX_OPCODE_PHI)
               continue;
            agx_foreach_ssa_dest(I, d) {
               const unsigned dv = I->dest[d].value;
               if (load_live_halves[dv] == 0)
                  addr_live_halves[dv] =
                     util_next_power_of_two(agx_index_size_16(I->dest[d]));
            }
         }
         for (unsigned i = 0; i < n; ++i) {
            if (first_sample[i] >= num_samples)
               continue;
            const agx_instr *I = nodes[i]->instr;
            agx_foreach_ssa_src(I, si) {
               const unsigned sv = I->src[si].value;
               if (addr_live_halves[sv] > 0)
                  addr_uses_left[sv]++;
            }
         }
      } else if (!chained_loads && drain_samples) {
         unsigned nr_hoisted_samples = 0;
         for (unsigned i = 0; i < n; ++i) {
            if (ilp_is_sample(ctx, nodes[i]->instr))
               nr_hoisted_samples++;
         }
         if (nr_hoisted_samples >= 2) {
            const unsigned ssa_words = BITSET_WORDS(MAX2(ctx->alloc, 1));
            load_chans_left = rzalloc_array(memctx, unsigned, n);
            drain_load = rzalloc_array(memctx, bool, n);
            next_drain_idx = rzalloc_array(memctx, unsigned, n);
            ssa_consumed = rzalloc_array(memctx, BITSET_WORD, ssa_words);
            from_load = rzalloc_array(memctx, BITSET_WORD, ssa_words);
            if (!load_chans_left || !drain_load || !next_drain_idx ||
                !ssa_consumed || !from_load)
               return false;
            int prev_sample_idx = -1;
            for (unsigned i = 0; i < n; ++i) {
               if (ilp_is_sample(ctx, nodes[i]->instr)) {
                  drain_load[i] = true;
                  if (prev_sample_idx >= 0)
                     next_drain_idx[prev_sample_idx] = i;
                  prev_sample_idx = (int)i;
               }
            }
            for (unsigned i = 0; i < n; ++i) {
               const agx_instr *I = nodes[i]->instr;
               if (I->op == AGX_OPCODE_SPLIT || I->op == AGX_OPCODE_COLLECT)
                  continue;
               agx_foreach_ssa_src(I, si) {
                  ilp_count_consumed_ssa(I->src[si].value, load_node,
                                         collect_def, drain_load, ssa_consumed,
                                         load_chans_left);
               }
            }
            memset(ssa_consumed, 0, ssa_words * sizeof(BITSET_WORD));
         }
      }
   }

   unsigned ready_count = 0;
   for (unsigned i = 0; i < n; ++i) {
      if (ndeps[i] == 0) {
         BITSET_SET(ready_bits, i);
         ready_count++;
      }
   }

   unsigned first_word = 0;
   unsigned cycle = 0;
   unsigned ic_ready = 0;
   bool changed = false;
   enum ilp_alu_pipe prev_pipe = ILP_PIPE_OTHER;
   for (unsigned step = 0; step < n; ++step) {
      if (ready_count == 0)
         return false; /* cycle in the DAG: leave the block alone */

      int best = -1;
      unsigned best_t = 0;
      signed best_grow = 0;
      signed best_dest_grow = 0;
      bool best_fits = true;
      /* Preserve ascending block order for ties. Skip empty words at
       * either end instead of walking the entire bitset for every issue.
       */
      while (!ready_bits[first_word])
         first_word++;
      const unsigned start = first_word * BITSET_WORDBITS;
      unsigned offset, remaining = ready_count;
      BITSET_FOREACH_SET(offset, ready_bits + first_word, n - start) {
         const unsigned i = start + offset;
         unsigned t = MAX2(ready[i], cycle);
         if (split_int_pipes && ilp_instr_pipe(nodes[i]->instr, true) == ILP_PIPE_IC)
            t = MAX2(t, ic_ready);
         signed dest_grow = 0;
         signed grow = 0;
         if (fwd_cap > 0 && nodes[i]->ilp_dest_plus_one) {
            dest_grow = nodes[i]->ilp_dest_plus_one - 1;
            grow = nodes[i]->ilp_grow;
         } else if (fwd_cap > 0) {
            const agx_instr *I = nodes[i]->instr;
            bool fixed = true;
            agx_foreach_ssa_dest(I, d)
               dest_grow += agx_index_size_16(I->dest[d]);
            grow = dest_grow;
            agx_foreach_ssa_src(I, si) {
               const unsigned v = I->src[si].value;
               if (!dies[v])
                  continue;
               unsigned occ = 0;
               bool seen_before = false;
               agx_foreach_ssa_src(I, sj) {
                  if (I->src[sj].value == v) {
                     if (sj < si) {
                        seen_before = true;
                        break;
                     }
                     occ++;
                  }
               }
               if (seen_before)
                  continue;
               if (uses_left[v] == occ)
                  grow -= agx_index_size_16(I->src[si]);
               else
                  fixed = false;
            }

            /* Once every dying source is used only here, no other issue
             * can change this delta. Still check it against live each time.
             */
            if (fixed) {
               nodes[i]->ilp_grow = grow;
               nodes[i]->ilp_dest_plus_one = dest_grow + 1;
            }
         }
         const bool fits =
            fwd_cap <= 0 || grow <= 0 || live + grow <= eff_fwd_cap;
         const bool tail_i = tile_read_tail && tile_read_tail[i];
         const bool tail_b = best >= 0 && tile_read_tail && tile_read_tail[best];
         bool better;
         if (best < 0)
            better = true;
         else if (tail_i != tail_b)
            better = !tail_i;
         else if (fits != best_fits)
            better = fits;
         else if (!fits && grow != best_grow)
            better = grow < best_grow;
         else if (!fits && drain_over_cap && live > eff_fwd_cap &&
                  height[i] != height[best])
            better = height[i] < height[best];
         else if (width_mode) {
            const unsigned ord_i = first_sample[i];
            const unsigned ord_b = first_sample[best];
            bool hoist_i = false, hoist_b = false;
            if (ord_i < num_samples && sample_has_consumer[ord_i]) {
               const unsigned s = sample_stream[ord_i];
               const unsigned cap_s =
                  sample_is_wide[ord_i] ? AGX_ILP_MAX_SAME_STREAM_WIDE
                                        : AGX_ILP_MAX_SAME_STREAM_NARROW;
               const bool stream_ok = stream_in_flight[s] < cap_s;
               const bool final_vec_ok =
                  !(ord_i == last_vec_ord && prev_vec_node >= 0 &&
                    !consumed[prev_vec_node]);
               signed addr_killed_i = 0;
               if (ilp_is_hoisted(ctx, nodes[i]->instr, hoist_loads)) {
                  const agx_instr *Ii = nodes[i]->instr;
                  agx_foreach_ssa_src(Ii, si) {
                     const unsigned sv = Ii->src[si].value;
                     if (addr_live_halves[sv] == 0)
                        continue;
                     unsigned occ = 0;
                     bool seen = false;
                     agx_foreach_ssa_src(Ii, sj) {
                        if (Ii->src[sj].value == sv) {
                           if (sj < si) {
                              seen = true;
                              break;
                           }
                           occ++;
                        }
                     }
                     if (!seen && addr_uses_left[sv] == occ)
                        addr_killed_i += addr_live_halves[sv];
                  }
               }
               const signed extra_addr =
                  addr_started[ord_i] ? 0 : in_flight_addr_halves;
               const signed projected =
                  outstanding_dest_halves + extra_addr - addr_killed_i +
                  (signed)sample_halves[ord_i];
               const bool width_ok =
                  outstanding_dest_halves == 0 ||
                  projected <= (signed)width_budget_halves;
               hoist_i = stream_ok && final_vec_ok && width_ok;
            }
            if (ord_b < num_samples && sample_has_consumer[ord_b]) {
               const unsigned s = sample_stream[ord_b];
               const unsigned cap_s =
                  sample_is_wide[ord_b] ? AGX_ILP_MAX_SAME_STREAM_WIDE
                                        : AGX_ILP_MAX_SAME_STREAM_NARROW;
               const bool stream_ok = stream_in_flight[s] < cap_s;
               const bool final_vec_ok =
                  !(ord_b == last_vec_ord && prev_vec_node >= 0 &&
                    !consumed[prev_vec_node]);
               signed addr_killed_b = 0;
               if (ilp_is_hoisted(ctx, nodes[best]->instr, hoist_loads)) {
                  const agx_instr *Ib = nodes[best]->instr;
                  agx_foreach_ssa_src(Ib, si) {
                     const unsigned sv = Ib->src[si].value;
                     if (addr_live_halves[sv] == 0)
                        continue;
                     unsigned occ = 0;
                     bool seen = false;
                     agx_foreach_ssa_src(Ib, sj) {
                        if (Ib->src[sj].value == sv) {
                           if (sj < si) {
                              seen = true;
                              break;
                           }
                           occ++;
                        }
                     }
                     if (!seen && addr_uses_left[sv] == occ)
                        addr_killed_b += addr_live_halves[sv];
                  }
               }
               const signed extra_addr =
                  addr_started[ord_b] ? 0 : in_flight_addr_halves;
               const signed projected =
                  outstanding_dest_halves + extra_addr - addr_killed_b +
                  (signed)sample_halves[ord_b];
               const bool width_ok =
                  outstanding_dest_halves == 0 ||
                  projected <= (signed)width_budget_halves;
               hoist_b = stream_ok && final_vec_ok && width_ok;
            }
            if (hoist_i != hoist_b) {
               better = hoist_i;
            } else if (hoist_i) {
               if (ord_i != ord_b)
                  better = ord_i < ord_b;
               else
                  better = false;
            } else {
               const bool blocked_i = ord_i < num_samples;
               const bool blocked_b = ord_b < num_samples;
               if (blocked_i != blocked_b) {
                  better = !blocked_i;
               } else if (!blocked_i) {
                  if (interleave_in_flight && t != best_t) {
                     better = t < best_t;
                  } else {
                     signed drain_i = 0, drain_b = 0;
                     const agx_instr *Ii = nodes[i]->instr;
                     const agx_instr *Ib = nodes[best]->instr;
                     if (Ii->op != AGX_OPCODE_SPLIT &&
                         Ii->op != AGX_OPCODE_COLLECT) {
                        agx_foreach_ssa_src(Ii, si) {
                           const unsigned sv = Ii->src[si].value;
                           if (!dies[sv] || load_live_halves[sv] == 0)
                              continue;
                           unsigned occ = 0;
                           bool seen = false;
                           agx_foreach_ssa_src(Ii, sj) {
                              if (Ii->src[sj].value == sv) {
                                 if (sj < si) {
                                    seen = true;
                                    break;
                                 }
                                 occ++;
                              }
                           }
                           if (!seen && uses_left[sv] == occ)
                              drain_i += load_live_halves[sv];
                        }
                     }
                     if (Ib->op != AGX_OPCODE_SPLIT &&
                         Ib->op != AGX_OPCODE_COLLECT) {
                        agx_foreach_ssa_src(Ib, si) {
                           const unsigned sv = Ib->src[si].value;
                           if (!dies[sv] || load_live_halves[sv] == 0)
                              continue;
                           unsigned occ = 0;
                           bool seen = false;
                           agx_foreach_ssa_src(Ib, sj) {
                              if (Ib->src[sj].value == sv) {
                                 if (sj < si) {
                                    seen = true;
                                    break;
                                 }
                                 occ++;
                              }
                           }
                           if (!seen && uses_left[sv] == occ)
                              drain_b += load_live_halves[sv];
                        }
                     }
                     if (drain_i != drain_b)
                        better = drain_i > drain_b;
                     else
                        better = false;
                  }
               } else if (ord_i != ord_b) {
                  better = ord_i < ord_b;
               } else {
                  better = false;
               }
            }
         } else if (hoist_samples) {
            const unsigned window =
               (hoist_past_writes ? issued_writes
                : in_flight       ? consumed_loads
                                  : issued_samples) +
               hoist_samples;
            const bool hoist_i = first_sample[i] < window;
            const bool hoist_b = first_sample[best] < window;
            const bool alu_i = first_sample[i] == ~0u;
            const bool alu_b = first_sample[best] == ~0u;
            if (chained_depth_order && interleave_in_flight && in_flight &&
                chained_loads) {
               if (hoist_i && hoist_b) {
                  /* Within the hoist window of a chained load schedule, launch
                   * ready outer loads ahead of DRAM-stalled dependent loads
                   * (difference > alu_latency), while preserving depth/chain
                   * ordinal order across short ALU-latency address steps so a
                   * short outer load issues immediately without waiting for a
                   * long parallel address chain. */
                  if (t + alu_latency < best_t)
                     better = true;
                  else if (best_t + alu_latency < t)
                     better = false;
                  else if (first_sample[i] != first_sample[best])
                     better = first_sample[i] < first_sample[best];
                  else if (t != best_t)
                     better = t < best_t;
                  else
                     better = false;
               } else if (hoist_i != hoist_b) {
                  const bool other_alu = hoist_i ? alu_b : alu_i;
                  if (!other_alu) {
                     /* Keep deferred out-of-window loads behind in-window
                      * loads. */
                     better = hoist_i;
                  } else {
                     /* Fill stall cycles before a stalled in-window load with
                      * ready independent ALU (ready now, waiting only on short
                      * ALU/SFU latency, or ready from an earlier memory round),
                      * without letting load-stalled ALU from the same round
                      * preempt an in-window load or texture batch. */
                     const unsigned h_t = hoist_i ? t : best_t;
                     const unsigned a_t = hoist_i ? best_t : t;
                     const bool alu_fills_stall =
                        h_t > cycle &&
                        (a_t <= cycle ||
                         ((a_t <= cycle + 3 * alu_latency ||
                           a_t + load_latency / 2 <= h_t) &&
                          a_t + alu_latency <= h_t));
                     better = alu_fills_stall ? !hoist_i : hoist_i;
                  }
               } else if (!alu_i && !alu_b) {
                  /* Among deferred out-of-window loads, prefer ready outer
                   * loads ahead of stalled dependent loads and then depth/chain
                   * ordinal order. */
                  if (t != best_t)
                     better = t < best_t;
                  else if (first_sample[i] != first_sample[best])
                     better = first_sample[i] < first_sample[best];
                  else
                     better = false;
               } else if (alu_i && alu_b) {
                  better = t != best_t ? t < best_t : false;
               } else {
                  /* One out-of-window load vs one ALU node: if the ALU is
                   * stalled on an in-flight load while the out-of-window load
                   * is ready sooner (e.g. sibling vertex-attribute loads
                   * sharing an already-returned page pointer), issue the ready
                   * load ahead of the stalled ALU rather than serializing it
                   * behind a full DRAM stall; conversely, ready ALU can still
                   * run ahead of a stalled out-of-window load. */
                  const bool i_is_load = !alu_i;
                  const unsigned l_t = i_is_load ? t : best_t;
                  const unsigned a_t = i_is_load ? best_t : t;
                  if (a_t > cycle + alu_latency && l_t + alu_latency < a_t)
                     better = i_is_load;
                  else if (l_t > cycle && a_t <= cycle)
                     better = !i_is_load;
                  else
                     better = false;
               }
            } else if (hoist_i != hoist_b) {
               /* In flat in-flight sample windows, once a tap's sample results
                * are consumed, finish its ready post-sample reduction ALU
                * before allocating registers for the next hoisted wave.
                * Otherwise a newly unlocked wave preempts the completed tap's
                * reduction (including helper threshold/weight math feeding
                * the reduction) and stacks dead tap state across the block. */
               bool drain_wins = false;
               if (in_flight && !chained_loads && fwd_cap > 0 && from_load) {
                  const bool other_alu = hoist_i ? alu_b : alu_i;
                  const signed h_grow = hoist_i ? grow : best_grow;
                  const signed a_grow = hoist_i ? best_grow : grow;
                  const unsigned a_t = hoist_i ? best_t : t;
                  const unsigned a_idx = hoist_i ? best : i;
                  const unsigned h_idx = hoist_i ? i : best;
                  const agx_instr *A = nodes[a_idx]->instr;
                  const enum agx_schedule_class a_cls =
                     agx_opcodes_info[A->op].schedule_class;
                  const bool a_nonmem_alu =
                     other_alu && a_cls == AGX_SCHEDULE_CLASS_NONE;
                  const bool a_pure_alu =
                     a_nonmem_alu && A->op != AGX_OPCODE_SPLIT &&
                     A->op != AGX_OPCODE_COLLECT;
                  if (a_nonmem_alu && a_t <= cycle + alu_latency &&
                      !ilp_reads_unconsumed_load(A, load_node, collect_def,
                                                 consumed)) {
                     if (drain_until_idx > 0 && a_idx < drain_until_idx &&
                         h_idx >= drain_until_idx) {
                        drain_wins = true;
                     } else if (a_pure_alu && h_grow > 0 && a_grow <= 0 &&
                                ilp_reads_from_load(A, load_node, collect_def,
                                                    drain_load, from_load)) {
                        drain_wins = true;
                     }
                  }
               }
               better = drain_wins ? !hoist_i : hoist_i;
            } else if (hoist_i && in_flight && !chained_loads &&
                     first_sample[i] != first_sample[best])
               /* Within a flat in-flight load window, prefer issuing the
                * earlier load ordinal ahead of downstream consumers whose
                * memory-ordering edges also place them inside the window. */
               better = first_sample[i] < first_sample[best];
            else if (interleave_in_flight && t != best_t &&
                     ((in_flight && chained_loads && hoist_i) ||
                      (!hoist_i && alu_i && alu_b)))
               /* Among ready work inside the hoist window of a two-level
                * indirect load chain (such as an independent outer load vs an
                * ALU consumer stalled on an earlier load) or ready work that
                * consumes no load, prefer what is ready earlier. */
               better = t < best_t;
            else
               better = false;
         } else if (pin_tile_loads) {
            /* Latency-driven interleaving with pressure-order tie-breaking:
             * fill SFU stall cycles with the earliest ready independent work
             * without hoisting unrelated consumers across the block. When
             * generous headroom remains below the forward cap, break
             * equal-ready ties by critical-path height so symmetric multi-
             * channel SFU chains launch together. */
            if (t != best_t)
               better = t < best_t;
            else if (fwd_cap > 0 && live + 12 <= eff_fwd_cap)
               better = height[i] > height[best];
            else
               better = false;
         } else if (!interleave_alu) {
            better = t < best_t || (t == best_t && height[i] > height[best]);
         } else if (t != best_t) {
            better = t < best_t;
         } else if (height[i] > height[best] + alu_latency ||
                    height[best] > height[i] + alu_latency) {
            /* Keep strictly longer dependency chains ahead of shorter work so
             * the critical path never stalls behind unrelated leaves. */
            better = height[i] > height[best];
         } else {
            /* Among ready instructions within one ALU latency of each other:
             * 1. Alternate ALU execution pipes (F16 / F32 / integer) so
             *    mixed-precision loops interleave functional units and avoid
             *    long homogeneous bursts that evict shared cached operands.
             * 2. Prefer consuming a ready in-block result over launching an
             *    unbounded wave of independent producers, keeping producer-to-
             *    consumer distance within the hardware register cache. */
            const enum ilp_alu_pipe pi = ilp_instr_pipe(nodes[i]->instr, split_int_pipes);
            const enum ilp_alu_pipe pb = ilp_instr_pipe(nodes[best]->instr, split_int_pipes);
            const bool alt_i =
               prev_pipe != ILP_PIPE_OTHER && pi != ILP_PIPE_OTHER &&
               pi != prev_pipe;
            const bool alt_b =
               prev_pipe != ILP_PIPE_OTHER && pb != ILP_PIPE_OTHER &&
               pb != prev_pipe;
            const bool dep_i = has_alu_dep[i];
            const bool dep_b = has_alu_dep[best];
            if (alt_i != alt_b)
               better = alt_i;
            else if (dep_i != dep_b)
               better = dep_i;
            else if (dep_i && ready[i] != ready[best])
               better = ready[i] < ready[best];
            else
               better = height[i] > height[best];
         }
         if (better) {
            best = i;
            best_t = t;
            best_grow = grow;
            best_dest_grow = dest_grow;
            best_fits = fits;
         }
         if (--remaining == 0)
            break;
      }

      BITSET_CLEAR(ready_bits, best);
      ready_count--;
      prev_pipe = ilp_instr_pipe(nodes[best]->instr, split_int_pipes);
      if (split_int_pipes && prev_pipe == ILP_PIPE_IC)
         ic_ready = best_t + 2;

      if (fwd_cap > 0 || width_mode) {
         const agx_instr *B = nodes[best]->instr;
         if (fwd_cap > 0)
            live += best_dest_grow;
         if (width_mode) {
            agx_foreach_ssa_dest(B, d) {
               const unsigned v = B->dest[d].value;
               if (load_live_halves[v] > 0 && (uses_left[v] > 0 || !dies[v]))
                  outstanding_dest_halves += load_live_halves[v];
               if (addr_live_halves[v] > 0 && addr_uses_left[v] > 0)
                  in_flight_addr_halves += addr_live_halves[v];
            }
            if (first_sample[best] < num_samples) {
               agx_foreach_ssa_src(B, si) {
                  const unsigned v = B->src[si].value;
                  if (addr_live_halves[v] > 0 && addr_uses_left[v] > 0 &&
                      --addr_uses_left[v] == 0)
                     in_flight_addr_halves -= addr_live_halves[v];
               }
            }
         }
         agx_foreach_ssa_src(B, si) {
            const unsigned v = B->src[si].value;
            if (--uses_left[v] == 0 && dies[v]) {
               if (fwd_cap > 0)
                  live -= agx_index_size_16(B->src[si]);
               if (width_mode && load_live_halves[v] > 0)
                  outstanding_dest_halves -= load_live_halves[v];
            }
         }
         if (fwd_cap > 0) {
            agx_foreach_ssa_dest(B, d) {
               const unsigned v = B->dest[d].value;
               if (uses_left[v] == 0 && dies[v])
                  live -= agx_index_size_16(B->dest[d]);
            }
         }
      }

      order[step] = nodes[best];
      const bool best_is_hoisted =
         ilp_is_hoisted(ctx, nodes[best]->instr, hoist_loads);
      issued_samples += best_is_hoisted;
      if (width_mode) {
         const unsigned ord = first_sample[best];
         if (ord < num_samples) {
            if (!best_is_hoisted)
               addr_started[ord] = true;
            else
               stream_in_flight[sample_stream[ord]]++;
         }
      }
      if (in_flight && nodes[best]->instr->op != AGX_OPCODE_SPLIT &&
          nodes[best]->instr->op != AGX_OPCODE_COLLECT) {
         agx_foreach_ssa_src(nodes[best]->instr, si) {
            ilp_mark_consumed_ssa(nodes[best]->instr->src[si].value, load_node,
                                  collect_def, consumed, &consumed_loads,
                                  load_chans_left, ssa_consumed,
                                  next_drain_idx, &drain_until_idx,
                                  width_mode ? first_sample : NULL,
                                  width_mode ? sample_stream : NULL,
                                  width_mode ? stream_in_flight : NULL, NULL);
         }
         if (from_load &&
             ilp_reads_from_load(nodes[best]->instr, load_node, collect_def,
                                 drain_load, from_load)) {
            agx_foreach_ssa_dest(nodes[best]->instr, d)
               BITSET_SET(from_load, nodes[best]->instr->dest[d].value);
         }
      } else if (from_load &&
                 (nodes[best]->instr->op == AGX_OPCODE_SPLIT ||
                  nodes[best]->instr->op == AGX_OPCODE_COLLECT)) {
         bool any_from = false;
         agx_foreach_ssa_src(nodes[best]->instr, si) {
            if (BITSET_TEST(from_load, nodes[best]->instr->src[si].value)) {
               any_from = true;
               break;
            }
         }
         if (any_from) {
            agx_foreach_ssa_dest(nodes[best]->instr, d)
               BITSET_SET(from_load, nodes[best]->instr->dest[d].value);
         }
      }
      issued_writes += nodes[best]->instr->op == AGX_OPCODE_IMAGE_WRITE ||
                       nodes[best]->instr->op == AGX_OPCODE_DEVICE_STORE;
      changed |= (unsigned)best != step;
      /* A split only renames the vector it reads; it issues no instruction. */
      cycle = best_t + (nodes[best]->instr->op != AGX_OPCODE_SPLIT);
      const bool best_is_phi =
         interleave_alu && nodes[best]->instr->op == AGX_OPCODE_PHI;
      const unsigned lat =
         best_is_phi ? 0 : ilp_latency(ctx, nodes[best]->instr, alu_latency,
                                       load_latency, sfu_ilp, vertex_sfu_ilp);
      util_dynarray_foreach(&dependents[best], unsigned, d) {
         const bool data = !order_edges_free ||
            ilp_reads_result(nodes[*d]->instr, nodes[best]->instr);
         if (--ndeps[*d] == 0) {
            BITSET_SET(ready_bits, *d);
            first_word = MIN2(first_word, BITSET_BITWORD(*d));
            ready_count++;
         }
         ready[*d] = MAX2(ready[*d], best_t + (data ? lat : 1));
         if (interleave_alu && !best_is_phi &&
             ilp_reads_result(nodes[*d]->instr, nodes[best]->instr))
            has_alu_dep[*d] = true;
      }
   }
   /* The ILP order itself counts as a change from the source order. */
   for (unsigned i = 0; i < n; ++i)
      changed |= order[i]->index != i;
   if (place_exit_compare &&
       ilp_place_exit_compare(block, nodes, order, n, dependents, memctx)) {
      changed = false;
      for (unsigned i = 0; i < n; ++i)
         changed |= order[i]->index != i;
   }
   if (agx_isa_is_agx3(ctx->key->dev.encoding)) {
      if (!ctx->any_interlock)
         ilp_hoist_pixel_releases(order, n, dependents);
      ilp_sink_pixel_waits(order, n, dependents);
      changed = false;
      for (unsigned i = 0; i < n; ++i)
         changed |= order[i]->index != i;
   }
   if (!changed)
      return false;

   /* Live set at the logical end: walk back over the trailing control-flow
    * and export instructions, which stay where they are. */
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   const size_t live_bytes = live_words * sizeof(BITSET_WORD);
   BITSET_WORD live_end_stack[BITSET_WORDS(2048)];
   BITSET_WORD scratch_stack[BITSET_WORDS(2048)];
   BITSET_WORD *live_end = live_words <= ARRAY_SIZE(live_end_stack)
                              ? live_end_stack
                              : ralloc_array(memctx, BITSET_WORD, live_words);
   BITSET_WORD *scratch = live_words <= ARRAY_SIZE(scratch_stack)
                             ? scratch_stack
                             : ralloc_array(memctx, BITSET_WORD, live_words);
   if (!live_end || !scratch)
      return false;
   memset(live_end, 0, live_bytes);
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v)
      BITSET_SET(live_end, v);
   agx_instr *first_after = NULL;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I)) {
         first_after = I;
         break;
      }
   }
   if (first_after) {
      agx_foreach_instr_in_block_rev(block, I) {
         sched_liveness_update_dense(live_end, I);
         if (I == first_after)
            break;
      }
   }

   /* Both peaks are relative to the values live at the logical end. The cap
    * bounds the registers the block needs, which includes those values: they
    * hold their registers through the whole block. */
   const signed before =
      ilp_max_pressure(nodes, n, live_end, scratch, live_bytes);
   const signed after =
      ilp_max_pressure(order, n, live_end, scratch, live_bytes);
   signed live_past_end = 0;
   if (cap > 0) {
      unsigned v;
      BITSET_FOREACH_SET(v, live_end, ctx->alloc)
         live_past_end += size16[v];
   }
   if (strict_ra_cap) {
      const bool allow_aligned_zero_slack =
         size16 && slack == 0 &&
         ctx->stage == MESA_SHADER_COMPUTE &&
         (ctx->m5_dense_sample_cap & AGX_DENSE_CAP_DRAIN) != 0;
      if (!allow_aligned_zero_slack && after > before + slack)
         return false;
      if (size16) {
         const signed ra_before = ilp_order_ra_demand(
            ctx, nodes, n, live_end, size16, scratch, live_bytes);
         const signed ra_after = ilp_order_ra_demand(
            ctx, order, n, live_end, size16, scratch, live_bytes);
         if (ra_after > ra_before + slack || (cap > 0 && ra_after > cap))
            return false;
      } else if (cap > 0 && live_past_end + after > cap) {
         return false;
      }
   } else if (sfu_ilp
                 ? (after > before + slack || (cap > 0 && live_past_end + after > cap))
                 : (after > before + slack && (cap <= 0 || live_past_end + after > cap))) {
      return false;
   }

   if (ilp_tile_store_bank_overflows(ctx, nodes, order, n, live_end, scratch,
                                     memctx, dag_state))
      return false;

   if (block->dev_load_sliced &&
       ilp_order_dev_load_overlaps(ctx, order, n) <
          ilp_order_dev_load_overlaps(ctx, nodes, n))
      return false;

   for (unsigned i = 0; i < n; ++i)
      agx_remove_instruction(order[i]->instr);
   for (unsigned i = 0; i < n; ++i) {
      if (first_after)
         list_addtail(&order[i]->instr->link, &first_after->link);
      else
         list_addtail(&order[i]->instr->link, &block->instructions);
   }
   return true;
}

static bool
ilp_schedule_block(agx_context *ctx, agx_block *block, void *memctx,
                   bool native_uniforms, unsigned alu_latency,
                   unsigned load_latency, signed slack, signed cap,
                   const uint8_t *size16, bool place_exit_compare,
                   bool order_edges_free, signed fwd_cap,
                   unsigned hoist_samples, bool hoist_past_writes,
                   bool hoist_loads, bool loads_in_flight, bool interleave_alu,
                   bool split_int_pipes, bool interleave_in_flight,
                   bool chained_loads, bool sfu_ilp, bool pin_tile_loads,
                   bool strict_ra_cap, bool vertex_sfu_ilp,
                   struct sched_dag_state *dag_state)
{
   return ilp_schedule_block_with_width(
      ctx, block, memctx, native_uniforms, alu_latency, load_latency, slack,
      cap, size16, place_exit_compare, order_edges_free, fwd_cap,
      hoist_samples, hoist_past_writes, hoist_loads, loads_in_flight,
      interleave_alu, split_int_pipes, interleave_in_flight, chained_loads,
      sfu_ilp, pin_tile_loads, strict_ra_cap, vertex_sfu_ilp, 0, false, false,
      dag_state);
}

static bool
ilp_schedule_block_drain(agx_context *ctx, agx_block *block, void *memctx,
                         bool native_uniforms, unsigned alu_latency,
                         unsigned load_latency, signed slack, signed cap,
                         const uint8_t *size16, bool place_exit_compare,
                         bool order_edges_free, signed fwd_cap,
                         unsigned hoist_samples, bool hoist_past_writes,
                         bool hoist_loads, bool loads_in_flight,
                         bool interleave_alu, bool split_int_pipes,
                         bool interleave_in_flight, bool chained_loads,
                         bool sfu_ilp, bool pin_tile_loads,
                         bool strict_ra_cap, bool vertex_sfu_ilp,
                         struct sched_dag_state *dag_state)
{
   return ilp_schedule_block_with_width(
      ctx, block, memctx, native_uniforms, alu_latency, load_latency, slack,
      cap, size16, place_exit_compare, order_edges_free, fwd_cap,
      hoist_samples, hoist_past_writes, hoist_loads, loads_in_flight,
      interleave_alu, split_int_pipes, interleave_in_flight, chained_loads,
      sfu_ilp, pin_tile_loads, strict_ra_cap, vertex_sfu_ilp, 0, true, false,
      dag_state);
}

/* Only pure-ALU loop bodies are interleaved. Offline, scheduling the
 * crossos bw_copy grid-stride loops (vector device loads and stores) grew
 * that kernel from 23 to 39 GPR halves; the xorshift loops the issue-rate gap
 * was measured on contain no memory access. */
static bool
ilp_block_has_memory(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      switch (I->op) {
      case AGX_OPCODE_DEVICE_LOAD:
      case AGX_OPCODE_DEVICE_STORE:
      case AGX_OPCODE_ATOMIC:
      case AGX_OPCODE_LOCAL_LOAD:
      case AGX_OPCODE_LOCAL_STORE:
      case AGX_OPCODE_LOCAL_ATOMIC:
      case AGX_OPCODE_TEXTURE_LOAD:
      case AGX_OPCODE_TEXTURE_SAMPLE:
      case AGX_OPCODE_IMAGE_LOAD:
      case AGX_OPCODE_IMAGE_WRITE:
      case AGX_OPCODE_STACK_LOAD:
      case AGX_OPCODE_STACK_STORE:
      case AGX_OPCODE_LD_TILE:
      case AGX_OPCODE_ST_TILE:
      case AGX_OPCODE_BLOCK_IMAGE_STORE:
         return true;
      default:
         break;
      }
   }
   return false;
}

/* A block that writes images or device memory. On M5 such a block whose
 * reads are reorderable samples is a copy loop: Mesa's pressure order puts
 * each write right after its read, so the program waits on one read at a
 * time, while Apple's compiler issues several reads ahead of their writes
 * (native725 vs_copy: four SMP, then four IMGWCI per iteration). */
static bool
ilp_block_writes_memory(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IMAGE_WRITE || I->op == AGX_OPCODE_DEVICE_STORE)
         return true;
   }
   return false;
}

static unsigned
ilp_block_samples(const agx_context *ctx, const agx_block *block)
{
   unsigned samples = 0;
   agx_foreach_instr_in_block(block, I)
      samples += ilp_is_sample(ctx, I);
   return samples;
}

static unsigned
ilp_block_sfu_ops(const agx_block *block, bool include_agx3_sfu)
{
   unsigned n = 0;
   agx_foreach_instr_in_block(block, I) {
      switch (I->op) {
      case AGX_OPCODE_RSQRT:
      case AGX_OPCODE_RCP:
      case AGX_OPCODE_LOG2:
      case AGX_OPCODE_EXP2:
      case AGX_OPCODE_SIN_PT_2:
         n++;
         break;
      case AGX_OPCODE_SINC_AGX3:
      case AGX_OPCODE_SRSQRT:
         if (include_agx3_sfu)
            n++;
         break;
      default:
         break;
      }
   }
   return n;
}

static bool
ilp_block_has_wait_pix_or_zs(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_WAIT_PIX ||
          I->op == AGX_OPCODE_ZS_EMIT ||
          I->op == AGX_OPCODE_ZS_EMIT_AGX3)
         return true;
   }
   return false;
}

static unsigned
ilp_block_compute_loads(const agx_block *block, unsigned *device_loads)
{
   unsigned local_loads = 0;
   *device_loads = 0;
   agx_foreach_instr_in_block(block, I) {
      *device_loads += I->op == AGX_OPCODE_DEVICE_LOAD;
      local_loads += I->op == AGX_OPCODE_LOCAL_LOAD;
   }
   return *device_loads + local_loads;
}

/* True when a block contains a two-level indirect load chain where a
 * device/local load (or, when include_samples is true, a texture/image sample
 * such as a bindless descriptor fetch feeding a texture sample) consumes an
 * SSA value derived from an earlier device/local load in the same block. */
static bool
ilp_block_has_chained_loads(const agx_context *ctx, const agx_block *block,
                            void *memctx, bool include_samples)
{
   bool *from_load = rzalloc_array(memctx, bool, MAX2(ctx->alloc, 1));
   if (!from_load)
      return false;

   bool chained = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;

      bool reads_load = false;
      agx_foreach_ssa_src(I, s) {
         if (I->src[s].value < ctx->alloc && from_load[I->src[s].value]) {
            reads_load = true;
            break;
         }
      }

      const bool is_load = I->op == AGX_OPCODE_DEVICE_LOAD ||
                           I->op == AGX_OPCODE_LOCAL_LOAD;
      if ((is_load || (include_samples && ilp_is_sample(ctx, I))) &&
          reads_load) {
         chained = true;
         break;
      }

      if (is_load || reads_load) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               from_load[I->dest[d].value] = true;
         }
      }
   }

   ralloc_free(from_load);
   return chained;
}

/* Register halves the block's sample results occupy together. */
static unsigned
ilp_block_sample_halves(const agx_context *ctx, const agx_block *block)
{
   unsigned halves = 0;
   agx_foreach_instr_in_block(block, I) {
      if (!ilp_is_sample(ctx, I))
         continue;
      agx_foreach_ssa_dest(I, d)
         halves += agx_index_size_16(I->dest[d]);
   }
   return halves;
}

/* Reads a copy block keeps in flight ahead of the write consuming the oldest
 * one: Apple's vs_copy issues four SMP before its four IMGWCI. */
#define AGX_ILP_M5_COPY_SAMPLES 4

/* Samples a geometry-side M5 loop block needs for the sample-issue schedule.
 * Its pressure order otherwise places each sample right before its first use,
 * so the block waits for them one at a time; Apple issues a loop body's
 * samples ahead of the consumers (native robust_loop witness). */
#define AGX_ILP_M5_LOOP_MIN_SAMPLES 2

static bool
ilp_copy_block(const agx_context *ctx, const agx_block *block)
{
   unsigned samples = 0;
   bool seen_write = false;
   bool sample_after_write = false;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_IMAGE_WRITE || I->op == AGX_OPCODE_DEVICE_STORE) {
         seen_write = true;
      } else if (ilp_is_sample(ctx, I)) {
         samples++;
         if (seen_write)
            sample_after_write = true;
      }
   }
   return samples >= AGX_ILP_FS_MIN_SAMPLES &&
          (ctx->stage == MESA_SHADER_COMPUTE ? sample_after_write : seen_write);
}

/* A fully unrolled copy loop addresses each texel with its own constant
 * coordinate, defined once ahead of the loop and so live across the whole
 * body: 64 constants held 128 of the 150 halves of the 64x64 vs_copy loop,
 * leaving no registers within its occupancy bucket for reads in flight.
 * Rematerialize such constants in the copy block, ahead of their first use
 * there (Apple computes these coordinates in the loop, with IADD). */
static bool
ilp_sink_copy_constants(agx_context *ctx, agx_block *block,
                      agx_instr **defs, agx_block **def_blocks, void *memctx)
{
   unsigned *remap = rzalloc_array(memctx, unsigned, MAX2(ctx->alloc, 1));
   if (!remap)
      return false;

   const unsigned old_alloc = ctx->alloc;
   bool progress = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      if (I->op == AGX_OPCODE_PHI)
         continue;
      agx_foreach_ssa_src(I, s) {
         const unsigned v = I->src[s].value;
         if (v >= old_alloc || !defs[v] || def_blocks[v] == block ||
             defs[v]->op != AGX_OPCODE_MOV_IMM ||
             (defs[v]->dest[0].size != AGX_SIZE_16 &&
              defs[v]->dest[0].size != AGX_SIZE_32))
            continue;
         if (!remap[v]) {
            agx_builder b = agx_init_builder(ctx, agx_before_instr(I));
            agx_index t = agx_temp_like(ctx, defs[v]->dest[0]);
            agx_mov_imm_to(&b, t, defs[v]->imm);
            remap[v] = t.value;
         }
         agx_index replacement = I->src[s];
         replacement.value = remap[v];
         I->src[s] = replacement;
         progress = true;
      }
   }
   return progress;
}

/* Schedule only a small, explicit arithmetic/tile domain. Schedule-class
 * NONE alone is not a purity guarantee (e.g. DOORBELL and texture ops).
 * SSA operands expose all data dependencies; physical register accesses and
 * uniform writes stay on the original schedule. */
static bool
ilp_single_tile_blend(const agx_context *ctx, const agx_block *block)
{
   if (ctx->stage != MESA_SHADER_FRAGMENT)
      return false;

   unsigned loads = 0, stores = 0, load_target = 0, store_target = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      switch (I->op) {
      case AGX_OPCODE_LD_TILE:
         if (I->sample_groups)
            return false;
         ++loads;
         load_target = I->colour_target;
         break;
      case AGX_OPCODE_ST_TILE:
         ++stores;
         store_target = I->colour_target;
         break;
      case AGX_OPCODE_PHI:
      case AGX_OPCODE_WAIT_PIX:
      case AGX_OPCODE_MOV:
      case AGX_OPCODE_MOV_IMM:
      case AGX_OPCODE_SPLIT:
      case AGX_OPCODE_COLLECT:
      case AGX_OPCODE_BITOP:
      case AGX_OPCODE_BFI:
      case AGX_OPCODE_BFEIL:
      case AGX_OPCODE_IADD:
      case AGX_OPCODE_CONVERT:
      case AGX_OPCODE_FADD:
      case AGX_OPCODE_FMUL:
      case AGX_OPCODE_FFMA:
      case AGX_OPCODE_FLTNORM_AGX3:
      case AGX_OPCODE_NORMFLT_AGX3:
         break;
      default:
         return false;
      }
      agx_foreach_dest(I, d) {
         if (I->dest[d].type != AGX_INDEX_NORMAL &&
             I->dest[d].type != AGX_INDEX_NULL)
            return false;
      }
      agx_foreach_src(I, src) {
         if (I->src[src].type == AGX_INDEX_REGISTER)
            return false;
      }
   }
   return loads == 1 && stores == 1 && load_target == store_target;
}

static bool
ilp_block_has_discard_or_zs(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_SAMPLE_MASK ||
          I->op == AGX_OPCODE_SAMPLE_MASK_AGX3 ||
          I->op == AGX_OPCODE_ZS_EMIT ||
          I->op == AGX_OPCODE_ZS_EMIT_AGX3)
         return true;
   }
   return false;
}

/* True when WAIT_PIX precedes any texture sample/load or image load in the
 * block (e.g. a fragment shader interlock critical section), including
 * non-relocatable forms such as 3D samples, where hoisting could move a sample
 * ahead of WAIT_PIX. Trailing epilog WAIT_PIX emitted before st_tile after all
 * samples is unaffected. */
static bool
ilp_block_has_wait_pix_before_sample(const agx_block *block)
{
   bool saw_wait_pix = false;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_WAIT_PIX)
         saw_wait_pix = true;
      else if (saw_wait_pix && (I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                                I->op == AGX_OPCODE_TEXTURE_LOAD ||
                                I->op == AGX_OPCODE_IMAGE_LOAD))
         return true;
   }
   return false;
}

/* True for AGX3B fragment blocks with multiple SFU operations paired with
 * either multi-RT on-chip tile reads (deferred tile 1x and MSAA PIXINFO loops)
 * or a single texture read (such as single-source tonemapping), and no other
 * memory traffic, interlocks, or barriers. Blocks with >= 2 texture samples
 * stay on the multi-sample hoist path below. Pinning the load/sample prefix
 * and scheduling the post-load body strictly inside the block's register
 * granule hides SFU latency without hoisting loads, crossing a preceding
 * WAIT_PIX, or crossing a register allocation boundary. */
static bool
ilp_agx3b_tile_read_sfu_block(const agx_context *ctx, const agx_block *block)
{
   if (ctx->key->dev.encoding != AGX_ISA_ENCODING_AGX3B ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       ctx->any_interlock || ilp_block_has_discard_or_zs(block))
      return false;

   unsigned tile_loads = 0;
   unsigned samples = 0;
   unsigned sfu_ops = 0;
   bool saw_wait_pix = false;
   bool saw_non_read_wait_pix = false;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      switch (I->op) {
      case AGX_OPCODE_LD_TILE:
         /* Allow the standard tile-read wait (writeout == 0x8) ahead of
          * LD_TILE since pin_tile_loads pins 0..last_load in exact order;
          * bail on any other WAIT_PIX (such as a 0xC interlock) before
          * LD_TILE. */
         if (I->sample_groups || saw_non_read_wait_pix)
            return false;
         tile_loads++;
         break;
      case AGX_OPCODE_TEXTURE_SAMPLE:
      case AGX_OPCODE_TEXTURE_LOAD:
         if (saw_wait_pix)
            return false;
         samples++;
         break;
      case AGX_OPCODE_ST_TILE:
         break;
      case AGX_OPCODE_WAIT_PIX:
         saw_wait_pix = true;
         if (I->writeout != 0x8)
            saw_non_read_wait_pix = true;
         break;
      case AGX_OPCODE_RSQRT:
      case AGX_OPCODE_RCP:
      case AGX_OPCODE_LOG2:
      case AGX_OPCODE_EXP2:
      case AGX_OPCODE_SIN_PT_2:
         sfu_ops++;
         break;
      case AGX_OPCODE_DEVICE_LOAD:
      case AGX_OPCODE_DEVICE_STORE:
      case AGX_OPCODE_ATOMIC:
      case AGX_OPCODE_LOCAL_LOAD:
      case AGX_OPCODE_LOCAL_STORE:
      case AGX_OPCODE_LOCAL_ATOMIC:
      case AGX_OPCODE_IMAGE_LOAD:
      case AGX_OPCODE_IMAGE_WRITE:
      case AGX_OPCODE_STACK_LOAD:
      case AGX_OPCODE_STACK_STORE:
      case AGX_OPCODE_BLOCK_IMAGE_STORE:
         return false;
      default: {
         const enum agx_schedule_class cls =
            agx_opcodes_info[I->op].schedule_class;
         if (cls == AGX_SCHEDULE_CLASS_LOAD ||
             cls == AGX_SCHEDULE_CLASS_STORE ||
             cls == AGX_SCHEDULE_CLASS_ATOMIC ||
             cls == AGX_SCHEDULE_CLASS_BARRIER)
            return false;
         break;
      }
      }
   }
   if (tile_loads >= 2 && samples == 0 && sfu_ops >= 3)
      return true;
   return tile_loads == 0 && samples == 1 && sfu_ops >= 3;
}

/* M5 compute sample-issue budget: register halves kept free below an
 * occupancy bucket for allocation alignment, and the register file size. */
#define AGX_ILP_M5_OCCUPANCY_MARGIN 8
/* Minimum register headroom (one vec4 texture return) required inside the
 * current occupancy tier before hoisting M5 fragment samples. */
#define AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM 8
#define AGX_ILP_M5_MAX_HALVES 256
/* Halves a program needs free below the top of its occupancy step for the
 * in-flight device-load windows (at least this many). */
#define AGX_ILP_M5_LOAD_HEADROOM 16

/* Register count up to which a pre-RA pass may raise the estimated pressure
 * of a program whose estimated peak is program_peak halves, or 0 when it must
 * not raise it. Growth stays inside the occupancy step the program is in,
 * AGX_ILP_M5_OCCUPANCY_MARGIN below its top, as register allocation lands a
 * few halves above the estimate. A program with fewer than
 * AGX_ILP_M5_LOAD_HEADROOM halves free below the top of its step gets 0,
 * since allocation can then cross into the next step even when the estimate
 * does not grow; so does a program in the last step, where crossing the top
 * spills.
 */
/* Shared device-load occupancy cap for AGX3B (192-half general file,
 * AGX3B_NUM_REGS) and AGX3C/M5 (256-half file, AGX_ILP_M5_MAX_HALVES).
 * Both architectures use agx_occupancy_for_register_count() in register
 * allocation (agx_register_allocate.c) to choose register-file occupancy
 * tiers, so keeping growth within step_top - AGX_ILP_M5_OCCUPANCY_MARGIN
 * below max_halves preserves resident thread count without pushing either
 * file into spilling. */
static int
agx_ilp_device_load_cap(int program_peak, int max_halves)
{
   if (program_peak < 0 ||
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > max_halves)
      return 0;

   const int step_top =
      agx_occupancy_for_register_count(program_peak).max_registers;
   if (program_peak + AGX_ILP_M5_LOAD_HEADROOM > step_top ||
       step_top >= max_halves)
      return 0;

   return step_top - AGX_ILP_M5_OCCUPANCY_MARGIN;
}

int
agx_occupancy_growth_cap(int program_peak)
{
   return agx_ilp_device_load_cap(program_peak, AGX_ILP_M5_MAX_HALVES);
}

/* Register count up to which an M5 compute block may grow to keep device
 * loads in flight, or 0 when such blocks keep the issue-order schedule. */
int
agx_ilp_m5_device_load_cap(int program_peak)
{
   return agx_occupancy_growth_cap(program_peak);
}

/* Absolute peak register pressure of a block in source order, in halves:
 * its live-out values plus the relative peak walking back from them. */
static signed
ilp_block_peak(agx_context *ctx, agx_block *block, const uint8_t *size16,
               void *memctx)
{
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   BITSET_WORD live_stack[BITSET_WORDS(2048)];
   BITSET_WORD *live = live_words <= ARRAY_SIZE(live_stack)
                          ? live_stack
                          : ralloc_array(memctx, BITSET_WORD, live_words);
   if (!live)
      return 0;
   memset(live, 0, live_words * sizeof(BITSET_WORD));
   signed out = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
      BITSET_SET(live, v);
      out += size16[v];
   }
   signed pressure = 0, peak = 0;
   agx_foreach_instr_in_block_rev(block, I) {
      pressure += calculate_pressure_delta_dense(I, live);
      peak = MAX2(peak, pressure);
      sched_liveness_update_dense(live, I);
   }
   if (live != live_stack)
      ralloc_free(live);
   return out + peak;
}

/* ilp_block_peak() for passes that reorder inside a block after scheduling.
 * The block's live-out set must be current (agx_compute_liveness()); moving
 * instructions inside one block does not change it. size16 holds every SSA
 * destination's agx_index_size_16(). */
signed
agx_block_peak_pressure(agx_context *ctx, agx_block *block,
                        const uint8_t *size16)
{
   void *memctx = ralloc_context(NULL);
   const signed peak = ilp_block_peak(ctx, block, size16, memctx);
   ralloc_free(memctx);
   return peak;
}

static signed
ilp_static_compute_cap(const agx_context *ctx)
{
   unsigned tpw = (!ctx->nir || ctx->nir->info.workgroup_size_variable)
                     ? 1024
                     : ctx->nir->info.workgroup_size[0] *
                          ctx->nir->info.workgroup_size[1] *
                          ctx->nir->info.workgroup_size[2];
   if (!tpw)
      tpw = 1024;
   unsigned static_max = agx_max_registers_for_occupancy(tpw);
   return static_max > AGX_ILP_M5_OCCUPANCY_MARGIN
             ? (signed)(static_max - AGX_ILP_M5_OCCUPANCY_MARGIN)
             : 0;
}

/* Compute the largest AGX3B register budget (in halves, minus occupancy margin)
 * that cannot lose thread occupancy because threadgroup (shared) memory already
 * caps resident workgroups per core (32 KiB per core). Returns 0 when shared
 * memory does not constrain occupancy or workgroup size is variable. */
static signed
ilp_agx3b_shmem_free_cap(const agx_context *ctx)
{
   if (!ctx->nir || ctx->nir->info.workgroup_size_variable ||
       ctx->nir->info.shared_size == 0)
      return 0;
   const uint64_t tpw = (uint64_t)ctx->nir->info.workgroup_size[0] *
                        ctx->nir->info.workgroup_size[1] *
                        ctx->nir->info.workgroup_size[2];
   if (!tpw || tpw > 1024)
      return 0;
   const unsigned max_wgs = MAX2(1u, 32768u / ctx->nir->info.shared_size);
   const uint64_t shmem_threads = (uint64_t)max_wgs * tpw;
   if (shmem_threads >= 1024)
      return 0;
   const unsigned free_regs =
      agx_max_registers_for_occupancy((unsigned)shmem_threads);
   const signed cap = MIN2((signed)free_regs, AGX_ILP_AGX3B_MAX_HALVES) -
                      AGX_ILP_M5_OCCUPANCY_MARGIN;
   return cap > 0 ? cap : 0;
}

static signed
agx_ilp_agx3b_compute_granule_cap(signed peak)
{
   if (peak <= 0 || peak > 256)
      return 0;

   signed top;
   if (peak <= 48)
      top = 48;
   else if (peak <= 96)
      top = 96;
   else
      top = (signed)agx_occupancy_for_register_count((unsigned)peak)
               .max_registers;

   /* Caller passes allocator-compatible demand (power-of-two vector widths,
    * aligned reserved low registers, preload/export floors, and late-kill
    * overlaps), so a 4-half margin covers remaining packing slack without
    * crossing any granule or occupancy boundary. */
   const signed margin = 4;
   return peak + margin <= top ? top - margin : 0;
}

/* First AGX3B hardware register-file granule (48 halves = r0l..r23h,
 * max_reg <= 47). Small SFU-heavy fragment blocks stay strictly inside this
 * granule so RA keeps nr_gprs <= 48 and concurrent TA/FS overlap does not
 * lose a hardware granule. */
#define AGX_ILP_AGX3B_GRANULE_HALVES     48
#define AGX_ILP_AGX3B_TILE_GRANULE_CAP   (AGX_ILP_AGX3B_GRANULE_HALVES - 10)
#define AGX_ILP_AGX3B_TILE_FWD_FLOOR     (AGX_ILP_AGX3B_GRANULE_HALVES / 2)
#define AGX_ILP_AGX3B_TILE_FWD_MIN       (AGX_ILP_AGX3B_TILE_FWD_FLOOR - 6)
#define AGX_ILP_AGX3B_SAMPLE_GRANULE_CAP (AGX_ILP_AGX3B_GRANULE_HALVES - 4)
#define AGX_ILP_AGX3B_SAMPLE_GRANULE_FWD (AGX_ILP_AGX3B_GRANULE_HALVES - 6)

/* Keep AGX3B vertex-loop load/SFU ILP strictly inside the shader's current
 * occupancy step: preserve the 48-half Dynamic Caching granule while
 * program_peak + margin <= 48, otherwise use the real 104-half 1024-thread
 * occupancy step (eliminating the 41..48 and 89..96 dead zones) and never
 * cross an occupancy boundary. */
static signed
agx_ilp_agx3b_vertex_cap(signed program_peak, unsigned budget)
{
   const signed max_halves =
      MIN2((signed)budget, AGX_ILP_AGX3B_MAX_HALVES);
   if (program_peak < 0 ||
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > max_halves)
      return 0;

   const signed step_top =
      agx_occupancy_for_register_count(program_peak).max_registers;
   signed bound = MIN2(step_top, max_halves);
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <=
       AGX_ILP_AGX3B_GRANULE_HALVES)
      bound = MIN2(bound, AGX_ILP_AGX3B_GRANULE_HALVES);
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > bound)
      return 0;

   return bound - AGX_ILP_M5_OCCUPANCY_MARGIN;
}

static signed
agx_ilp_agx3b_vertex_ra_cap(signed program_peak, signed program_ra_peak,
                            unsigned budget)
{
   const signed max_halves =
      MIN2((signed)budget, AGX_ILP_AGX3B_MAX_HALVES);
   if (program_ra_peak < 0 || program_ra_peak + 4 > max_halves)
      return 0;

   const signed step_top =
      agx_occupancy_for_register_count(program_ra_peak).max_registers;
   signed bound = MIN2(step_top, max_halves);
   if (program_peak >= 0 &&
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <=
          AGX_ILP_AGX3B_GRANULE_HALVES)
      bound = MIN2(bound, AGX_ILP_AGX3B_GRANULE_HALVES);
   if (program_ra_peak + 4 > bound)
      return 0;

   return bound - 4;
}
static int
agx_ilp_agx3b_fragment_max_halves(agx_context *ctx)
{
   /* Match RA's actual AGX3B hardware register budget (agx3_register_budget()),
    * clamped to AGX_ILP_AGX3B_MAX_HALVES (184h): plain cube samples keep 184h
    * (176h with packed array scratch), own-scratch cube/cube-array samples keep
    * 184h, and unreserved 6-src cube-array or bias+min_lod samples stay at
    * AGX3B_CUBE_ARRAY_MAX_REGS (112h). */
   return MIN2(AGX_ILP_AGX3B_MAX_HALVES, (int)agx3_register_budget(ctx));
}

static bool
ilp_block_has_g18g_nonrelocatable_sample(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if ((I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD) &&
          !ilp_g18g_sample_relocatable(I))
         return true;
   }
   return false;
}

static bool
ilp_block_has_agx3b_nonrelocatable_sample(const agx_context *ctx,
                                          const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      if ((I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
           I->op == AGX_OPCODE_TEXTURE_LOAD ||
           I->op == AGX_OPCODE_IMAGE_LOAD) &&
          !ilp_agx3b_sample_relocatable_ctx(ctx, I))
         return true;
   }
   return false;
}

static signed
agx_ilp_agx3b_frag_granule_cap(signed cap, signed peak, signed margin)
{
   if (peak <= 48) {
      return peak + margin <= 48 ? MIN2(cap, 48 - margin)
                                 : MIN2(cap, 104 - margin);
   } else if (peak <= 104) {
      return MIN2(cap, 104 - margin);
   }
   return cap;
}

static signed
agx_ilp_agx3b_fragment_cap(agx_context *ctx, uint8_t **size16_out, void *memctx,
                           signed *program_peak_out)
{
   if (program_peak_out)
      *program_peak_out = 0;
   uint8_t *size16 = *size16_out;
   if (!size16) {
      size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      if (!size16)
         return 0;
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d)
            size16[I->dest[d].value] = agx_index_size_16(I->dest[d]);
      }
      *size16_out = size16;
   }

   signed program_peak = 0;
   agx_foreach_block(ctx, block)
      program_peak = MAX2(program_peak,
                          ilp_block_peak(ctx, block, size16, memctx));
   if (program_peak_out)
      *program_peak_out = program_peak;

   /* AGX2 fragments may issue independent samples together while the
    * enlarged live range still fits the full-occupancy register budget. */
   const int max_halves = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2
                             ? agx_max_registers_for_occupancy(1024)
                             : agx_ilp_agx3b_fragment_max_halves(ctx);
   if (program_peak < 0 ||
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > max_halves)
      return 0;

   const int step_top =
      agx_occupancy_for_register_count(program_peak).max_registers;
   const int bound = MIN2(step_top, max_halves);
   if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN > bound)
      return 0;

   return bound - AGX_ILP_M5_OCCUPANCY_MARGIN;
}

/* Work within the shader's physical budget, retaining space for later
 * lowering, vector alignment and the allocator's late kills. The sample
 * issue path separately bounds forward pressure, and RA applies the ISA's
 * operand limits to the actual source and destination registers. */
/* Effective register budget enforced by register allocation for this shader.
 * Keep dynamic ILP scheduling inside any active RT or sampled-compute cap so
 * hoisting loads or samples does not expand live pressure past the budget RA
 * is about to enforce and trigger avoidable scratch spills. */
static unsigned
agx_ilp_effective_register_budget(agx_context *ctx)
{
   unsigned budget = agx3_register_budget(ctx);
   if (ctx->is_preamble || ctx->key->is_helper)
      return budget;

   if (ctx->stage != MESA_SHADER_COMPUTE)
      return budget;

   if (ctx->out && ctx->out->uses_ray_traversal) {
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C) {
         unsigned rt_budget = ctx->m5_rt_register_budget
                                 ? ctx->m5_rt_register_budget
                                 : AGX_M5_RT_REGISTER_BUDGET;
         return MIN2(budget, rt_budget);
      }
      if (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
          ctx->key->has_scratch) {
         unsigned rt_budget = ctx->m5_rt_register_budget
                                 ? ctx->m5_rt_register_budget
                                 : AGX_AGX3B_RT_REGISTER_BUDGET;
         return MIN2(budget, rt_budget);
      }
   }

   /* Keep the ILP scheduler budget at TIGHT (144) rather than DENSE (136) so
    * load hoisting is not prematurely throttled before RA checks if the shader
    * fits at 136 halves. */
   unsigned level = MAX2(ctx->sampled_cap_level, AGX_SAMPLED_CAP_TIGHT);
   unsigned sampled_cap = agx_sampled_compute_cap_for_ctx(ctx, &level);
   if (sampled_cap && sampled_cap < budget)
      return sampled_cap;

   return budget;
}

static signed
ilp_dynamic_growth(signed program_peak, signed block_peak, unsigned budget,
                   unsigned window_halves)
{
   const signed cap = (signed)budget - AGX_ILP_FS_SAMPLE_SLACK;
   if (program_peak > cap)
      return 0;

   return MIN2(MAX2(cap - block_peak, 0), (signed)window_halves);
}

static bool
ilp_block_has_ray_traversal(const agx_block *block)
{
   agx_foreach_instr_in_block(block, I) {
      switch (I->op) {
      case AGX_OPCODE_INTERSECT_RAY_M5:
      case AGX_OPCODE_CONTINUE_RAY_M5:
      case AGX_OPCODE_ENTER_QUERY_M5:
      case AGX_OPCODE_INTERSECT_RAY_GEN1:
      case AGX_OPCODE_CONTINUE_RAY_GEN1:
         return true;
      default:
         break;
      }
   }
   return false;
}

static inline unsigned
ilp_dense_sample_cap_val(const agx_context *ctx)
{
   return ctx->m5_dense_sample_cap & ~AGX_DENSE_CAP_FLAGS;
}

static bool
ilp_schedule_m5_dense_sample_block(agx_context *ctx, agx_block *block,
                                   void *memctx, bool native_uniforms,
                                   unsigned alu_latency, signed peak,
                                   unsigned sample_halves, unsigned loads,
                                   const uint8_t *dense_ra_sizes,
                                   signed *file_budget_cache,
                                   struct sched_dag_state *dag_state)
{
   const unsigned raw_cap = ilp_dense_sample_cap_val(ctx);
   if (!dense_ra_sizes || raw_cap == 0 ||
       ilp_block_has_ray_traversal(block))
      return false;

   if (*file_budget_cache <= 0)
      *file_budget_cache = (signed)agx3_register_budget(ctx);
   const signed max_dense_cap = *file_budget_cache - 4;
   const signed dense_cap = MIN2((signed)raw_cap, max_dense_cap);
   const signed ra_peak =
      ilp_block_ra_demand(ctx, block, dense_ra_sizes, memctx);
   if (ra_peak <= 0 || dense_cap <= 0)
      return false;
   const bool skip_above_cap =
      (ctx->m5_dense_sample_cap & AGX_DENSE_CAP_SUBPEAK) != 0;
   if (skip_above_cap && dense_cap < max_dense_cap && ra_peak > dense_cap)
      return false;

   signed cap = dense_cap;
   signed sample_growth = 0;
   if (dense_cap > ra_peak && dense_cap > peak) {
      sample_growth = MIN2(
         MIN2(dense_cap - peak, dense_cap - ra_peak),
         (signed)(MIN2(sample_halves, AGX_ILP_FS_SAMPLE_HALVES) +
                  AGX_ILP_FS_SAMPLE_SLACK));
   } else {
      /* Block already reaches dense_cap at its peak: still allow zero-growth
       * bounded sample batching in its sub-peak regions strictly capped at
       * the block's existing modeled RA peak. */
      cap = ra_peak;
      sample_growth = 0;
   }

   /* Measure block live-in RA demand so high-live-in blocks back off fwd_cap
    * cleanly instead of blowing cap with in-block temporaries and rejecting
    * the entire block. */
   const bool allow_drain =
      (ctx->m5_dense_sample_cap & AGX_DENSE_CAP_DRAIN) != 0;
   signed live_in_ra = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, v) {
      if (v < ctx->alloc)
         live_in_ra += dense_ra_sizes[v];
   }
   /* For trial-gated drain passes on high-live-in blocks where conservative
    * alignment demand (ra_peak) slightly exceeds dense_cap (e.g. +4h), grant
    * a bounded 4h alignment headroom; the caller's post-RA pack gate enforces
    * the exact occupancy tier ceiling and zero spills. */
   if (allow_drain && !skip_above_cap && sample_growth == 0 &&
       cap == ra_peak && cap - live_in_ra < 24 &&
       ra_peak <= dense_cap + 8) {
      cap += 4;
      sample_growth = 4;
   }
   signed fwd_caps[5];
   unsigned nr_fwds = 0;
   fwd_caps[nr_fwds++] = AGX_ILP_FS_SAMPLE_HALVES;
   const signed room = cap - live_in_ra;
   if (room < AGX_ILP_FS_SAMPLE_HALVES - 8) {
      const signed tight =
         CLAMP(room, allow_drain ? 12 : 24, AGX_ILP_FS_SAMPLE_HALVES - 16);
      if (tight < fwd_caps[nr_fwds - 1])
         fwd_caps[nr_fwds++] = tight;
   }
   if (fwd_caps[nr_fwds - 1] > 24)
      fwd_caps[nr_fwds++] = 24;
   if (allow_drain && room < 24 && fwd_caps[nr_fwds - 1] > 16)
      fwd_caps[nr_fwds++] = 16;
   if (allow_drain && room < 24 && fwd_caps[nr_fwds - 1] > 12)
      fwd_caps[nr_fwds++] = 12;

   static const unsigned sample_windows[] = {
      AGX_ILP_FS_HOIST_SAMPLES, 4, 3, 2,
   };
   bool scheduled = false;
   for (unsigned fi = 0; fi < nr_fwds && !scheduled; ++fi) {
      for (unsigned w = 0; w < ARRAY_SIZE(sample_windows) && !scheduled; ++w) {
         if (ctx->key->dev.emit_agx3d && sample_windows[w] > 4)
            continue;
         scheduled = ilp_schedule_block(
            ctx, block, memctx, native_uniforms, alu_latency, 16 * alu_latency,
            sample_growth, cap, dense_ra_sizes, false, true, fwd_caps[fi],
            sample_windows[w], false, false, true, false, false, false, false,
            false, false, true, false, dag_state);
         if (!scheduled && allow_drain) {
            scheduled = ilp_schedule_block_drain(
               ctx, block, memctx, native_uniforms, alu_latency,
               16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
               true, fwd_caps[fi], sample_windows[w], false, false, true, false,
               false, true, false, false, false, true, false, dag_state);
         }
         if (!scheduled && allow_drain) {
            scheduled = ilp_schedule_block_drain(
               ctx, block, memctx, native_uniforms, alu_latency,
               16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
               true, fwd_caps[fi], sample_windows[w], false, false, true, false,
               false, false, false, false, false, true, false, dag_state);
         }
      }
   }
   if (!scheduled && loads > 0 &&
       ilp_block_has_chained_loads(ctx, block, memctx, true)) {
      for (unsigned fi = 0; fi < nr_fwds && !scheduled; ++fi) {
         for (unsigned w = 0; w < ARRAY_SIZE(sample_windows) && !scheduled;
              ++w) {
            if (ctx->key->dev.emit_agx3d && sample_windows[w] > 4)
               continue;
            scheduled = ilp_schedule_block(
               ctx, block, memctx, native_uniforms, alu_latency,
               16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
               true, fwd_caps[fi], sample_windows[w], false, true, true, false,
               false, true, true, false, false, true, false, dag_state);
         }
      }
   }
   if (scheduled)
      block->no_hoist_loads = true;
   return scheduled;
}

static bool
ilp_schedule_agx3_frag_dense_sample_block(
   agx_context *ctx, agx_block *block, void *memctx, bool native_uniforms,
   unsigned alu_latency, signed peak, unsigned samples, unsigned sample_halves,
   unsigned device_loads, const uint8_t *dense_ra_sizes,
   signed frag_max, signed file_budget, bool skip_above_cap,
   struct sched_dag_state *dag_state)
{
   const bool allow_drain = dag_state->allow_drain;
   const unsigned raw_cap = ilp_dense_sample_cap_val(ctx);
   if (!dense_ra_sizes || raw_cap == 0 ||
       frag_max <= 4 || file_budget <= 4 ||
       ilp_block_has_ray_traversal(block))
      return false;

   const signed max_dense_cap = MIN2(frag_max, file_budget - 4);
   const signed dense_cap = MIN2((signed)raw_cap, max_dense_cap);
   const signed ra_peak =
      ilp_block_ra_demand(ctx, block, dense_ra_sizes, memctx);
   if (ra_peak <= 0 || dense_cap <= 0)
      return false;
   if (skip_above_cap && dense_cap < max_dense_cap && ra_peak > dense_cap)
      return false;

   signed cap = dense_cap;
   signed sample_growth = 0;
   if (dense_cap > ra_peak && dense_cap > peak) {
      const unsigned max_halves = (unsigned)AGX_ILP_FS_SAMPLE_HALVES;
      const unsigned target_halves =
         sample_halves ? sample_halves : MIN2(device_loads * 4u, max_halves);
      sample_growth = MIN2(
         MIN2(dense_cap - peak, dense_cap - ra_peak),
         (signed)(MIN2(target_halves, max_halves) + AGX_ILP_FS_SAMPLE_SLACK));
   } else {
      cap = ra_peak;
      sample_growth = 0;
   }

   /* Measure block live-in RA demand so high-live-in blocks back off fwd_cap
    * cleanly instead of blowing cap with in-block temporaries and rejecting
    * the entire block. */
   signed live_in_ra = 0;
   U_SPARSE_BITSET_FOREACH_SET(&block->live_in, v) {
      if (v < ctx->alloc)
         live_in_ra += dense_ra_sizes[v];
   }
   signed fwd_caps[3];
   unsigned nr_fwds = 0;
   fwd_caps[nr_fwds++] = AGX_ILP_FS_SAMPLE_HALVES;
   const signed room = cap - live_in_ra;
   if (room < AGX_ILP_FS_SAMPLE_HALVES - 8) {
      const signed tight = CLAMP(room, 24, AGX_ILP_FS_SAMPLE_HALVES - 16);
      if (tight < fwd_caps[nr_fwds - 1])
         fwd_caps[nr_fwds++] = tight;
   }
   if (fwd_caps[nr_fwds - 1] > 24)
      fwd_caps[nr_fwds++] = 24;

   static const unsigned sample_windows[] = {
      AGX_ILP_FS_HOIST_SAMPLES, 4, 3, 2,
   };
   const bool nonreloc =
      ctx->key->dev.emit_agx3d
         ? ilp_block_has_g18g_nonrelocatable_sample(block)
         : ilp_block_has_agx3b_nonrelocatable_sample(ctx, block);
   bool scheduled = false;
   if (samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) {
      /* Batch dense texture samples without hoisting device loads first so
       * multi-tap sample blocks keep full sample windows and minimal register
       * growth; preserve sample order in agx_hoist_loads() while still letting
       * RA-capped device_load hoisting run separately. */
      for (unsigned fi = 0; fi < nr_fwds && !scheduled; ++fi) {
         for (unsigned w = 0; w < ARRAY_SIZE(sample_windows) && !scheduled;
              ++w) {
            if (ctx->key->dev.emit_agx3d && sample_windows[w] > 4)
               continue;
            scheduled = ilp_schedule_block(
               ctx, block, memctx, native_uniforms, alu_latency,
               16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
               true, fwd_caps[fi], sample_windows[w], false, false, true, false,
               false, true, false, false, false, true, false, dag_state);
            if (!scheduled && allow_drain) {
               scheduled = ilp_schedule_block_drain(
                  ctx, block, memctx, native_uniforms, alu_latency,
                  16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
                  true, fwd_caps[fi], sample_windows[w], false, false, true,
                  false, false, true, false, false, false, true, false,
                  dag_state);
            }
            if (!scheduled && allow_drain) {
               scheduled = ilp_schedule_block_drain(
                  ctx, block, memctx, native_uniforms, alu_latency,
                  16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
                  true, fwd_caps[fi], sample_windows[w], false, false, true,
                  false, false, false, false, false, false, true, false,
                  dag_state);
            }
         }
      }
      if (scheduled) {
         if (device_loads > 0)
            block->no_hoist_tex = true;
         else
            block->no_hoist_loads = true;
         return true;
      }
   }

   if (device_loads >= 2 && !nonreloc) {
      const bool has_chained =
         ilp_block_has_chained_loads(ctx, block, memctx, true);
      for (unsigned fi = 0; fi < nr_fwds && !scheduled; ++fi) {
         if (has_chained) {
            for (unsigned w = 0; w < ARRAY_SIZE(sample_windows) && !scheduled;
                 ++w) {
               if (ctx->key->dev.emit_agx3d && sample_windows[w] > 4)
                  continue;
               scheduled = ilp_schedule_block(
                  ctx, block, memctx, native_uniforms, alu_latency,
                  16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
                  true, fwd_caps[fi], sample_windows[w], false, true, true,
                  false, false, true, true, false, false, true, false,
                  dag_state);
            }
         }
         for (unsigned w = 0; w < ARRAY_SIZE(sample_windows) && !scheduled;
              ++w) {
            if (ctx->key->dev.emit_agx3d && sample_windows[w] > 4)
               continue;
            scheduled = ilp_schedule_block(
               ctx, block, memctx, native_uniforms, alu_latency,
               16 * alu_latency, sample_growth, cap, dense_ra_sizes, false,
               true, fwd_caps[fi], sample_windows[w], false, true, true, false,
               false, true, false, false, false, true, false, dag_state);
         }
      }
      if (scheduled)
         block->no_hoist_loads = true;
   }
   return scheduled;
}

static bool
value_is_direct_device_load(agx_index v, agx_instr *const *defs, unsigned alloc,
                            unsigned depth, bool allow_f2f16)
{
   if (depth > 6 || v.type != AGX_INDEX_NORMAL || v.value >= alloc)
      return false;

   const agx_instr *def = defs[v.value];
   if (!def)
      return false;
   if (def->op == AGX_OPCODE_DEVICE_LOAD)
      return true;
   if (def->op == AGX_OPCODE_SPLIT || def->op == AGX_OPCODE_MOV)
      return def->nr_srcs >= 1 &&
             value_is_direct_device_load(def->src[0], defs, alloc, depth + 1,
                                         allow_f2f16);
   /* Soft-fault robustness zero-select (icmpsel cond, thresh, #0, load_val)
    * wraps a direct device_load without dequantization math. */
   if (def->op == AGX_OPCODE_ICMPSEL && def->nr_srcs >= 4) {
      const bool s2_zero =
         def->src[2].type == AGX_INDEX_IMMEDIATE && def->src[2].value == 0;
      const bool s3_zero =
         def->src[3].type == AGX_INDEX_IMMEDIATE && def->src[3].value == 0;
      if (s2_zero && !s3_zero)
         return value_is_direct_device_load(def->src[3], defs, alloc, depth + 1,
                                            allow_f2f16);
      if (s3_zero && !s2_zero)
         return value_is_direct_device_load(def->src[2], defs, alloc, depth + 1,
                                            allow_f2f16);
   }
   /* Narrowing f2f16 (fadd.16 dst, src32, -0.0) in f32 GEMM tile loads is a
    * trivial copy-convert rather than multi-op dequantization. */
   if (allow_f2f16 && def->op == AGX_OPCODE_FADD && def->nr_dests == 1 &&
       def->nr_srcs == 2 && def->dest[0].size == AGX_SIZE_16 &&
       def->src[0].size == AGX_SIZE_32 && !def->src[0].neg &&
       !def->src[0].abs && !def->saturate &&
       agx_is_equiv(def->src[1], agx_negzero()))
      return value_is_direct_device_load(def->src[0], defs, alloc, depth + 1,
                                         allow_f2f16);
   if (def->op == AGX_OPCODE_COLLECT && def->nr_srcs > 0) {
      agx_foreach_src(def, s) {
         if (!value_is_direct_device_load(def->src[s], defs, alloc, depth + 1,
                                          allow_f2f16))
            return false;
      }
      return true;
   }
   return false;
}

/* Return true for G18G cooperative-matrix compute blocks where at least half of
 * threadgroup tile stores write device_load results directly to shared memory
 * (or through a trivial f32->f16 narrowing move when allow_f2f16 is true). */
static bool
g18_block_has_direct_matmad_local_stores(agx_context *ctx,
                                         const agx_block *block, void *memctx,
                                         agx_instr ***direct_defs,
                                         bool allow_f2f16)
{
   if (!ctx->key || !ctx->key->dev.emit_agx3d ||
       ctx->stage != MESA_SHADER_COMPUTE || !ctx->alloc)
      return false;

   bool has_matmad = false;
   unsigned total_local_stores = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_MATMAD16_AGX3 ||
          I->op == AGX_OPCODE_MATMAD8_AGX3)
         has_matmad = true;
      else if (I->op == AGX_OPCODE_LOCAL_STORE)
         total_local_stores++;
   }
   if (!has_matmad || total_local_stores == 0)
      return false;

   if (!*direct_defs) {
      *direct_defs = memctx ? rzalloc_array(memctx, agx_instr *, ctx->alloc)
                            : calloc(ctx->alloc, sizeof(**direct_defs));
      if (!*direct_defs)
         return false;
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d) {
            if (I->dest[d].value < ctx->alloc)
               (*direct_defs)[I->dest[d].value] = I;
         }
      }
   }

   unsigned direct_local_stores = 0;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_LOCAL_STORE && I->nr_srcs >= 1 &&
          value_is_direct_device_load(I->src[0], *direct_defs, ctx->alloc, 0,
                                      allow_f2f16))
         direct_local_stores++;
   }
   return direct_local_stores > 0 &&
          direct_local_stores * 2u >= total_local_stores;
}

/* Direct-load matmad loops (f16/bf16) skip full ILP scheduling to keep their
 * pre-barrier device_load/local_store copy waves intact, which otherwise leaves
 * a trailing threadgroup barrier stranded after the final register-only matmad
 * pair. Hoist such a barrier directly ahead of the trailing matmad instructions
 * (right after the local_loads feeding them), matching quantized matmad loops.
 */
static void
g18_hoist_trailing_matmad_barrier(agx_block *block)
{
   agx_foreach_instr_in_block_safe(block, I) {
      if (instr_after_logical_end(I))
         break;
      if (I->op != AGX_OPCODE_SCOPED_BARRIER_AGX3 &&
          I->op != AGX_OPCODE_THREADGROUP_BARRIER)
         continue;

      agx_instr *target = NULL;
      for (struct list_head *n = I->link.prev; n != &block->instructions;
           n = n->prev) {
         agx_instr *P = list_entry(n, agx_instr, link);
         if (P->op == AGX_OPCODE_MATMAD16_AGX3 ||
             P->op == AGX_OPCODE_MATMAD8_AGX3) {
            target = P;
            continue;
         }
         if (P->op == AGX_OPCODE_COLLECT || P->op == AGX_OPCODE_SPLIT ||
             (P->op == AGX_OPCODE_MOV && !P->dest[0].memory &&
              !P->src[0].memory))
            continue;
         break;
      }

      if (target) {
         list_del(&I->link);
         list_addtail(&I->link, &target->link);
      }
   }
}

void
agx_ilp_schedule_ex(agx_context *ctx, bool live_sets_valid)
{
   const unsigned alu_latency = AGX_ILP_ALU_LATENCY;

   if (!live_sets_valid)
      agx_compute_liveness(ctx);
   void *memctx = ralloc_context(ctx);
   struct sched_dag_state dag_state = {0};

   bool native_uniforms = false;
   bool agx3b_frag_cap_ready = false;
   signed agx3b_frag_cap = 0;
   signed agx3b_frag_program_peak = 0;
   agx_instr **g18_direct_defs = NULL;
   agx_foreach_instr_global(ctx, I) {
      native_uniforms |= native_uniform_write(I) ||
                         I->op == AGX_OPCODE_UNIFORM_STORE;
   }

   /* Loop bodies, single-tile blend blocks and constant programs: that is
    * where Apple's interleaving was measured to pay. Other straight-line code
    * keeps the pressure schedule (offline, scheduling it grew some meta
    * shaders' registers).
    * In structured AGX control flow a loop spans the source-order interval
    * from its header to the block holding the back edge. */
   unsigned nr_blocks = 0;
   agx_foreach_block(ctx, block)
      nr_blocks = MAX2(nr_blocks, block->index + 1);
   bool *in_loop = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   if (!in_loop) {
      ralloc_free(memctx);
      return;
   }
   agx_foreach_block(ctx, block) {
      agx_foreach_successor(block, succ) {
         if (succ->loop_header && succ->index <= block->index) {
            for (unsigned i = succ->index; i <= block->index; ++i)
               in_loop[i] = true;
         }
      }
   }

   const bool is_agx3 = agx_isa_is_agx3(ctx->key->dev.encoding);
   const bool m5 = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C;
   const bool dynamic = ilp_dynamic_caching(ctx);
   const bool m5_compute =
      m5 && ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble;
   const bool g18_compute =
      m5_compute && ctx->key->dev.emit_agx3d && !ctx->key->is_helper &&
      !(ctx->out && ctx->out->uses_ray_traversal);
   const bool agx3b_compute =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble;
   bool m5_dense_sample_trial = false;
   if ((m5_compute || agx3b_compute) &&
       (dynamic || g18_compute || (ctx->out && ctx->out->uses_ray_traversal)) &&
       ctx->m5_dense_sample_cap > 0 && !ctx->ra_budget_cut) {
      /* Qualify spill-free multi-sample compute shaders directly by >= 4
       * relocatable texture/image reads on AGX3B, M5, and G18G. */
      unsigned total_samples = 0;
      agx_foreach_instr_global(ctx, I) {
         if (ilp_is_sample(ctx, I) && ++total_samples >= 4)
            break;
      }
      m5_dense_sample_trial = total_samples >= 4;
   }
   const bool agx3_gfx_dense_stage =
      !ctx->is_preamble &&
      (ctx->stage == MESA_SHADER_FRAGMENT ||
       ctx->stage == MESA_SHADER_VERTEX) &&
      is_agx3;
   bool agx3_gfx_dense_trial = false;
   if (agx3_gfx_dense_stage &&
       ctx->m5_dense_sample_cap > 0 && !ctx->ra_budget_cut &&
       !(ctx->out && ctx->out->uses_ray_traversal) && !ctx->any_interlock) {
      unsigned total_samples = 0;
      unsigned total_dev_loads = 0;
      agx_foreach_instr_global(ctx, I) {
         if (ilp_is_sample(ctx, I))
            total_samples++;
         else if (I->op == AGX_OPCODE_DEVICE_LOAD && !I->coherent)
            total_dev_loads++;
      }
      agx3_gfx_dense_trial = total_samples >= 2 || total_dev_loads >= 4;
   }
   const bool pf_subpeak_only =
      ctx->sample_sched_mode != AGX_M5_SAMPLE_SCHED_DEFAULT &&
      !ctx->is_preamble;
   const bool agx3_pf_compute =
      agx3b_compute || (m5_compute && !ctx->key->dev.emit_agx3d);
   if (pf_subpeak_only && !m5_dense_sample_trial && !agx3_gfx_dense_trial &&
       (!dynamic || ctx->key->dev.emit_agx3d || ctx->ra_budget_cut ||
        !agx3_pf_compute)) {
      ralloc_free(memctx);
      return;
   }
   const bool shared_compute_loads =
      !ctx->is_preamble && ctx->stage == MESA_SHADER_COMPUTE;
   /* Geometry-side stages use the sample schedule for copies and loop
    * samples, while other blocks retain their usual schedule below. */
   const bool geometry_copy = (m5 || dynamic) && !ctx->is_preamble &&
      ctx->stage != MESA_SHADER_COMPUTE &&
      ctx->stage != MESA_SHADER_FRAGMENT;
   /* Geometry copy blocks and compute copy loops use the sample schedule. */
   bool *copy_mode = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   if (!copy_mode) {
      ralloc_free(memctx);
      return;
   }
   bool any_copy = false;
   if (!pf_subpeak_only &&
       (geometry_copy || m5_compute ||
        (dynamic && ctx->stage == MESA_SHADER_COMPUTE))) {
      agx_foreach_block(ctx, block) {
         if (block->index < nr_blocks &&
             (geometry_copy || in_loop[block->index]) &&
             ilp_copy_block(ctx, block)) {
            copy_mode[block->index] = true;
            any_copy = true;
         }
      }
   }
   if (any_copy) {
      agx_instr **defs = rzalloc_array(memctx, agx_instr *, MAX2(ctx->alloc, 1));
      agx_block **def_blocks =
         rzalloc_array(memctx, agx_block *, MAX2(ctx->alloc, 1));
      if (!defs || !def_blocks) {
         ralloc_free(memctx);
         return;
      }
      agx_foreach_block(ctx, block) {
         agx_foreach_instr_in_block(block, I) {
            agx_foreach_ssa_dest(I, d) {
               defs[I->dest[d].value] = I;
               def_blocks[I->dest[d].value] = block;
            }
         }
      }
      bool sunk = false;
      agx_foreach_block(ctx, block) {
         if (block->index < nr_blocks && copy_mode[block->index])
            sunk |= ilp_sink_copy_constants(ctx, block, defs, def_blocks, memctx);
      }
      if (sunk) {
         agx_dce(ctx, true);
         agx_compute_liveness(ctx);
      }
   }

   /* Geometry-side loop blocks with several samples and no memory writes:
    * after agx_nir_opt_sink_loop_sample_uses the robustness2 sampled_image
    * 3D vertex loop ends in a block holding two samples and the consumers of
    * all twelve; the pressure order placed those two samples late, behind
    * the consumers of the earlier ten, each completing on its own. */
   bool *loop_sample_mode = rzalloc_array(memctx, bool, MAX2(nr_blocks, 1));
   if (!loop_sample_mode) {
      ralloc_free(memctx);
      return;
   }
   if (geometry_copy) {
      agx_foreach_block(ctx, block) {
         if (block->index < nr_blocks && in_loop[block->index] &&
             !copy_mode[block->index] &&
             ilp_block_samples(ctx, block) >= AGX_ILP_M5_LOOP_MIN_SAMPLES)
            loop_sample_mode[block->index] = true;
      }
   }

   /* Keep the legacy fragment policy for shaders outside Dynamic Caching ILP. */
   const bool m5_fragment = m5 && !ctx->is_preamble &&
      ctx->stage == MESA_SHADER_FRAGMENT;
   const bool m5_fragment_ilp = m5_fragment;
   /* G18G regresses when hoisting texture samples inside fragment loops
    * (extra register pressure and staging copies), so keep fragment loop
    * sample hoisting disabled on emit_agx3d while enabling straight-line
    * fragment and device-load ILP. */
   const bool m5_fragment_loop_ilp =
      m5_fragment_ilp && !ctx->key->dev.emit_agx3d;
   const bool m5_vertex_ilp = m5 &&
      !ctx->is_preamble && ctx->stage == MESA_SHADER_VERTEX;
   const bool agx3b_vertex_ilp =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      !ctx->is_preamble && ctx->stage == MESA_SHADER_VERTEX && dynamic;
   const bool agx3b_fragment_ilp =
      ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
      !ctx->is_preamble && ctx->stage == MESA_SHADER_FRAGMENT;
   const bool agx2 = ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2;
   const bool agx2_fragment_ilp =
      agx2 && !ctx->is_preamble && ctx->stage == MESA_SHADER_FRAGMENT;
   const bool agx2_vertex_ilp =
      agx2 && !ctx->is_preamble && ctx->stage == MESA_SHADER_VERTEX;

   uint8_t *size16 = NULL;
   uint8_t *ra_size16 = NULL;
   uint8_t *frag_step_ra_size16 = NULL;
   signed occupancy_cap = 0, load_cap = 0, program_peak = 0, program_ra_peak = 0;
   signed program_step_ra_peak = 0;
   const bool measure_peak =
      m5_compute || shared_compute_loads || geometry_copy || m5_fragment ||
      agx3b_fragment_ilp || agx3b_vertex_ilp || agx3_gfx_dense_trial ||
      agx2_fragment_ilp || agx2_vertex_ilp;
   if (measure_peak || ctx->is_preamble) {
      size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      ra_size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      if (!size16 || !ra_size16) {
         ralloc_free(memctx);
         return;
      }
      agx_foreach_instr_global(ctx, I) {
         agx_foreach_ssa_dest(I, d) {
            const uint8_t sz = agx_index_size_16(I->dest[d]);
            size16[I->dest[d].value] = sz;
            ra_size16[I->dest[d].value] = util_next_power_of_two(sz);
         }
      }
   }
   if ((m5_fragment_ilp || agx3b_fragment_ilp || agx2_fragment_ilp ||
        m5_vertex_ilp || agx3b_vertex_ilp || agx2_vertex_ilp ||
        ((m5_compute || agx3b_compute) &&
         ((!ctx->key->dev.emit_agx3d && dynamic) || m5_dense_sample_trial))) &&
       ra_size16) {
      frag_step_ra_size16 = ralloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      bool *is_vec4_tex = rzalloc_array(memctx, bool, MAX2(ctx->alloc, 1));
      if (frag_step_ra_size16 && is_vec4_tex) {
         memcpy(frag_step_ra_size16, ra_size16, MAX2(ctx->alloc, 1));
         agx_foreach_instr_global(ctx, I) {
            if (ilp_is_sample(ctx, I) && I->nr_dests >= 1 &&
                I->dest[0].type == AGX_INDEX_NORMAL &&
                agx_index_size_16(I->dest[0]) == 8 &&
                I->dest[0].value < ctx->alloc) {
               is_vec4_tex[I->dest[0].value] = true;
            }
         }
         agx_foreach_instr_global(ctx, I) {
            if (I->op != AGX_OPCODE_SPLIT || I->nr_srcs < 1 ||
                I->src[0].type != AGX_INDEX_NORMAL ||
                I->src[0].value >= ctx->alloc ||
                !is_vec4_tex[I->src[0].value])
               continue;
            unsigned sum = 0;
            int first = -1;
            agx_foreach_ssa_dest(I, d) {
               const unsigned dv = I->dest[d].value;
               if (dv < ctx->alloc) {
                  sum += frag_step_ra_size16[dv];
                  if (first < 0)
                     first = dv;
               }
            }
            /* Masked texture splits leave the remaining lanes of an 8-half
             * aligned vector slot blocked against other vec4 texture dests in
             * RA; account for the full 8-half slot while the channel is live. */
            if (first >= 0 && sum > 0 && sum < 8)
               frag_step_ra_size16[first] += 8 - sum;
         }
      } else {
         frag_step_ra_size16 = ra_size16;
      }
   }
   if (measure_peak) {
      agx_foreach_block(ctx, block) {
         program_peak = MAX2(program_peak,
                             ilp_block_peak(ctx, block, size16, memctx));
         program_ra_peak = MAX2(program_ra_peak,
                                ilp_block_ra_demand(ctx, block, ra_size16, memctx));
         if (frag_step_ra_size16) {
            program_step_ra_peak = MAX2(
               program_step_ra_peak,
               ilp_block_ra_demand(ctx, block, frag_step_ra_size16, memctx));
         }
      }
   }
   if (measure_peak && !dynamic && !agx3b_fragment_ilp &&
       !agx2_fragment_ilp && !agx2_vertex_ilp) {
      /* Keep the original occupancy policy for static splits and traversal.
       * For M5 fragments, stay strictly inside the shader's current occupancy
       * step rather than rounding up into a lower-occupancy bucket when peak
       * is within AGX_ILP_M5_OCCUPANCY_MARGIN of a step boundary. */
      if (m5_fragment) {
         if (program_peak >= 0 &&
             program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <=
                AGX_ILP_M5_MAX_HALVES) {
            const int step_top = MIN2(
               (int)agx_occupancy_for_register_count(program_peak).max_registers,
               AGX_ILP_M5_MAX_HALVES);
            if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= step_top)
               occupancy_cap = step_top - AGX_ILP_M5_OCCUPANCY_MARGIN;
         }
         load_cap = agx_ilp_m5_device_load_cap(program_peak);
      } else if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <=
                 (agx3b_compute ? AGX3B_NUM_REGS : AGX_ILP_M5_MAX_HALVES)) {
         const int max_halves =
            agx3b_compute ? AGX3B_NUM_REGS : AGX_ILP_M5_MAX_HALVES;
         occupancy_cap = MIN2((int)agx_occupancy_for_register_count(
            program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN).max_registers,
            max_halves) -
            AGX_ILP_M5_OCCUPANCY_MARGIN;
         load_cap = agx_ilp_device_load_cap(program_peak, max_halves);
         if ((!is_agx3 || ctx->key->dev.emit_agx3d) &&
             mesa_shader_stage_is_compute(ctx->stage)) {
            signed static_cap = ilp_static_compute_cap(ctx);
            occupancy_cap = MIN2(occupancy_cap, static_cap);
            if (ctx->key->dev.emit_agx3d &&
                program_peak + AGX_ILP_M5_LOAD_HEADROOM >
                   static_cap + AGX_ILP_M5_OCCUPANCY_MARGIN)
               load_cap = 0;
            else
               load_cap = MIN2(load_cap, static_cap);
         }
      }
   }

   signed m5_ra_cap = 0;
   if (m5_fragment && !dynamic && program_ra_peak >= 0 &&
       program_ra_peak + 4 <= AGX_ILP_M5_MAX_HALVES) {
      const int ra_step_top = MIN2(
         (int)agx_occupancy_for_register_count(program_ra_peak).max_registers,
         AGX_ILP_M5_MAX_HALVES);
      if (program_ra_peak + 4 <= ra_step_top)
         m5_ra_cap = ra_step_top - 4;
   }
   const signed m5_frag_step_cap =
      (m5_fragment_ilp && occupancy_cap > 0 && m5_ra_cap > 0)
         ? MIN2(m5_ra_cap, occupancy_cap)
         : 0;
   const bool m5_frag_has_headroom =
      m5_frag_step_cap >=
      program_step_ra_peak + AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
   /* After sinking copies and DCE, scheduling only reorders instructions.
    * Compute the file alignment and texture limits once for the shader,
    * rather than walking every instruction for each fragment block.
    */
   const unsigned raw_file_budget =
      (dynamic || m5_fragment_ilp || agx3b_fragment_ilp || agx3_gfx_dense_trial)
         ? agx3_register_budget(ctx)
         : 0;
   const signed file_budget =
      (ctx->frag_register_budget > 0 && raw_file_budget > 0)
         ? (signed)MIN2(raw_file_budget, ctx->frag_register_budget)
         : (signed)raw_file_budget;
   const signed agx3b_frag_max =
      agx3b_fragment_ilp ? agx_ilp_agx3b_fragment_max_halves(ctx) : 0;
   const signed agx3b_frag_budget = MIN2(file_budget, agx3b_frag_max);
   const bool agx3b_frag_spilling =
      agx3b_frag_budget > AGX_ILP_M5_OCCUPANCY_MARGIN &&
      (program_ra_peak >= agx3b_frag_budget - AGX_ILP_M5_OCCUPANCY_MARGIN ||
       program_peak >= agx3b_frag_budget - AGX_ILP_M5_OCCUPANCY_MARGIN);
   const unsigned dense_cap_val = ilp_dense_sample_cap_val(ctx);
   const bool dense_subpeak_flag =
      (ctx->m5_dense_sample_cap & AGX_DENSE_CAP_SUBPEAK) != 0 &&
      dense_cap_val > 0 && !ctx->ra_budget_cut &&
      !(ctx->out && ctx->out->uses_ray_traversal) && !ctx->any_interlock;
   const bool agx3b_frag_dense_subpeak =
      agx3b_fragment_ilp && dense_subpeak_flag;
   const bool m5_frag_dense_subpeak =
      m5_fragment_ilp && !dynamic && dense_subpeak_flag;
   const bool m5_frag_spilling =
      m5_fragment_ilp && !dynamic && file_budget > AGX_ILP_M5_OCCUPANCY_MARGIN &&
      (program_ra_peak >= file_budget - AGX_ILP_M5_OCCUPANCY_MARGIN ||
       program_peak >= file_budget - AGX_ILP_M5_OCCUPANCY_MARGIN);

   signed m5_frag_occ_ceil = occupancy_cap;
   signed m5_frag_ra_ceil = m5_ra_cap;
   signed m5_frag_subpeak_cap = 0;
   if (m5_fragment_ilp && !dynamic) {
      const signed max_ra_ceil =
         file_budget - AGX_ILP_M5_LOAD_HEADROOM;
      signed occ_step_top = 0, ra_step_top = 0;
      if (program_peak >= 0) {
         const int eff_peak = MIN2(program_peak, AGX_ILP_M5_MAX_HALVES);
         occ_step_top =
            agx_occupancy_for_register_count(eff_peak).max_registers;
         if (m5_frag_occ_ceil <= 0 && occ_step_top > AGX_ILP_M5_OCCUPANCY_MARGIN)
            m5_frag_occ_ceil = MIN2(occ_step_top - AGX_ILP_M5_OCCUPANCY_MARGIN,
                                    max_ra_ceil);
         else if (m5_frag_occ_ceil > max_ra_ceil)
            m5_frag_occ_ceil = max_ra_ceil;
      }
      if (program_ra_peak >= 0) {
         const int eff_ra_peak = MIN2(program_ra_peak, AGX_ILP_M5_MAX_HALVES);
         ra_step_top =
            agx_occupancy_for_register_count(eff_ra_peak).max_registers;
         if (m5_frag_ra_ceil <= 0 && ra_step_top > 4)
            m5_frag_ra_ceil = MIN2(ra_step_top - 4, max_ra_ceil);
         else if (m5_frag_ra_ceil > max_ra_ceil)
            m5_frag_ra_ceil = max_ra_ceil;
      }
      const signed min_step_top =
         (occ_step_top > 0 && ra_step_top > 0)
            ? MIN2(occ_step_top, ra_step_top)
            : MAX2(occ_step_top, ra_step_top);
      if (min_step_top > AGX_ILP_M5_LOAD_HEADROOM)
         m5_frag_subpeak_cap =
            MIN2(min_step_top - AGX_ILP_M5_LOAD_HEADROOM, max_ra_ceil);
      if (m5_frag_dense_subpeak) {
         if (m5_frag_occ_ceil > 0)
            m5_frag_occ_ceil = MIN2(m5_frag_occ_ceil, (signed)dense_cap_val);
         if (m5_frag_ra_ceil > 0)
            m5_frag_ra_ceil = MIN2(m5_frag_ra_ceil, (signed)dense_cap_val);
         if (m5_frag_subpeak_cap > 0)
            m5_frag_subpeak_cap =
               MIN2(m5_frag_subpeak_cap, (signed)dense_cap_val);
         else if (max_ra_ceil > 0)
            m5_frag_subpeak_cap = MIN2((signed)dense_cap_val, max_ra_ceil);
      }
   }

   signed agx3b_ra_cap = 0;
   signed agx3b_frag_subpeak_cap = 0;
   if (agx3b_fragment_ilp && program_ra_peak >= 0) {
      const int max_halves = agx3b_frag_max;
      if (program_ra_peak + 4 <= max_halves) {
         const int ra_step_top =
            agx_occupancy_for_register_count(program_ra_peak).max_registers;
         const int bound = MIN2(ra_step_top, max_halves);
         if (program_ra_peak + 4 <= bound)
            agx3b_ra_cap = bound - 4;
      }
      /* Mirror M5 subpeak fragment sample batching: when a single peak block
       * sits within the occupancy-step margin of its tier ceiling (zeroing
       * agx3b_frag_cap/agx3b_ra_cap for the whole shader), genuinely sub-peak
       * blocks can still batch independent texture samples strictly below
       * step_top - AGX_ILP_M5_LOAD_HEADROOM without raising shader GPR count
       * or crossing an occupancy tier. Shaders already above max_halves stay
       * untouched to preserve the 184-half / cube-array / 256-half ceilings. */
      const signed max_ra_ceil =
         MIN2(file_budget - AGX_ILP_M5_LOAD_HEADROOM,
              max_halves - AGX_ILP_M5_OCCUPANCY_MARGIN);
      if (agx3b_frag_dense_subpeak && !agx3b_frag_spilling && max_ra_ceil > 0) {
         /* Trial-gated sub-peak AGX3B fragment recovery: keep trial[0]
          * (m5_dense_sample_cap == 0) untouched, while allowing flagged trial
          * runs to batch sub-peak blocks up to the trial's dense cap clamped
          * to the safe file/budget ceiling. */
         agx3b_frag_subpeak_cap =
            MIN2((signed)dense_cap_val, max_ra_ceil);
      } else if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= max_halves &&
                 program_ra_peak + 4 <= max_halves) {
         signed occ_step_top = 0;
         if (program_peak >= 0) {
            occ_step_top =
               agx_occupancy_for_register_count(program_peak).max_registers;
         }
         const signed ra_step_top =
            agx_occupancy_for_register_count(program_ra_peak).max_registers;
         const signed min_step_top =
            (occ_step_top > 0 && ra_step_top > 0)
               ? MIN2(occ_step_top, ra_step_top)
               : MAX2(occ_step_top, ra_step_top);
         if (min_step_top > AGX_ILP_M5_LOAD_HEADROOM && max_ra_ceil > 0)
            agx3b_frag_subpeak_cap =
               MIN2(min_step_top - AGX_ILP_M5_LOAD_HEADROOM, max_ra_ceil);
      } else if (agx3b_frag_dense_subpeak && max_ra_ceil > 0) {
         agx3b_frag_subpeak_cap =
            MIN2((signed)dense_cap_val, max_ra_ceil);
      }
      if (agx3b_frag_dense_subpeak && agx3b_frag_subpeak_cap > 0) {
         agx3b_frag_subpeak_cap =
            MIN2(agx3b_frag_subpeak_cap, (signed)dense_cap_val);
      }
   }
   dag_state.allow_drain = agx3b_frag_dense_subpeak && !agx3b_frag_spilling;

   /* AGX2 (M1/M2) has no static TPS (spills go to helper-backed device memory),
    * so keep graphics ILP scheduling strictly inside the shader's current
    * static occupancy tier with an 8-half margin, and disable growth altogether
    * in the top 233..256-half tier right below spilling. Sub-peak blocks may
    * still batch strictly below step_top - 16 without lifting shader GPR count. */
   signed agx2_occ_cap = 0;
   signed agx2_ra_cap = 0;
   signed agx2_step_cap = 0;
   signed agx2_subpeak_cap = 0;
   if ((agx2_fragment_ilp || agx2_vertex_ilp) && program_peak >= 0 &&
       program_ra_peak >= 0 &&
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= AGX_NUM_REGS &&
       program_ra_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= AGX_NUM_REGS) {
      const signed occ_step_top =
         (signed)agx_occupancy_for_register_count(program_peak).max_registers;
      const signed ra_step_top =
         (signed)agx_occupancy_for_register_count(program_ra_peak).max_registers;
      const signed min_step_top = MIN2(occ_step_top, ra_step_top);
      if (min_step_top < AGX_NUM_REGS) {
         if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= occ_step_top)
            agx2_occ_cap = occ_step_top - AGX_ILP_M5_OCCUPANCY_MARGIN;
         if (program_ra_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= ra_step_top)
            agx2_ra_cap = ra_step_top - AGX_ILP_M5_OCCUPANCY_MARGIN;
         if (agx2_occ_cap > 0 && agx2_ra_cap > 0)
            agx2_step_cap = MIN2(agx2_occ_cap, agx2_ra_cap);
         if (min_step_top > AGX_ILP_M5_LOAD_HEADROOM)
            agx2_subpeak_cap = min_step_top - AGX_ILP_M5_LOAD_HEADROOM;
      }
   }

   const unsigned budget = dynamic ? file_budget : 0;
   const unsigned load_budget =
      dynamic ? agx_ilp_effective_register_budget(ctx) : 0;
   signed compute_file_budget = raw_file_budget;
   bool sampled_cap_ready = false;
   unsigned sampled_cap_cached = 0;
   unsigned sampled_cap_level_cached = 0;
   const signed g18_static_compute_cap =
      (ctx->key->dev.emit_agx3d && mesa_shader_stage_is_compute(ctx->stage))
         ? ilp_static_compute_cap(ctx)
         : AGX_ILP_M5_MAX_HALVES;
   const bool g18_static_headroom =
      !ctx->key->dev.emit_agx3d ||
      program_peak + AGX_ILP_M5_LOAD_HEADROOM <=
         g18_static_compute_cap + AGX_ILP_M5_OCCUPANCY_MARGIN;
   const signed device_load_cap =
      shared_compute_loads && g18_static_headroom
         ? MIN2(agx_ilp_device_load_cap(program_peak,
                                        agx3b_compute ? AGX3B_NUM_REGS
                                                      : AGX_ILP_M5_MAX_HALVES),
                g18_static_compute_cap)
         : 0;
   /* Wider windows for two-level indirect load chains stay inside the
    * program's occupancy step, and that step ends where the register file
    * the allocator can use ends: AGX3B's file ends at half 191, inside the
    * table's 512-thread step, so a program already at the top of the file
    * has no step left to grow into, and growing it only spills. */
   signed chained_step_cap = 0;
   signed m5_cs_ra_cap = 0;
   signed agx3_cs_step_ra_cap = 0;
   signed step_file_halves = AGX_ILP_M5_MAX_HALVES;
   if (shared_compute_loads) {
      const signed file_halves =
         is_agx3
            ? (signed)(dynamic ? load_budget
                               : agx_ilp_effective_register_budget(ctx))
            : AGX_ILP_M5_MAX_HALVES;
      step_file_halves =
         ctx->key->dev.emit_agx3d
            ? MIN2(file_halves,
                   g18_static_compute_cap + AGX_ILP_M5_OCCUPANCY_MARGIN)
            : file_halves;
      if (program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= file_halves) {
         chained_step_cap =
            MIN2((signed)agx_occupancy_for_register_count(
                    program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN).max_registers,
                 file_halves) -
            AGX_ILP_M5_OCCUPANCY_MARGIN;
         chained_step_cap = MIN2(chained_step_cap, g18_static_compute_cap);
      }
      const signed g18_occ_top =
         (g18_compute && program_peak >= 0)
            ? (signed)agx_occupancy_for_register_count(
                 MIN2(program_peak, step_file_halves))
                 .max_registers
            : step_file_halves;
      if ((m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d && dynamic &&
          program_ra_peak >= 0 && program_ra_peak + 4 <= file_halves) {
         const signed ra_step_top =
            MIN2((signed)agx_occupancy_for_register_count(program_ra_peak)
                    .max_registers,
                 file_halves);
         if (program_ra_peak + 4 <= ra_step_top)
            m5_cs_ra_cap = ra_step_top - 4;
      }
      agx3_cs_step_ra_cap = m5_cs_ra_cap;
      if (((m5_compute && (dynamic || g18_compute)) ||
           (agx3b_compute && dynamic)) &&
          program_ra_peak >= 0 &&
          step_file_halves > AGX_ILP_M5_OCCUPANCY_MARGIN) {
         const signed eff_ra_peak = MIN2(program_ra_peak, step_file_halves);
         signed ra_step_top =
            MIN2((signed)agx_occupancy_for_register_count(eff_ra_peak)
                    .max_registers,
                 step_file_halves);
         if (g18_compute)
            ra_step_top = MIN2(ra_step_top, g18_occ_top);
         const signed margin =
            (g18_compute || program_ra_peak > step_file_halves ||
             ra_step_top >= step_file_halves ||
             (dynamic && ra_step_top >= (signed)budget))
               ? AGX_ILP_M5_OCCUPANCY_MARGIN
               : 4;
         if (agx3_cs_step_ra_cap <= 0 && ra_step_top > margin)
            agx3_cs_step_ra_cap = ra_step_top - margin;
         else if (ra_step_top > margin &&
                  agx3_cs_step_ra_cap > ra_step_top - margin)
            agx3_cs_step_ra_cap = ra_step_top - margin;
      }
   }

   /* A compute loop that waits on many device loads every iteration may
    * grow its load windows into the occupancy step after the program's own,
    * as long as that step still holds one whole workgroup. */
   signed next_step_cap = 0;
   const signed next_step_max_halves =
      agx3b_compute ? AGX3B_NUM_REGS : AGX_ILP_M5_MAX_HALVES;
   if ((m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d && ctx->nir &&
       !ctx->nir->info.workgroup_size_variable &&
       program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN < next_step_max_halves) {
      const unsigned tpw = ctx->nir->info.workgroup_size[0] *
                           ctx->nir->info.workgroup_size[1] *
                           ctx->nir->info.workgroup_size[2];
      const struct agx_occupancy cur = agx_occupancy_for_register_count(
         program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN);
      if (cur.max_registers < (unsigned)next_step_max_halves) {
         const struct agx_occupancy next =
            agx_occupancy_for_register_count(cur.max_registers + 1);
         if (tpw && next.max_threads >= tpw) {
            next_step_cap =
               MIN2((signed)next.max_registers, next_step_max_halves) -
               AGX_ILP_M5_OCCUPANCY_MARGIN;
            if (dynamic)
               next_step_cap = MIN2(next_step_cap,
                                    (signed)budget - AGX_ILP_FS_SAMPLE_SLACK);
         }
      }
   }

   agx_foreach_block(ctx, block) {
      if (block->index >= nr_blocks)
         continue;
      const bool pf_loop_pure_load =
         pf_subpeak_only && in_loop[block->index] && agx3_pf_compute && dynamic &&
         !copy_mode[block->index] && ilp_block_samples(ctx, block) == 0 &&
         ilp_is_pure_noncoherent_load_block(block);
      if (pf_subpeak_only && in_loop[block->index] && !pf_loop_pure_load)
         continue;
      /* M5 compute: only the occupancy-capped sample-issue schedule. Other
       * stages and generations hoist compute device/local loads inside their
       * occupancy step, while pure-ALU compute loops still take ALU ILP
       * scheduling below. */
      const bool copy = copy_mode[block->index];
      const bool loop_samples = loop_sample_mode[block->index];
      /* Device and local loads too, in and outside loops: the pressure order
       * places each right before its first use, so the block waits for one
       * load at a time, as it would for samples. A copy block keeps its own
       * schedule. */
      const bool compute_loads = shared_compute_loads && !copy;
      unsigned device_loads = 0;
      const unsigned loads =
         compute_loads ? ilp_block_compute_loads(block, &device_loads) : 0;
      const unsigned samples = ilp_block_samples(ctx, block);
      if (agx3_gfx_dense_trial) {
         unsigned gfx_dev_loads = 0;
         if (!in_loop[block->index])
            ilp_block_compute_loads(block, &gfx_dev_loads);
         const bool dense_sample_blk = samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES;
         const bool dense_devload_blk =
            !dense_sample_blk &&
            (pf_subpeak_only || ctx->m5_hoist_window == 0) &&
            gfx_dev_loads >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
            !ilp_block_has_wait_pix_or_zs(block);
         if (!in_loop[block->index] &&
             (dense_sample_blk || dense_devload_blk) &&
             !ctx->any_interlock &&
             !ilp_block_has_wait_pix_before_sample(block) &&
             !ilp_block_has_discard_or_zs(block) &&
             !ilp_single_tile_blend(ctx, block) &&
             !ilp_block_writes_memory(block) &&
             !ilp_agx3b_tile_read_sfu_block(ctx, block)) {
            const uint8_t *dense_ra_sizes =
               frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
            const signed blk_peak =
               size16 ? ilp_block_peak(ctx, block, size16, memctx) : 0;
            const unsigned blk_sample_halves =
               dense_sample_blk ? ilp_block_sample_halves(ctx, block) : 0;
            /* In trial-gated dense recovery, use RA's exact cube register
             * budget (184h for plain cube, 112h for unreserved cube-array /
             * bias-min) so plain-cube shaders already at 184h can still batch
             * inside their tier while trial[0] keeps its conservative 160h cap. */
            const signed gfx_max =
               ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B
                  ? MIN2(AGX_ILP_AGX3B_MAX_HALVES, file_budget)
                  : file_budget;
            const bool skip_above_cap =
               agx3b_frag_dense_subpeak || m5_frag_dense_subpeak;
            ilp_schedule_agx3_frag_dense_sample_block(
               ctx, block, memctx, native_uniforms, alu_latency, blk_peak,
               samples, blk_sample_halves, gfx_dev_loads, dense_ra_sizes,
               gfx_max, file_budget, skip_above_cap, &dag_state);
            continue;
         }
         if (pf_subpeak_only)
            continue;
      }
      const bool pure_load_block =
         ((!pf_subpeak_only && agx3b_compute && dynamic) ||
          (m5_compute && (dynamic || g18_compute))) &&
         !copy && samples == 0 && device_loads >= 2 &&
         ilp_is_pure_noncoherent_load_block(block);
      if (pure_load_block && ctx->out)
         ctx->out->has_pure_load_block = true;
      if (pure_load_block && ctx->m5_load_width_budget > 0 && ra_size16) {
         const signed orig_ra =
            ilp_block_ra_demand(ctx, block, ra_size16, memctx);
         const signed eff_load_budget =
            dynamic ? (signed)load_budget : step_file_halves;
         const signed target_cap =
            ctx->occupancy_remat_cap > 0
               ? (signed)ctx->occupancy_remat_cap
               : (ctx->m5_load_width_target > 0
                     ? (signed)ctx->m5_load_width_target
                     : (agx3_cs_step_ra_cap > 0
                           ? agx3_cs_step_ra_cap
                           : (eff_load_budget > 4 ? eff_load_budget - 4 : 0)));
         const unsigned eff_wb = ctx->m5_load_width_budget;
         const signed w_slack =
            (target_cap > 0 && orig_ra <= target_cap)
               ? MIN2(target_cap - orig_ra, (signed)eff_wb)
               : 0;
         const signed w_cap =
            (target_cap > 0 && orig_ra <= target_cap) ? target_cap : 0;
         const bool chained =
            ctx->key->has_scratch &&
            (!ctx->nir || !ctx->nir->info.internal) &&
            ilp_block_has_chained_loads(ctx, block, memctx, false);
         bool scheduled = false;
         for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
            scheduled = ilp_schedule_block_with_width(
               ctx, block, memctx, native_uniforms, alu_latency,
               16 * alu_latency, w_slack, w_cap, ra_size16, false, true,
               AGX_ILP_FS_SAMPLE_HALVES, eff_wb, false, true,
               true, false, false, pass == 0, chained, false, false, true,
               false, eff_wb, false, false, &dag_state);
         }
         block->no_hoist_loads = true;
         continue;
      }
      const bool agx3_cs_subpeak_small =
         ((m5_compute && (dynamic || g18_compute)) ||
          (agx3b_compute && dynamic)) &&
         agx3_cs_step_ra_cap > 0;

      /* One sample and one buffer read in the fog shader fall below both
       * batching thresholds. Fill their latency with independent arithmetic
       * using the dependency scheduler, without a sample hoist window.
       * Allow four more scalar values locally within the occupancy step.
       */
      if (samples == 1 && device_loads == 1 && loads == 1 &&
          agx3_cs_subpeak_small && !in_loop[block->index] && !ctx->ra_budget_cut &&
          ra_size16 && agx_shader_profile(ctx->nir)->kind == AGX_PROFILE_FOG &&
          ilp_schedule_block(
             ctx, block, memctx, native_uniforms, alu_latency, 16 * alu_latency,
             8, agx3_cs_step_ra_cap, ra_size16, false, true, 0, 0, false, false,
             false, false, false, false, false, false, false, true, false,
             &dag_state))
         continue;

      const bool small_loop_loads =
         compute_loads && in_loop[block->index] &&
         loads >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
         samples + loads < AGX_ILP_FS_MIN_SAMPLES &&
         (device_load_cap > 0 ||
          (agx3_cs_subpeak_small && !ctx->key->dev.emit_agx3d)) &&
         (!ctx->nir || !ctx->nir->info.cs.has_cooperative_matrix);
      const bool agx3_subpeak_nonloop_loads =
         compute_loads && !in_loop[block->index] && agx3_cs_subpeak_small &&
         !ctx->ra_budget_cut && device_loads >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
         samples + loads < AGX_ILP_FS_MIN_SAMPLES &&
         (!ctx->nir || !ctx->nir->info.cs.has_cooperative_matrix);
      const bool agx3_small_compute_samples =
         (m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d && dynamic &&
         !copy && !ctx->ra_budget_cut &&
         samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
         samples < AGX_ILP_FS_MIN_SAMPLES;
      const bool agx3b_dense_block =
         (agx3b_compute || g18_compute) && m5_dense_sample_trial &&
         !in_loop[block->index] && !copy &&
         samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES;
      const bool agx3b_pf_subpeak_block =
         pf_subpeak_only && agx3_pf_compute &&
         (!in_loop[block->index] || pf_loop_pure_load) && !copy &&
         (samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES ||
          device_loads >= AGX_ILP_M5_LOOP_MIN_SAMPLES);
      const bool take_compute_hoist =
         (m5_compute || copy || loop_samples || agx3b_dense_block ||
          agx3b_pf_subpeak_block) ||
         agx3_small_compute_samples ||
         (dynamic && shared_compute_loads &&
          samples >= AGX_ILP_FS_MIN_SAMPLES) ||
         (compute_loads && (!in_loop[block->index] || loads) &&
          (samples + loads >= AGX_ILP_FS_MIN_SAMPLES || small_loop_loads ||
           agx3_subpeak_nonloop_loads));
      const bool g18_compute_sample_loop =
         ctx->key->dev.emit_agx3d && m5_compute && !copy &&
         in_loop[block->index] && !loads &&
         samples >= AGX_ILP_FS_MIN_SAMPLES;
      if (take_compute_hoist) {
         if ((!in_loop[block->index] || copy || loop_samples || loads ||
              g18_compute_sample_loop ||
              (dynamic && samples >= AGX_ILP_FS_MIN_SAMPLES) ||
              agx3_small_compute_samples || agx3b_dense_block ||
              agx3b_pf_subpeak_block) &&
             (samples + loads >=
                 (loop_samples ? AGX_ILP_M5_LOOP_MIN_SAMPLES
                               : AGX_ILP_FS_MIN_SAMPLES) ||
              small_loop_loads || agx3_subpeak_nonloop_loads ||
              agx3_small_compute_samples || agx3b_dense_block ||
              agx3b_pf_subpeak_block)) {
            const signed peak = ilp_block_peak(ctx, block, size16, memctx);
            const unsigned sample_halves =
               (dynamic || loop_samples || g18_compute_sample_loop ||
                m5_dense_sample_trial)
                  ? ilp_block_sample_halves(ctx, block)
                  : 0;
            signed growth = dynamic
               ? ilp_dynamic_growth(program_peak, peak, budget,
                                    MIN2(sample_halves, AGX_ILP_FS_SAMPLE_HALVES) +
                                       AGX_ILP_FS_SAMPLE_SLACK)
               : MAX2(occupancy_cap - peak, 0);
            if (g18_compute_sample_loop) {
               if (compute_file_budget <= 0)
                  compute_file_budget = (signed)agx3_register_budget(ctx);
               const unsigned g18_budget = (unsigned)compute_file_budget;
               const signed dyn_g = ilp_dynamic_growth(
                  program_peak, peak, g18_budget,
                  MIN2(sample_halves, AGX_ILP_FS_SAMPLE_HALVES) +
                     AGX_ILP_FS_SAMPLE_SLACK);
               const unsigned vec4_halves = 4 * agx_size_align_16(AGX_SIZE_32);
               growth = MIN2(dyn_g,
                             (signed)(AGX_ILP_FS_HOIST_SAMPLES * vec4_halves));
            }
            /* A loop block's samples otherwise complete one after another
             * on every iteration. Let the block hold all of its sample
             * results in flight, plus the fragment sample-issue slack for
             * their operands, even past the occupancy bucket (the
             * robustness2 3D vertex loop's last block: two vec4 results,
             * 21 halves of growth). */
            if (loop_samples && !dynamic)
               growth = MAX2(growth, sample_halves + AGX_ILP_FS_SAMPLE_SLACK);
            /* Compute loops already carry values across iterations. Bound
             * extra live state to the results of one window of vec4 samples.
             * The copy schedule has its own window and immediate consumers. */
            if (dynamic && !copy && in_loop[block->index] &&
                ctx->stage == MESA_SHADER_COMPUTE) {
               const unsigned vec4_halves = 4 * agx_size_align_16(AGX_SIZE_32);
               growth = MIN2(growth,
                  (signed)(AGX_ILP_FS_HOIST_SAMPLES * vec4_halves));
            }

            const bool g18_subpeak_load_enter =
               g18_compute && !in_loop[block->index] && load_cap == 0 &&
               program_peak <= step_file_halves && !ctx->ra_budget_cut &&
               device_loads >= 2 && ra_size16 && agx3_cs_step_ra_cap > 0 &&
               (agx3_subpeak_nonloop_loads ||
                samples < AGX_ILP_FS_MIN_SAMPLES);
            /* G18G compute skips dynamic caching, so cooperative-matrix loops
             * sitting within AGX_ILP_M5_LOAD_HEADROOM of an occupancy step get
             * load_cap == 0 and would bypass load/matmad scheduling. When
             * enough headroom exists in the current step (or one matmad16
             * alignment group below the next step, strictly below the 256-half
             * spill ceiling), schedule the loop under that RA cap; loops
             * without headroom stay on the fallback path untouched. */
            const bool g18_direct_matmad_stores =
               g18_compute && in_loop[block->index] && loads &&
               g18_block_has_direct_matmad_local_stores(
                  ctx, block, memctx, &g18_direct_defs, true);
            const bool g18_raw_direct_matmad_stores =
               g18_direct_matmad_stores &&
               g18_block_has_direct_matmad_local_stores(
                  ctx, block, memctx, &g18_direct_defs, false);
            if (g18_raw_direct_matmad_stores)
               g18_hoist_trailing_matmad_barrier(block);
            signed g18_matmad_ra_cap = 0;
            signed g18_matmad_ra_peak = 0;
            signed g18_devload_ra_cap = 0;
            signed g18_devload_ra_peak = 0;
            if (g18_compute && in_loop[block->index] && loads &&
                load_cap == 0 && !ctx->ra_budget_cut && ra_size16 &&
                device_loads >= 2 && !g18_direct_matmad_stores) {
               bool has_matmad = false;
               agx_foreach_instr_in_block(block, I) {
                  if (I->op == AGX_OPCODE_MATMAD16_AGX3 ||
                      I->op == AGX_OPCODE_MATMAD8_AGX3) {
                     has_matmad = true;
                     break;
                  }
               }
               if (has_matmad) {
                  g18_matmad_ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  if (g18_matmad_ra_peak > 128 &&
                      g18_matmad_ra_peak < AGX_ILP_M5_MAX_HALVES - 16) {
                     /* Use the shader's occupancy tier when another block
                      * (e.g., a loop-versioned fallback path) already puts
                      * the program in a higher tier than this matmad loop,
                      * capped to one step above program_peak so borderline
                      * RA-aligned peaks do not jump an extra tier. */
                     const signed prog_tier_peak =
                        program_ra_peak > 0
                           ? MIN2(program_ra_peak,
                                  (signed)agx_occupancy_for_register_count(
                                     MIN2(MAX2(program_peak, 0) + 16, 256))
                                     .max_registers)
                           : program_peak;
                     const signed cur_top =
                        (signed)agx_occupancy_for_register_count(
                           MIN2(MAX2(g18_matmad_ra_peak, prog_tier_peak), 256))
                           .max_registers;
                     const signed next_top =
                        (signed)agx_occupancy_for_register_count(
                           MIN2(g18_matmad_ra_peak + 16, 256)).max_registers;
                     signed cap = cur_top < AGX_ILP_M5_MAX_HALVES
                        ? MIN2(cur_top - 4, g18_static_compute_cap)
                        : 0;
                     if (cap < g18_matmad_ra_peak + 8 &&
                         next_top < AGX_ILP_M5_MAX_HALVES)
                        cap = MIN2(next_top - 16, g18_static_compute_cap);
                     if (cap >= g18_matmad_ra_peak + 8)
                        g18_matmad_ra_cap = cap;
                  }
               } else if (ctx->occupancy_remat_cap == 0 && samples == 0 &&
                          device_loads >= 8 && program_peak >= 0 &&
                          program_peak <= 112 && ctx->nir &&
                          !ctx->nir->info.workgroup_size_variable) {
                  /* High-occupancy G18G pure device-load loops sitting near
                   * their occupancy ceiling get load_cap == 0 and serialize
                   * every load one-by-one. When the loop's device loads are
                   * genuinely serialized (< 1/4 overlapping before first use),
                   * allow growth up to the 128-half (832-thread) tier so the
                   * ILP scheduler can overlap multi-load waves without
                   * disturbing loops that already pair loads at 1024 threads. */
                  const unsigned tpw = ctx->nir->info.workgroup_size[0] *
                                       ctx->nir->info.workgroup_size[1] *
                                       ctx->nir->info.workgroup_size[2];
                  const unsigned tier128_threads =
                     agx_occupancy_for_register_count(128).max_threads;
                  g18_devload_ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  if (tpw > 0 && tpw <= tier128_threads &&
                      g18_devload_ra_peak <= 104) {
                     const signed cap =
                        MIN2(128 - AGX_ILP_M5_OCCUPANCY_MARGIN,
                             g18_static_compute_cap);
                     if (cap >= g18_devload_ra_peak + 16 &&
                         ilp_block_device_load_overlaps(ctx, block, memctx) *
                            4u < device_loads)
                        g18_devload_ra_cap = cap;
                  }
               }
            }
            const bool g18_matmad_loop = g18_matmad_ra_cap > 0;
            const bool g18_devload_loop = g18_devload_ra_cap > 0;
            if (loads && !g18_direct_matmad_stores &&
                (dynamic || load_cap > 0 || g18_subpeak_load_enter ||
                 g18_matmad_loop || g18_devload_loop)) {
               /* Prefer to hoist a bounded window of loads ahead of the oldest
                * one no instruction has read yet, whichever first fits the
                * register budget. This ranks candidates; register
                * pressure and scoreboard waits remain what keeps the schedule
                * safe. Wider windows for indirect chains and AGX3B device
                * loads must fit inside the program's current occupancy step. */
               static const unsigned flat_windows[] = {12, 8, 6, 4, 2, 1};
               static const unsigned chained_windows[] = {12, 8, 4, 2, 1};
               static const unsigned m5_chained_windows[] = {
                  12, 8, 6, 4, 3, 2, 1,
               };
               const bool m5_load_loop =
                  m5_compute &&
                  in_loop[block->index] && device_loads > 4;
               const bool agx3b_load_loop =
                  agx3b_compute && in_loop[block->index] && device_loads > 4;
               const bool chained_loads_only =
                  ctx->key->has_scratch &&
                  (!ctx->nir || !ctx->nir->info.internal) &&
                  ilp_block_has_chained_loads(ctx, block, memctx, false);
               const bool m5_cs_sample_chained =
                  !chained_loads_only && dynamic &&
                  ((m5_compute && !ctx->key->dev.emit_agx3d && !m5_load_loop) ||
                   (agx3b_compute && !agx3b_load_loop)) &&
                  device_loads > 0 && samples > 0 && ctx->key->has_scratch &&
                  (!ctx->nir || !ctx->nir->info.internal) &&
                  ilp_block_has_chained_loads(ctx, block, memctx, true);
               const bool chained = chained_loads_only || m5_cs_sample_chained;
               const bool use_m5_chained =
                  chained &&
                  ((m5_compute &&
                    (dynamic || (g18_compute && !in_loop[block->index]))) ||
                   (agx3b_compute && dynamic));
               const unsigned *windows =
                  use_m5_chained ? m5_chained_windows
                                 : (chained ? chained_windows : flat_windows);
               const unsigned nwindows =
                  use_m5_chained
                     ? ARRAY_SIZE(m5_chained_windows)
                     : (chained ? ARRAY_SIZE(chained_windows)
                                : ARRAY_SIZE(flat_windows));
               /* Allow room for the load window's operands and results. On
                * AGX3B compute, keep dynamic load-hoist growth inside the
                * shader's current occupancy step (chained_step_cap) only when
                * at least AGX_ILP_M5_LOAD_HEADROOM halves remain in the step,
                * so low-headroom blocks keep multi-load windows instead of
                * serializing memory waits. */
               const signed dyn_growth = dynamic
                  ? ilp_dynamic_growth(program_peak, peak, load_budget,
                                       AGX_ILP_FS_SAMPLE_HALVES)
                  : MAX2(load_cap - peak, 0);
               const bool m5_cs_step_clamp =
                  dynamic && m5_compute && !ctx->key->dev.emit_agx3d &&
                  !m5_load_loop &&
                  (chained_step_cap - peak >= AGX_ILP_M5_LOAD_HEADROOM ||
                   (!in_loop[block->index] && m5_cs_ra_cap > 0 && ra_size16));
               const signed shmem_cap =
                  (agx3b_load_loop &&
                   ctx->nir && ctx->nir->info.cs.has_cooperative_matrix)
                     ? MAX2(0, MIN2((signed)load_budget -
                                       AGX_ILP_M5_OCCUPANCY_MARGIN,
                                    ilp_agx3b_shmem_free_cap(ctx)))
                     : 0;
               const bool agx3b_coop_load_loop =
                  shmem_cap > device_load_cap && shmem_cap > peak;
               const signed loop_load_cap =
                  agx3b_coop_load_loop ? shmem_cap
                  : ((m5_load_loop || agx3b_load_loop)
                        ? MAX2(device_load_cap, next_step_cap)
                        : device_load_cap);
               signed cs_hard_cap = 0;
               const uint8_t *cs_cap_sizes = NULL;
               bool cs_strict_ra = false;
               const signed cs_ra_peak =
                  g18_matmad_loop
                     ? g18_matmad_ra_peak
                     : (((((m5_compute || agx3b_compute) &&
                          !ctx->key->dev.emit_agx3d && dynamic) ||
                         g18_subpeak_load_enter) &&
                        ra_size16)
                           ? ilp_block_ra_demand(ctx, block, ra_size16, memctx)
                           : 0);
               bool block_has_matmad = false;
               if ((m5_compute || agx3b_compute) && in_loop[block->index]) {
                  agx_foreach_instr_in_block(block, I) {
                     if (I->op == AGX_OPCODE_MATMAD16_AGX3 ||
                         I->op == AGX_OPCODE_MATMAD8_AGX3) {
                        block_has_matmad = true;
                        break;
                     }
                  }
               }
               const bool agx3_loop_zero_growth =
                  (m5_compute || agx3b_compute) && !ctx->key->dev.emit_agx3d &&
                  dynamic && !ctx->ra_budget_cut && in_loop[block->index] &&
                  load_budget >= budget && !block_has_matmad;
               const bool agx3_subpeak_load_mode =
                  ((m5_compute && (dynamic || g18_subpeak_load_enter)) ||
                   (agx3b_compute && dynamic &&
                    program_peak <= (signed)load_budget)) &&
                  !ctx->ra_budget_cut &&
                  !block_has_matmad && !agx3b_coop_load_loop &&
                  device_loads >= 2 &&
                  !(agx3_loop_zero_growth && (m5_load_loop || agx3b_load_loop)) &&
                  ra_size16 && agx3_cs_step_ra_cap > cs_ra_peak &&
                  (dyn_growth <= 0 ||
                   (small_loop_loads && device_load_cap == 0) ||
                   agx3_subpeak_nonloop_loads);
               /* Pure threadgroup local_load blocks on AGX3B have low on-chip
                * latency and do not justify dropping an occupancy tier when
                * step headroom is tight; keep them inside the current
                * occupancy step ceiling. */
               const bool agx3b_local_only =
                  dynamic && agx3b_compute && !agx3b_coop_load_loop &&
                  device_loads == 0 && samples == 0;
               const signed load_growth =
                  agx3b_coop_load_loop
                     ? MAX2(loop_load_cap - peak, 0)
                     : (agx3_subpeak_load_mode
                           ? MIN2(agx3_cs_step_ra_cap - cs_ra_peak,
                                  AGX_ILP_FS_SAMPLE_HALVES)
                           : (agx3b_local_only
                                 ? MIN2(dyn_growth,
                                        MAX2(chained_step_cap - peak, 0))
                                 : ((dynamic &&
                                     (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B ||
                                      (m5_compute && !ctx->key->dev.emit_agx3d && !m5_load_loop)) &&
                                     chained_step_cap - peak >= AGX_ILP_M5_LOAD_HEADROOM)
                                       ? MIN2(dyn_growth, chained_step_cap - peak)
                                       : dyn_growth)));
               const bool agx3b_cs_step_clamp =
                  dynamic && agx3b_compute &&
                  !agx3b_coop_load_loop &&
                  (agx3b_local_only ||
                   chained_step_cap - peak >= AGX_ILP_M5_LOAD_HEADROOM ||
                   (!in_loop[block->index] && m5_cs_ra_cap > 0 && ra_size16));
               if (agx3_subpeak_load_mode) {
                  cs_hard_cap = agx3_cs_step_ra_cap;
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               } else if ((m5_cs_step_clamp || agx3b_cs_step_clamp) &&
                          m5_cs_ra_cap > 0 && m5_cs_ra_cap >= cs_ra_peak &&
                          ra_size16) {
                  cs_hard_cap = m5_cs_ra_cap;
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               } else if (agx3b_local_only && ra_size16) {
                  /* A program that will spill peaks past the file */
                  const signed step_top = MIN2(
                     (signed)agx_occupancy_for_register_count(
                        MIN2(MAX2(program_ra_peak, cs_ra_peak), AGX_NUM_REGS))
                        .max_registers,
                     (signed)load_budget);
                  cs_hard_cap = MAX2(step_top - 4, cs_ra_peak);
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               }
               /* On M5 cooperative-matrix compute loops, cap ILP growth to one
                * matmad16 alignment group (16 halves) below the next occupancy
                * tier ceiling when enough headroom exists (>= 12 halves) and
                * bound the in-flight load window to 2 (one A/B operand pair)
                * so loads stagger in waves and independent matmad pairs keep
                * enough register headroom to interleave without overflowing RA
                * into a lower occupancy tier.
                */
               signed m5_matmad_ra_cap = 0;
               if (m5_compute && !ctx->key->dev.emit_agx3d &&
                   block_has_matmad && in_loop[block->index] &&
                   !ctx->ra_budget_cut && ra_size16 && cs_ra_peak > 128 &&
                   device_loads >= 6 && device_loads <= 12) {
                  const signed tier_top =
                     (signed)agx_occupancy_for_register_count(
                        MIN2(cs_ra_peak + 16, 256)).max_registers;
                  const signed cap = tier_top - 16;
                  if (cap >= cs_ra_peak + 12) {
                     m5_matmad_ra_cap = cap;
                     cs_hard_cap = cap;
                     cs_cap_sizes = ra_size16;
                     cs_strict_ra = true;
                  }
               } else if (g18_matmad_loop) {
                  m5_matmad_ra_cap = g18_matmad_ra_cap;
                  cs_hard_cap = g18_matmad_ra_cap;
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               } else if (g18_devload_loop) {
                  cs_hard_cap = g18_devload_ra_cap;
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               }
               const bool wide_flat =
                  !agx3_subpeak_load_mode &&
                  ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                    device_loads == loads && loads > 4 &&
                    device_load_cap > peak) ||
                   agx3b_coop_load_loop ||
                   ((m5_load_loop || agx3b_load_loop) && loop_load_cap > peak));
               const signed step_cap =
                  agx3_subpeak_load_mode
                     ? agx3_cs_step_ra_cap
                     : (m5_cs_sample_chained
                           ? MAX2(chained_step_cap, loop_load_cap)
                           : (small_loop_loads || !chained ? loop_load_cap
                                                           : chained_step_cap));
               /* Each window first tries interleaving independent ALU chains
                * while loads are in flight, then the source order. Keep
                * zero-growth load/ALU interleaving active inside full-budget
                * AGX3B/AGX3C non-matmad compute loops while enforcing modeled
                * RA demand (`cs_strict_ra`) so vector rounding cannot grow
                * allocator pressure. */
               bool scheduled = false;
               if (dynamic && !agx3b_coop_load_loop &&
                   !agx3_loop_zero_growth &&
                   ((m5_compute && !ctx->key->dev.emit_agx3d &&
                     load_budget < budget) ||
                    (agx3_pf_compute && pf_subpeak_only)) &&
                   !ctx->ra_budget_cut && !in_loop[block->index] &&
                   samples >= AGX_ILP_FS_MIN_SAMPLES && device_loads >= 2 &&
                   ctx->key->has_scratch &&
                   (!ctx->nir || !ctx->nir->info.internal) &&
                   ilp_block_has_chained_loads(ctx, block, memctx, true)) {
                  /* On sampled-cap-limited M5 compute shaders (and AGX3B
                   * compute under PRESSURE_FIRST), allow low-pressure non-loop
                   * blocks with bindless device_load -> texture_load/sample
                   * chains (such as pre-loop G-buffer fetches) to batch
                   * strictly below the occupancy ceiling with vec4-aware RA
                   * sizing so peak occupancy and spill counts stay unchanged. */
                  const uint8_t *chain_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  signed subpeak_cap =
                     (signed)load_budget - AGX_ILP_M5_OCCUPANCY_MARGIN;
                  if (agx3_pf_compute && ctx->occupancy_remat_cap > 4)
                     subpeak_cap =
                        MIN2(subpeak_cap, (signed)ctx->occupancy_remat_cap - 4);
                  if (chained_step_cap > 0)
                     subpeak_cap = MIN2(subpeak_cap, chained_step_cap);
                  if (m5_cs_ra_cap > 4)
                     subpeak_cap = MIN2(subpeak_cap, m5_cs_ra_cap - 4);
                  else if (m5_cs_ra_cap == 0 && program_ra_peak > 0)
                     subpeak_cap = MIN2(subpeak_cap, program_ra_peak);
                  if (subpeak_cap > 0 && chain_sizes) {
                     const signed chain_ra_peak =
                        ilp_block_ra_demand(ctx, block, chain_sizes, memctx);
                     const signed chain_growth = MIN2(
                        MAX2(subpeak_cap - peak, 0),
                        MAX2(subpeak_cap - chain_ra_peak, 0));
                     if (chain_growth >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                        static const unsigned subpeak_windows[] = {12, 8, 6, 4};
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(subpeak_windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, chain_growth, subpeak_cap,
                              chain_sizes, false, true,
                              AGX_ILP_FS_SAMPLE_HALVES, subpeak_windows[w],
                              false, true, true, false, false, true, true,
                              false, false, true, false, &dag_state);
                        }
                     }
                  }
               }
               if (pf_subpeak_only && !scheduled && m5_dense_sample_trial &&
                   !in_loop[block->index] && !copy &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES && ra_size16) {
                  const uint8_t *dense_ra_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  scheduled = ilp_schedule_m5_dense_sample_block(
                     ctx, block, memctx, native_uniforms, alu_latency, peak,
                     sample_halves, loads, dense_ra_sizes,
                     &compute_file_budget, &dag_state);
               }
               if (pf_subpeak_only && agx3_pf_compute && !scheduled &&
                   (!in_loop[block->index] || pf_loop_pure_load) &&
                   !ctx->ra_budget_cut && ra_size16) {
                  const uint8_t *chain_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  signed subpeak_cap =
                     (signed)load_budget - AGX_ILP_M5_OCCUPANCY_MARGIN;
                  if (ctx->occupancy_remat_cap > 4)
                     subpeak_cap =
                        MIN2(subpeak_cap, (signed)ctx->occupancy_remat_cap - 4);
                  if (chained_step_cap > 0)
                     subpeak_cap = MIN2(subpeak_cap, chained_step_cap);
                  if (m5_cs_ra_cap > 4)
                     subpeak_cap = MIN2(subpeak_cap, m5_cs_ra_cap - 4);
                  else if (m5_cs_ra_cap == 0 && program_ra_peak > 0)
                     subpeak_cap = MIN2(subpeak_cap, program_ra_peak);
                  if (subpeak_cap > 0) {
                     const signed block_ra =
                        ilp_block_ra_demand(ctx, block, chain_sizes, memctx);
                     const signed pf_growth = MIN2(
                        MAX2(subpeak_cap - peak, 0),
                        MAX2(subpeak_cap - block_ra, 0));
                     if (pf_growth > 0 && device_loads >= 2) {
                        static const unsigned pf_load_windows[] = {4, 3, 2};
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(pf_load_windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency,
                              MIN2(pf_growth, AGX_ILP_FS_SAMPLE_HALVES),
                              subpeak_cap, chain_sizes, false, true,
                              AGX_ILP_FS_SAMPLE_HALVES, pf_load_windows[w],
                              false, true, true, false, false, true, chained,
                              false, false, true, false, &dag_state);
                        }
                     }
                     if (pf_growth > 0 && !scheduled &&
                         samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) {
                        static const unsigned sample_windows[] = {
                           AGX_ILP_FS_HOIST_SAMPLES, 4, 3, 2,
                        };
                        const signed s_growth = MIN2(
                           pf_growth,
                           (signed)(MIN2(sample_halves,
                                         AGX_ILP_FS_SAMPLE_HALVES) +
                                    AGX_ILP_FS_SAMPLE_SLACK));
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(sample_windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, s_growth, subpeak_cap,
                              chain_sizes, false, true,
                              AGX_ILP_FS_SAMPLE_HALVES, sample_windows[w],
                              false, false, true, false, false, false, false,
                              false, false, true, false, &dag_state);
                        }
                     }
                  }
               }
               if (pf_subpeak_only) {
                  if (!scheduled && m5_dense_sample_trial &&
                      !in_loop[block->index] && !copy &&
                      samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES && ra_size16) {
                     const uint8_t *dense_ra_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                     ilp_schedule_m5_dense_sample_block(
                        ctx, block, memctx, native_uniforms, alu_latency, peak,
                        sample_halves, loads, dense_ra_sizes,
                        &compute_file_budget, &dag_state);
                  }
                  continue;
               }
               const bool agx3_small_sample_only_entry =
                  agx3_small_compute_samples &&
                  samples + loads < AGX_ILP_FS_MIN_SAMPLES &&
                  !small_loop_loads && !agx3_subpeak_nonloop_loads;
               const bool skip_load_windows =
                  agx3_small_sample_only_entry ||
                  (agx3_subpeak_nonloop_loads && !agx3_subpeak_load_mode) ||
                  (g18_subpeak_load_enter && !agx3_subpeak_load_mode) ||
                  (dynamic && dyn_growth <= 0 &&
                   !agx3b_coop_load_loop && !agx3_loop_zero_growth &&
                   !agx3_subpeak_load_mode);
               if (agx3_loop_zero_growth && dynamic &&
                   dyn_growth <= 0 && !agx3_subpeak_load_mode &&
                   !cs_strict_ra && ra_size16) {
                  cs_cap_sizes = ra_size16;
                  cs_strict_ra = true;
               }
               signed g18_wide_ra_cap = 0;
               signed g18_block_ra_peak = 0;
               if (m5_load_loop && ctx->key->dev.emit_agx3d && ra_size16 &&
                   program_peak >= 0 && program_ra_peak >= 0 &&
                   device_load_cap > 0) {
                  g18_block_ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  const signed eff_ra_peak =
                     MAX2(program_ra_peak, g18_block_ra_peak);
                  if (program_peak <= AGX_ILP_AGX3B_MAX_HALVES &&
                      eff_ra_peak <= AGX_ILP_AGX3B_MAX_HALVES) {
                     const signed occ_step_top =
                        (signed)agx_occupancy_for_register_count(program_peak)
                           .max_registers;
                     const signed ra_step_top =
                        (signed)agx_occupancy_for_register_count(eff_ra_peak)
                           .max_registers;
                     if (!sampled_cap_ready) {
                        sampled_cap_level_cached = ctx->sampled_cap_level;
                        sampled_cap_cached = agx_sampled_compute_cap_for_ctx(
                           ctx, &sampled_cap_level_cached);
                        sampled_cap_ready = true;
                     }
                     const unsigned g18_sampled_cap = sampled_cap_cached;
                     signed step_top = MIN2(occ_step_top, ra_step_top);
                     if (g18_sampled_cap > 0)
                        step_top = MIN2(step_top, (signed)g18_sampled_cap);
                     if (eff_ra_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= step_top) {
                        g18_wide_ra_cap =
                           MIN2(step_top - AGX_ILP_M5_OCCUPANCY_MARGIN,
                                MIN2(device_load_cap, g18_static_compute_cap));
                     }
                  }
               }
               const bool sample_dominant_flat =
                  dynamic && (m5_compute || agx3b_compute) &&
                  !ctx->key->dev.emit_agx3d && !chained &&
                  samples >= AGX_ILP_FS_MIN_SAMPLES &&
                  samples >= loads * 4u && cs_strict_ra &&
                  cs_hard_cap > peak;
               for (unsigned w = 0;
                    w < nwindows && !scheduled && !skip_load_windows; ++w) {
                  if (windows[w] <= 1)
                     continue;
                  if (agx3_subpeak_load_mode && windows[w] > 4)
                     continue;
                  if (m5_matmad_ra_cap > 0 && windows[w] > 2)
                     continue;
                  if (!chained && !sample_dominant_flat &&
                      ((windows[w] > 8 && !agx3b_coop_load_loop) ||
                       (windows[w] > 4 && !wide_flat)))
                     continue;

                  const bool g18_wide =
                     m5_load_loop && ctx->key->dev.emit_agx3d && windows[w] > 4;
                  if (g18_wide && g18_wide_ra_cap <= g18_block_ra_peak)
                     continue;

                  const bool occ_cap = windows[w] > 4 || small_loop_loads;
                  signed w_growth =
                     occ_cap ? MIN2(load_growth, MAX2(step_cap - peak, 0))
                             : load_growth;
                  if (g18_wide) {
                     w_growth = MIN2(
                        w_growth, MAX2(g18_wide_ra_cap - g18_block_ra_peak, 0));
                  }
                  if (m5_matmad_ra_cap > 0) {
                     w_growth = g18_matmad_loop
                        ? MAX2(m5_matmad_ra_cap - peak, 0)
                        : MIN2(w_growth, MAX2(m5_matmad_ra_cap - peak, 0));
                  } else if (g18_devload_loop) {
                     w_growth = MAX2(g18_devload_ra_cap - g18_devload_ra_peak, 0);
                  }
                  if (occ_cap && w_growth <= 0)
                     continue;
                  const signed w_hard_cap =
                     g18_wide ? g18_wide_ra_cap : cs_hard_cap;
                  const uint8_t *w_cap_sizes =
                     g18_wide ? ra_size16 : cs_cap_sizes;
                  const bool w_strict_ra = g18_wide ? true : cs_strict_ra;
                  for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, w_growth, w_hard_cap, w_cap_sizes,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES, windows[w],
                        false, true, true, false, false, pass == 0, chained,
                        false, false, w_strict_ra, false, &dag_state);
                  }
               }
               if (scheduled && m5_matmad_ra_cap > 12) {
                  if (!ctx->m5_hoist_ra_cap)
                     ctx->m5_hoist_ra_cap = (unsigned)(m5_matmad_ra_cap - 12);
                  if (ctx->out)
                     ctx->out->m5_matmad_ilp_capped = true;
               }
               if (!scheduled && m5_dense_sample_trial &&
                   !in_loop[block->index] && !copy &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES && ra_size16) {
                  const uint8_t *dense_ra_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  scheduled = ilp_schedule_m5_dense_sample_block(
                     ctx, block, memctx, native_uniforms, alu_latency, peak,
                     sample_halves, loads, dense_ra_sizes,
                     &compute_file_budget, &dag_state);
               }
               if (!scheduled && !copy &&
                   ((m5_compute && (dynamic || g18_compute)) ||
                    (agx3b_compute && dynamic)) &&
                   !ctx->ra_budget_cut &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
                   agx3_cs_step_ra_cap > 0 && ra_size16) {
                  /* When hoisting device/local loads alongside samples cannot
                   * fit an overlapping window, fall back to a bounded
                   * sample-only window ladder strictly inside the compute
                   * step cap so multi-sample blocks still overlap textures. */
                  const signed ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  signed sample_growth =
                     agx3_cs_step_ra_cap > ra_peak
                        ? MIN2(agx3_cs_step_ra_cap - ra_peak,
                               (signed)(MIN2(sample_halves,
                                             AGX_ILP_FS_SAMPLE_HALVES) +
                                        AGX_ILP_FS_SAMPLE_SLACK))
                        : 0;
                  if (in_loop[block->index]) {
                     const unsigned vec4_halves =
                        4 * agx_size_align_16(AGX_SIZE_32);
                     sample_growth = MIN2(
                        sample_growth,
                        (signed)(AGX_ILP_FS_HOIST_SAMPLES * vec4_halves));
                  }
                  if (sample_growth > 0) {
                     static const unsigned sample_windows[] = {
                        AGX_ILP_FS_HOIST_SAMPLES, 4, 3, 2,
                     };
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(sample_windows) && !scheduled; ++w) {
                        /* Keep G18G in-flight sample coords inside the 64-half
                         * direct sample bank. */
                        if (g18_compute && sample_windows[w] > 4)
                           continue;
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, sample_growth, agx3_cs_step_ra_cap,
                           ra_size16, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                           sample_windows[w], false, false, true, false, false,
                           false, false, false, false, true, false, &dag_state);
                     }
                  }
               }
               if (!scheduled && !skip_load_windows &&
                   !agx3_subpeak_nonloop_loads) {
                  const signed w_growth =
                     small_loop_loads
                        ? MIN2(load_growth, MAX2(step_cap - peak, 0))
                        : load_growth;
                  if (!small_loop_loads || w_growth > 0) {
                     for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, w_growth, cs_hard_cap,
                           cs_cap_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                           1, false, true, true, false, false, pass == 0,
                           chained, false, false, cs_strict_ra, false,
                           &dag_state);
                     }
                  }
               }
            } else if (pf_subpeak_only) {
               if (m5_dense_sample_trial && !in_loop[block->index] && !copy &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES && ra_size16) {
                  const uint8_t *dense_ra_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  ilp_schedule_m5_dense_sample_block(
                     ctx, block, memctx, native_uniforms, alu_latency, peak,
                     sample_halves, loads, dense_ra_sizes,
                     &compute_file_budget, &dag_state);
               } else if (agx3b_compute && !in_loop[block->index] &&
                          !ctx->ra_budget_cut &&
                          samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES && ra_size16) {
                  const uint8_t *chain_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  signed subpeak_cap =
                     (signed)load_budget - AGX_ILP_M5_OCCUPANCY_MARGIN;
                  if (ctx->occupancy_remat_cap > 4)
                     subpeak_cap =
                        MIN2(subpeak_cap, (signed)ctx->occupancy_remat_cap - 4);
                  if (chained_step_cap > 0)
                     subpeak_cap = MIN2(subpeak_cap, chained_step_cap);
                  if (m5_cs_ra_cap > 4)
                     subpeak_cap = MIN2(subpeak_cap, m5_cs_ra_cap - 4);
                  else if (m5_cs_ra_cap == 0 && program_ra_peak > 0)
                     subpeak_cap = MIN2(subpeak_cap, program_ra_peak);
                  if (subpeak_cap > 0) {
                     const signed block_ra =
                        ilp_block_ra_demand(ctx, block, chain_sizes, memctx);
                     const signed pf_growth = MIN2(
                        MAX2(subpeak_cap - peak, 0),
                        MAX2(subpeak_cap - block_ra, 0));
                     if (pf_growth > 0) {
                        static const unsigned sample_windows[] = {
                           AGX_ILP_FS_HOIST_SAMPLES, 4, 3, 2,
                        };
                        const signed s_growth = MIN2(
                           pf_growth,
                           (signed)(MIN2(sample_halves,
                                         AGX_ILP_FS_SAMPLE_HALVES) +
                                    AGX_ILP_FS_SAMPLE_SLACK));
                        bool scheduled = false;
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(sample_windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, s_growth, subpeak_cap,
                              chain_sizes, false, true,
                              AGX_ILP_FS_SAMPLE_HALVES, sample_windows[w],
                              false, false, true, false, false, false, false,
                              false, false, true, false, &dag_state);
                        }
                     }
                  }
               }
               continue;
            } else if ((!ctx->key->dev.emit_agx3d || !loads ||
                        samples >= (loop_samples ? AGX_ILP_M5_LOOP_MIN_SAMPLES
                                                 : AGX_ILP_FS_MIN_SAMPLES)) &&
                       (!dynamic || growth > 0 || agx3_small_compute_samples ||
                        (m5_dense_sample_trial && !in_loop[block->index] &&
                         !copy && samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) ||
                        (agx3b_compute && !copy && !ctx->ra_budget_cut &&
                         samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES &&
                         agx3_cs_step_ra_cap > 0 && ra_size16))) {
               bool scheduled = false;
               if (!agx3_small_compute_samples && (!dynamic || growth > 0)) {
                  scheduled = ilp_schedule_block(
                     ctx, block, memctx, native_uniforms, alu_latency,
                     16 * alu_latency, growth, 0, NULL, false, true,
                     AGX_ILP_FS_SAMPLE_HALVES,
                     copy ? AGX_ILP_M5_COPY_SAMPLES : AGX_ILP_FS_HOIST_SAMPLES,
                     copy, !ctx->key->dev.emit_agx3d && loads > 0, false, false,
                     false, false, false, false,
                     false, false, false, &dag_state);
               }
               if (!scheduled && !copy && (dynamic || m5_dense_sample_trial) &&
                   (m5_compute || agx3b_compute) &&
                   (!ctx->key->dev.emit_agx3d || m5_dense_sample_trial) &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) {
                  if (m5_dense_sample_trial && !in_loop[block->index] &&
                      ra_size16) {
                     const uint8_t *dense_ra_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                     scheduled = ilp_schedule_m5_dense_sample_block(
                        ctx, block, memctx, native_uniforms, alu_latency, peak,
                        sample_halves, loads, dense_ra_sizes,
                        &compute_file_budget, &dag_state);
                  }
                  if (!scheduled && dynamic) {
                     /* When hoisting all samples together exceeds the growth
                      * slack (or for 2-3 sample AGX3B/M5 compute blocks), fall
                      * back to a bounded in-flight sample window inside the
                      * effective compute register budget so texture gathers
                      * overlap instead of serializing 1-by-1. */
                     static const unsigned sample_windows[] = {
                        AGX_ILP_FS_HOIST_SAMPLES, 4, 3, 2,
                     };
                     signed sample_cap = 0;
                     const uint8_t *sample_sizes = NULL;
                     bool sample_strict_ra = false;
                     signed sample_growth = ilp_dynamic_growth(
                        program_peak, peak, load_budget,
                        MIN2(sample_halves, AGX_ILP_FS_SAMPLE_HALVES) +
                           AGX_ILP_FS_SAMPLE_SLACK);
                     if ((m5_compute || agx3b_compute) &&
                         !ctx->key->dev.emit_agx3d &&
                         !agx3_small_compute_samples && !ctx->ra_budget_cut &&
                         !(ctx->out && ctx->out->uses_ray_traversal) &&
                         load_budget < budget && load_budget > 4) {
                        /* When a TIGHT/LOOSE sampled compute cap constrains
                         * load_budget (e.g. 144 halves), ilp_dynamic_growth()
                         * subtracts AGX_ILP_FS_SAMPLE_SLACK (16) down to 128,
                         * leaving loops near ~108 halves without enough room for
                         * even a 2-3 sample window. Allow the bounded sample
                         * ladder up to load_budget - 4 under strict modeled RA
                         * demand so texture gathers overlap without spilling,
                         * while leaving DENSE (136-half) trials untouched so they
                         * do not spill down a tier. */
                        if (!sampled_cap_ready) {
                           sampled_cap_level_cached = ctx->sampled_cap_level;
                           sampled_cap_cached = agx_sampled_compute_cap_for_ctx(
                              ctx, &sampled_cap_level_cached);
                           sampled_cap_ready = true;
                        }
                        if (sampled_cap_cached &&
                            sampled_cap_level_cached != AGX_SAMPLED_CAP_DENSE) {
                           const signed tight_sample_cap = (signed)load_budget - 4;
                           const signed ra_peak =
                              ra_size16 ? ilp_block_ra_demand(ctx, block,
                                                              ra_size16, memctx)
                                        : peak;
                           if (tight_sample_cap > ra_peak &&
                               tight_sample_cap > peak) {
                              const signed tight_growth = MIN2(
                                 MIN2(tight_sample_cap - peak,
                                      tight_sample_cap - ra_peak),
                                 (signed)(MIN2(sample_halves,
                                               AGX_ILP_FS_SAMPLE_HALVES) +
                                          AGX_ILP_FS_SAMPLE_SLACK));
                              if (tight_growth > sample_growth) {
                                 sample_growth = tight_growth;
                                 if (ra_size16) {
                                    sample_cap = tight_sample_cap;
                                    sample_sizes = ra_size16;
                                    sample_strict_ra = true;
                                 }
                              }
                           }
                        }
                     }
                     if (agx3_small_compute_samples ||
                         (agx3b_compute && !ctx->ra_budget_cut &&
                          sample_growth <= 0)) {
                        sample_growth = 0;
                        if (agx3_cs_step_ra_cap > 0 && ra_size16) {
                           const signed ra_peak =
                              ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                           if (agx3_cs_step_ra_cap > ra_peak) {
                              sample_growth = MIN2(
                                 agx3_cs_step_ra_cap - ra_peak,
                                 (signed)(MIN2(sample_halves,
                                               AGX_ILP_FS_SAMPLE_HALVES) +
                                          AGX_ILP_FS_SAMPLE_SLACK));
                              sample_cap = agx3_cs_step_ra_cap;
                              sample_sizes = ra_size16;
                              sample_strict_ra = true;
                           }
                        }
                     }
                     if (agx3b_compute && agx3_cs_step_ra_cap > 0 && ra_size16 &&
                         (sample_cap <= 0 || sample_cap > agx3_cs_step_ra_cap)) {
                        sample_cap = agx3_cs_step_ra_cap;
                        sample_sizes = ra_size16;
                        sample_strict_ra = true;
                     }
                     if (in_loop[block->index]) {
                        const unsigned vec4_halves =
                           4 * agx_size_align_16(AGX_SIZE_32);
                        sample_growth = MIN2(
                           sample_growth,
                           (signed)(AGX_ILP_FS_HOIST_SAMPLES * vec4_halves));
                     }
                     if (sample_growth > 0) {
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(sample_windows) && !scheduled; ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, sample_growth, sample_cap,
                              sample_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                              sample_windows[w], false, false, true, false, false,
                              false, false, false, false, sample_strict_ra, false,
                              &dag_state);
                        }
                     }
                  }
               }
            }
         }
         continue;
      }

      if (pf_subpeak_only)
         continue;

      /* WAIT_PIX has no SSA edge to texture reads. Keep pressure order
       * across the acquire, including on the smaller-window retries. */
      if (m5_fragment_ilp && samples &&
          (ctx->any_interlock || ilp_block_has_wait_pix_before_sample(block)))
         continue;

      /* On AGX3C graphics shaders and AGX3B vertex loops:
       * - Vertex loop bodies (e.g. morph-target / multi-bone skinning loops)
       *   batch in-flight device loads and interleave independent ALU/SFU
       *   chains. Short straight-line blocks keep pressure order. On AGX3B, stay
       *   strictly inside the shader's 48-half / 96-half register granule and
       *   occupancy step so vertex register occupancy never regresses.
       * - On AGX3C, fragment blocks with >= 2 device loads and < 4 texture
       *   samples (no discard/zs_emit/single-tile-blend) batch in-flight
       *   device loads within the shader's occupancy step so memory latency
       *   overlaps instead of serializing one load at a time. */
      /* Long straight-line vertex blocks can contain independent chains of
       * descriptor and constant-buffer reads. Schedule within the block,
       * leaving stores and loops to their existing paths.
       */
      const bool flat_vertex =
         (((m5_vertex_ilp || agx3b_vertex_ilp) && !ctx->key->dev.emit_agx3d &&
           (dynamic || occupancy_cap > 0)) ||
          (agx2_vertex_ilp && (agx2_step_cap > 0 || agx2_subpeak_cap > 0))) &&
         !in_loop[block->index] && !copy && !loop_samples &&
         !is_early_vary_block(ctx, block) &&
         !ilp_block_writes_memory(block);
      const bool flat_vertex_samples =
         (flat_vertex ||
          (m5_vertex_ilp && ctx->key->dev.emit_agx3d &&
           (dynamic || occupancy_cap > 0) &&
           !in_loop[block->index] && !copy && !loop_samples &&
           !is_early_vary_block(ctx, block) &&
           !ilp_block_writes_memory(block))) &&
         samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES;
      const bool gfx_ilp_candidate = flat_vertex || flat_vertex_samples ||
         ((m5_vertex_ilp || agx3b_vertex_ilp) && in_loop[block->index] &&
          !copy && !loop_samples &&
          (dynamic || occupancy_cap > 0 ||
           (m5_vertex_ilp && ctx->early_vertex_outputs &&
            ctx->occupancy_remat_cap > 0))) ||
         (agx2_vertex_ilp && in_loop[block->index] && !copy && !loop_samples &&
          (agx2_step_cap > 0 || agx2_subpeak_cap > 0)) ||
         (m5_fragment_ilp &&
          (m5_frag_occ_ceil > 0 ||
           (!dynamic && samples >= AGX_ILP_FS_MIN_SAMPLES && samples <= 16)) &&
          !ilp_single_tile_blend(ctx, block) &&
          !ilp_block_has_discard_or_zs(block)) ||
         (agx3b_fragment_ilp &&
          (samples <= 16 || in_loop[block->index]) &&
          !ctx->any_interlock &&
          !ilp_block_has_wait_pix_before_sample(block) &&
          !ilp_single_tile_blend(ctx, block) &&
          !ilp_block_has_discard_or_zs(block)) ||
         (agx2_fragment_ilp &&
          (agx2_step_cap > 0 || agx2_subpeak_cap > 0) &&
          (samples <= 16 || in_loop[block->index]) &&
          !ctx->any_interlock &&
          !ilp_block_has_wait_pix_before_sample(block) &&
          !ilp_single_tile_blend(ctx, block) &&
          !ilp_block_has_discard_or_zs(block));
      if (gfx_ilp_candidate) {
         unsigned gfx_device_loads = 0;
         ilp_block_compute_loads(block, &gfx_device_loads);
         signed agx3b_granule_cap = 0;
         signed agx3b_ra_granule_cap = 0;
         signed agx3b_occ_ceil = 0;
         signed agx3b_ra_ceil = 0;
         signed agx3b_subpeak_cap = 0;
         bool agx3b_has_step_cap = false;
         bool agx3b_frag_has_headroom = false;
         if (agx3b_fragment_ilp) {
            if (!agx3b_frag_cap_ready) {
               agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
                  ctx, &size16, memctx, &agx3b_frag_program_peak);
               agx3b_frag_cap_ready = true;
            }
            if (size16 && ra_size16 && agx3b_frag_cap > 0 && agx3b_ra_cap > 0) {
               agx3b_granule_cap = agx_ilp_agx3b_frag_granule_cap(
                  agx3b_frag_cap, agx3b_frag_program_peak,
                  AGX_ILP_M5_OCCUPANCY_MARGIN);
               agx3b_ra_granule_cap = agx_ilp_agx3b_frag_granule_cap(
                  agx3b_ra_cap, program_ra_peak, 4);
               agx3b_has_step_cap =
                  agx3b_granule_cap > 0 && agx3b_ra_granule_cap > 0;
            }
            const signed agx3b_frag_step_cap =
               agx3b_has_step_cap
                  ? MIN2(agx3b_granule_cap, agx3b_ra_granule_cap)
                  : 0;
            agx3b_frag_has_headroom =
               agx3b_frag_step_cap >=
               program_step_ra_peak + AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
            const signed agx3b_max_ra_ceil =
               MIN2(file_budget - AGX_ILP_M5_LOAD_HEADROOM,
                    agx3b_frag_max - AGX_ILP_M5_OCCUPANCY_MARGIN);
            if (agx3b_max_ra_ceil > 0) {
               agx3b_occ_ceil = agx3b_granule_cap;
               if (agx3b_occ_ceil <= 0 && program_peak >= 0 &&
                   (program_peak <= agx3b_frag_max ||
                    agx3b_frag_dense_subpeak)) {
                  const signed eff_peak = MIN2(program_peak, agx3b_frag_max);
                  const signed st = MIN2(
                     (signed)agx_occupancy_for_register_count(eff_peak)
                        .max_registers,
                     agx3b_frag_max);
                  if (st > AGX_ILP_M5_OCCUPANCY_MARGIN)
                     agx3b_occ_ceil = MIN2(st - AGX_ILP_M5_OCCUPANCY_MARGIN,
                                           agx3b_max_ra_ceil);
               } else if (agx3b_occ_ceil > agx3b_max_ra_ceil) {
                  agx3b_occ_ceil = agx3b_max_ra_ceil;
               }
               agx3b_ra_ceil = agx3b_ra_granule_cap;
               if (agx3b_ra_ceil <= 0 && program_ra_peak >= 0 &&
                   (program_ra_peak <= agx3b_frag_max ||
                    agx3b_frag_dense_subpeak)) {
                  const signed eff_ra_peak =
                     MIN2(program_ra_peak, agx3b_frag_max);
                  const signed rst = MIN2(
                     (signed)agx_occupancy_for_register_count(eff_ra_peak)
                        .max_registers,
                     agx3b_frag_max);
                  if (rst > 4)
                     agx3b_ra_ceil = MIN2(rst - 4, agx3b_max_ra_ceil);
               } else if (agx3b_ra_ceil > agx3b_max_ra_ceil) {
                  agx3b_ra_ceil = agx3b_max_ra_ceil;
               }
               if (agx3b_frag_dense_subpeak) {
                  if (agx3b_occ_ceil > 0)
                     agx3b_occ_ceil =
                        MIN2(agx3b_occ_ceil, (signed)dense_cap_val);
                  if (agx3b_ra_ceil > 0)
                     agx3b_ra_ceil =
                        MIN2(agx3b_ra_ceil, (signed)dense_cap_val);
               }
               if (agx3b_occ_ceil > 0)
                  agx3b_occ_ceil = agx_ilp_agx3b_frag_granule_cap(
                     agx3b_occ_ceil, agx3b_frag_program_peak,
                     AGX_ILP_M5_OCCUPANCY_MARGIN);
               if (agx3b_ra_ceil > 0)
                  agx3b_ra_ceil = agx_ilp_agx3b_frag_granule_cap(
                     agx3b_ra_ceil, program_ra_peak, 4);
            }
            agx3b_subpeak_cap = agx3b_frag_subpeak_cap;
            if (agx3b_subpeak_cap > 0) {
               agx3b_subpeak_cap = agx_ilp_agx3b_frag_granule_cap(
                  agx3b_subpeak_cap, agx3b_frag_program_peak,
                  AGX_ILP_M5_LOAD_HEADROOM);
               agx3b_subpeak_cap = agx_ilp_agx3b_frag_granule_cap(
                  agx3b_subpeak_cap, program_ra_peak,
                  AGX_ILP_M5_LOAD_HEADROOM);
            }
         }
         const bool agx3b_nonreloc_sample =
            agx3b_fragment_ilp &&
            ilp_block_has_agx3b_nonrelocatable_sample(ctx, block);
         /* Spilling fragment shaders keep positive sub-peak register growth
          * strictly below a tighter straight-line ceiling so global RA
          * interference in near-budget blocks does not add spills, while loop
          * bodies keep the wider margin and higher sub-peak blocks fall
          * through to zero-growth batching below. */
         const bool gfx_fs_subpeak_spill =
            ((m5_frag_spilling && !dynamic) ||
             (agx3b_frag_spilling &&
              (in_loop[block->index] || agx3b_frag_dense_subpeak))) &&
            gfx_device_loads >= 2 && samples == 0 &&
            !agx3b_nonreloc_sample &&
            !ctx->any_interlock &&
            !ilp_block_has_wait_pix_before_sample(block) &&
            !ilp_block_writes_memory(block);
         const bool gfx_fs_subpeak_flat =
            ((m5_fragment_ilp && !dynamic && occupancy_cap == 0 &&
              !m5_frag_spilling && m5_frag_subpeak_cap > 0) ||
             (agx3b_fragment_ilp && !agx3b_has_step_cap &&
              !agx3b_frag_spilling && agx3b_subpeak_cap > 0) ||
             (agx2_fragment_ilp && agx2_step_cap == 0 &&
              agx2_subpeak_cap > 0)) &&
            gfx_device_loads >= 2 && samples == 0 &&
            !agx3b_nonreloc_sample;
         const bool gfx_fs_need_chained =
            (m5_fragment_ilp &&
             ((occupancy_cap == 0 && !gfx_fs_subpeak_spill &&
               !gfx_fs_subpeak_flat) ||
              (!in_loop[block->index] && samples >= AGX_ILP_FS_MIN_SAMPLES))) ||
            (agx3b_fragment_ilp &&
             ((!agx3b_has_step_cap && !gfx_fs_subpeak_spill &&
               !gfx_fs_subpeak_flat) ||
              (!in_loop[block->index] && samples >= AGX_ILP_FS_MIN_SAMPLES))) ||
            (agx2_fragment_ilp &&
             ((agx2_step_cap == 0 && !gfx_fs_subpeak_flat) ||
              (!in_loop[block->index] && samples >= AGX_ILP_FS_MIN_SAMPLES)));
         const bool gfx_fs_chained =
            ((m5_fragment_ilp && !dynamic &&
              (samples <= 6 || (samples <= 16 && !m5_frag_has_headroom))) ||
             (agx3b_fragment_ilp &&
              (samples <= 6 || (samples <= 16 && !agx3b_frag_has_headroom)))) &&
            samples >= AGX_ILP_FS_MIN_SAMPLES &&
            gfx_device_loads >= 4 &&
            ilp_block_has_chained_loads(ctx, block, memctx, true);
         const bool flat_vertex_chained =
            flat_vertex && gfx_device_loads >= 2 &&
            ilp_block_has_chained_loads(ctx, block, memctx, samples > 0);
         if (gfx_device_loads >= (flat_vertex && !flat_vertex_chained ? 8 : 2) &&
             (!gfx_fs_need_chained || gfx_fs_chained)) {
            signed load_growth = 0;
            signed gfx_fwd_cap = AGX_ILP_FS_SAMPLE_HALVES;
            signed gfx_hard_cap = 0;
            const uint8_t *gfx_cap_sizes = NULL;
            bool gfx_strict_ra = false;
            if (agx3b_fragment_ilp) {
               const signed peak =
                  size16 ? ilp_block_peak(ctx, block, size16, memctx) : 0;
               if (gfx_fs_chained && size16 && ra_size16) {
                  const uint8_t *chain_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  const signed chain_occ_cap =
                     samples > 6 ? agx3b_subpeak_cap : agx3b_occ_ceil;
                  const signed chain_ra_cap =
                     samples > 6 ? agx3b_subpeak_cap : agx3b_ra_ceil;
                  if (chain_occ_cap > 0 && chain_ra_cap > 0 && chain_sizes) {
                     const signed chain_ra_peak = ilp_block_ra_demand(
                        ctx, block, chain_sizes, memctx);
                     const signed chain_growth = MIN2(
                        MAX2(chain_occ_cap - peak, 0),
                        MAX2(chain_ra_cap - chain_ra_peak, 0));
                     if (chain_growth >=
                         AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                        static const unsigned chain_windows_small[] = {
                           8, 6, 4,
                        };
                        static const unsigned chain_windows_large[] = {
                           6, 4, 3, 2,
                        };
                        const unsigned *cwin = samples <= 6
                                                  ? chain_windows_small
                                                  : chain_windows_large;
                        const unsigned ncwin =
                           samples <= 6 ? ARRAY_SIZE(chain_windows_small)
                                        : ARRAY_SIZE(chain_windows_large);
                        const signed chain_fwd_cap =
                           MIN2(AGX_ILP_FS_SAMPLE_HALVES, chain_occ_cap);
                        bool chain_scheduled = false;
                        for (unsigned w = 0; w < ncwin && !chain_scheduled;
                             ++w) {
                           chain_scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms,
                              alu_latency, 16 * alu_latency, chain_growth,
                              chain_ra_cap, chain_sizes, false, true,
                              chain_fwd_cap, cwin[w], false, true, true, false,
                              false, true, true, false, false, true, false,
                              &dag_state);
                        }
                        if (chain_scheduled)
                           continue;
                     }
                  }
               }
               if (!gfx_fs_need_chained && size16 && ra_size16) {
                  const signed ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  if (agx3b_has_step_cap) {
                     if (agx3b_granule_cap > peak &&
                         agx3b_ra_granule_cap > ra_peak) {
                        load_growth = MIN2(MIN2(agx3b_granule_cap - peak,
                                                agx3b_ra_granule_cap - ra_peak),
                                           AGX_ILP_FS_SAMPLE_HALVES);
                        gfx_fwd_cap =
                           MIN2(AGX_ILP_FS_SAMPLE_HALVES, agx3b_granule_cap);
                        gfx_hard_cap = agx3b_ra_granule_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  } else if (gfx_fs_subpeak_spill || gfx_fs_subpeak_flat) {
                     signed spill_ceil =
                        agx3b_frag_budget - 2 * AGX_ILP_M5_OCCUPANCY_MARGIN;
                     if (agx3b_frag_dense_subpeak)
                        spill_ceil =
                           MIN2(spill_ceil, (signed)dense_cap_val);
                     const signed eff_occ_cap =
                        gfx_fs_subpeak_spill
                           ? MIN2(spill_ceil,
                                  program_peak - AGX_ILP_M5_OCCUPANCY_MARGIN)
                           : agx3b_subpeak_cap;
                     const signed eff_ra_cap =
                        gfx_fs_subpeak_spill
                           ? MIN2(spill_ceil,
                                  program_ra_peak - AGX_ILP_M5_OCCUPANCY_MARGIN)
                           : agx3b_subpeak_cap;
                     const signed raw_growth = MAX2(eff_occ_cap - peak, 0);
                     const signed ra_growth = MAX2(eff_ra_cap - ra_peak, 0);
                     load_growth = MIN2(MIN2(raw_growth, ra_growth),
                                        AGX_ILP_FS_SAMPLE_HALVES);
                     if (load_growth > 0) {
                        gfx_fwd_cap =
                           MIN2(AGX_ILP_FS_SAMPLE_HALVES, eff_occ_cap);
                        gfx_hard_cap = eff_ra_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  }
               }
            } else {
               const signed peak = ilp_block_peak(ctx, block, size16, memctx);
               const unsigned vtx_remat_cap =
                  (ctx->early_vertex_outputs && ctx->m5_dense_sample_cap == 0)
                     ? ctx->occupancy_remat_cap
                     : 0u;
               if (flat_vertex) {
                  /* Fetching ahead extends live ranges. Include alignment
                   * rounding for vector loads in the final schedule check,
                   * and leave space for packing at the current occupancy.
                   */
                  signed limit =
                     MIN2((signed)budget,
                          agx3b_vertex_ilp ? AGX_ILP_AGX3B_MAX_HALVES
                                           : AGX_ILP_M5_MAX_HALVES);
                  if (vtx_remat_cap > 0)
                     limit = MIN2(limit, (signed)vtx_remat_cap);
                  if (ra_size16 && program_ra_peak > 0 && limit > 0) {
                     signed top =
                        program_ra_peak <= AGX_NUM_REGS
                           ? (signed)agx_occupancy_for_register_count(
                                program_ra_peak)
                                .max_registers
                           : limit;
                     if (vtx_remat_cap > 0)
                        top = MIN2(top, (signed)vtx_remat_cap);
                     if (agx3b_vertex_ilp &&
                         program_ra_peak <= AGX_ILP_AGX3B_GRANULE_HALVES)
                        top = MIN2(top, AGX_ILP_AGX3B_GRANULE_HALVES);
                     const signed ra_peak =
                        ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                     const signed flat_margin =
                        (agx3b_vertex_ilp && flat_vertex_chained &&
                         top <= AGX_ILP_AGX3B_GRANULE_HALVES)
                           ? AGX_ILP_M5_OCCUPANCY_MARGIN
                           : 4;
                     if (program_ra_peak + 4 <= limit ||
                         (vtx_remat_cap > 0 &&
                          ra_peak + flat_margin < limit)) {
                        gfx_hard_cap = MIN2(top, limit) - flat_margin;
                        if (agx3b_vertex_ilp && gfx_hard_cap > 0)
                           gfx_fwd_cap =
                              MIN2(AGX_ILP_FS_SAMPLE_HALVES, gfx_hard_cap);
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                        load_growth = MIN2(gfx_hard_cap - ra_peak,
                                           AGX_ILP_FS_SAMPLE_HALVES);
                     }
                  }
               } else if (agx3b_vertex_ilp) {
                  signed vtx_cap =
                     agx_ilp_agx3b_vertex_cap(program_peak, budget);
                  signed vtx_ra_cap = agx_ilp_agx3b_vertex_ra_cap(
                     program_peak, program_ra_peak, budget);
                  if (vtx_remat_cap > 0) {
                     const signed remat_cap =
                        MAX2(MIN2((signed)vtx_remat_cap, (signed)budget) - 4,
                             0);
                     vtx_cap = vtx_cap > 0 ? MIN2(vtx_cap, remat_cap)
                                           : remat_cap;
                     vtx_ra_cap = vtx_ra_cap > 0 ? MIN2(vtx_ra_cap, remat_cap)
                                                 : remat_cap;
                  }
                  if (vtx_cap > peak && ra_size16 && vtx_ra_cap > 0) {
                     const signed ra_peak =
                        ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                     if (vtx_ra_cap > ra_peak) {
                        load_growth = MIN2(MIN2(vtx_cap - peak,
                                                vtx_ra_cap - ra_peak),
                                           AGX_ILP_FS_SAMPLE_HALVES);
                        gfx_fwd_cap = MIN2(AGX_ILP_FS_SAMPLE_HALVES, vtx_cap);
                        gfx_hard_cap = vtx_ra_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  }
               } else if (m5_vertex_ilp && vtx_remat_cap > 0 && ra_size16) {
                  const signed vtx_limit =
                     budget > 0
                        ? MIN2((signed)vtx_remat_cap, (signed)budget)
                        : (signed)vtx_remat_cap;
                  const signed vtx_cap = vtx_limit - 4;
                  const signed ra_peak =
                     ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                  if (vtx_cap > peak && vtx_cap > ra_peak) {
                     load_growth =
                        MIN2(vtx_cap - peak, AGX_ILP_FS_SAMPLE_HALVES);
                     gfx_hard_cap = vtx_cap;
                     gfx_cap_sizes = ra_size16;
                     gfx_strict_ra = true;
                  }
               } else if (m5_fragment_ilp && !dynamic) {
                  /* First try chained bindless-descriptor -> sample batching
                   * strictly inside the shader's current occupancy tier using
                   * frag_step_ra_size16 so masked vec4 sample dests never
                   * overflow an occupancy tier. If the block lacks headroom
                   * (e.g. a tight loop body), fall through to the existing
                   * flat device-load path below when eligible. */
                  if (gfx_fs_chained) {
                     const uint8_t *chain_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                     const signed chain_occ_cap =
                        samples > 6 ? m5_frag_subpeak_cap : m5_frag_occ_ceil;
                     const signed chain_ra_cap =
                        samples > 6 ? m5_frag_subpeak_cap : m5_frag_ra_ceil;
                     if (chain_occ_cap > 0 && chain_ra_cap > 0 && chain_sizes) {
                        const signed chain_cap = chain_ra_cap;
                        const signed chain_ra_peak = ilp_block_ra_demand(
                           ctx, block, chain_sizes, memctx);
                        const signed chain_growth = MIN2(
                           MAX2(chain_occ_cap - peak, 0),
                           MAX2(chain_cap - chain_ra_peak, 0));
                        if (chain_growth >=
                            AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                           static const unsigned chain_windows_small[] = {
                              8, 6, 4,
                           };
                           static const unsigned chain_windows_large[] = {
                              6, 4, 3, 2,
                           };
                           const unsigned *cwin = samples <= 6
                                                     ? chain_windows_small
                                                     : chain_windows_large;
                           const unsigned ncwin =
                              samples <= 6 ? ARRAY_SIZE(chain_windows_small)
                                           : ARRAY_SIZE(chain_windows_large);
                           bool chain_scheduled = false;
                           for (unsigned w = 0; w < ncwin && !chain_scheduled;
                                ++w) {
                              chain_scheduled = ilp_schedule_block(
                                 ctx, block, memctx, native_uniforms,
                                 alu_latency, 16 * alu_latency, chain_growth,
                                 chain_cap, chain_sizes, false, true,
                                 gfx_fwd_cap, cwin[w], false, true,
                                 true, false, false, true, true, false, false,
                                 true, false, &dag_state);
                           }
                           if (chain_scheduled)
                              continue;
                        }
                     }
                  }
                  if (!gfx_fs_need_chained &&
                      (gfx_fs_subpeak_spill || gfx_fs_subpeak_flat ||
                       m5_ra_cap > 0) &&
                      ra_size16) {
                     const signed ra_peak =
                        ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                     const signed spill_margin =
                        m5_frag_dense_subpeak
                           ? AGX_ILP_M5_OCCUPANCY_MARGIN
                           : (in_loop[block->index]
                                 ? 2 * AGX_ILP_M5_OCCUPANCY_MARGIN
                                 : 4 * AGX_ILP_M5_OCCUPANCY_MARGIN);
                     signed spill_ceil = file_budget - spill_margin;
                     if (m5_frag_dense_subpeak)
                        spill_ceil = MIN2(spill_ceil, (signed)dense_cap_val);
                     const signed eff_occ_cap =
                        gfx_fs_subpeak_spill
                           ? MIN2(spill_ceil, program_peak - AGX_ILP_M5_OCCUPANCY_MARGIN)
                           : ((gfx_fs_subpeak_flat || m5_frag_dense_subpeak)
                                 ? m5_frag_subpeak_cap
                                 : occupancy_cap);
                     const signed eff_ra_cap =
                        gfx_fs_subpeak_spill
                           ? MIN2(spill_ceil, program_ra_peak - AGX_ILP_M5_OCCUPANCY_MARGIN)
                           : ((gfx_fs_subpeak_flat || m5_frag_dense_subpeak)
                                 ? m5_frag_subpeak_cap
                                 : m5_ra_cap);
                     const signed raw_growth = MAX2(eff_occ_cap - peak, 0);
                     const signed ra_growth = MAX2(eff_ra_cap - ra_peak, 0);
                     load_growth = MIN2(raw_growth, ra_growth);
                     if (load_growth > 0) {
                        gfx_hard_cap = eff_ra_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  }
               } else if (agx2_vertex_ilp || agx2_fragment_ilp) {
                  const signed eff_cap =
                     agx2_step_cap > 0 ? agx2_step_cap : agx2_subpeak_cap;
                  if (ra_size16 && eff_cap > 0 && eff_cap > peak) {
                     const signed ra_peak =
                        ilp_block_ra_demand(ctx, block, ra_size16, memctx);
                     if (eff_cap > ra_peak) {
                        load_growth = MIN2(MIN2(eff_cap - peak,
                                                eff_cap - ra_peak),
                                           AGX_ILP_FS_SAMPLE_HALVES);
                        gfx_fwd_cap = MIN2(AGX_ILP_FS_SAMPLE_HALVES, eff_cap);
                        gfx_hard_cap = eff_cap;
                        gfx_cap_sizes = ra_size16;
                        gfx_strict_ra = true;
                     }
                  }
               } else {
                  load_growth = dynamic
                     ? ilp_dynamic_growth(program_peak, peak, budget,
                                          AGX_ILP_FS_SAMPLE_HALVES)
                     : MAX2(occupancy_cap - peak, 0);
               }
            }
            if (load_growth > 0) {
               static const unsigned gfx_windows[] = {8, 6, 4, 2, 1};
               static const unsigned flat_chained_windows[] = {12, 8, 6, 4, 2, 1};
               static const unsigned agx2_gfx_windows[] = {6, 4, 2, 1};
               static const unsigned subpeak_windows[] = {4, 2};
               const bool use_subpeak_win =
                  gfx_fs_subpeak_spill || gfx_fs_subpeak_flat;
               const unsigned *gwin =
                  use_subpeak_win ? subpeak_windows
                  : flat_vertex_chained ? flat_chained_windows
                  : (agx2_vertex_ilp || agx2_fragment_ilp) ? agx2_gfx_windows
                                                           : gfx_windows;
               const unsigned ngwin =
                  use_subpeak_win ? ARRAY_SIZE(subpeak_windows)
                  : flat_vertex_chained ? ARRAY_SIZE(flat_chained_windows)
                  : (agx2_vertex_ilp || agx2_fragment_ilp)
                       ? ARRAY_SIZE(agx2_gfx_windows)
                       : ARRAY_SIZE(gfx_windows);
               const bool gfx_flat_chained =
                  flat_vertex_chained ||
                  (gfx_fs_subpeak_spill &&
                   ilp_block_has_chained_loads(ctx, block, memctx, false)) ||
                  (agx3b_fragment_ilp && in_loop[block->index] &&
                   samples >= 1 &&
                   ilp_block_has_chained_loads(ctx, block, memctx, true));
               bool scheduled = false;
               if (flat_vertex_chained) {
                  /* Try stall-filling interleaving across all windows before
                   * falling back to non-interleaved batching so a narrower
                   * window still hides multi-hop stalls with ready ALU. Also
                   * retry a tighter forward cap per window so wide windows can
                   * fit inside tight AGX3B granules without collapsing to a
                   * tiny window. */
                  signed fwd_caps[2];
                  unsigned nr_fwds = 0;
                  fwd_caps[nr_fwds++] = gfx_fwd_cap;
                  if (gfx_fwd_cap > 32) {
                     const signed tight = gfx_fwd_cap - 8;
                     if (tight < fwd_caps[0])
                        fwd_caps[nr_fwds++] = tight;
                  }
                  for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                     for (unsigned w = 0; w < ngwin && !scheduled; ++w) {
                        for (unsigned fi = 0; fi < nr_fwds && !scheduled;
                             ++fi) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, load_growth, gfx_hard_cap,
                              gfx_cap_sizes, false, true, fwd_caps[fi],
                              gwin[w], false, true, true, false, false,
                              pass == 0, true, false, false, gfx_strict_ra,
                              agx3b_vertex_ilp, &dag_state);
                        }
                     }
                  }
               } else {
                  for (unsigned w = 0; w < ngwin && !scheduled; ++w) {
                     for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, load_growth, gfx_hard_cap,
                           gfx_cap_sizes, false, true,
                           gfx_fwd_cap, gwin[w], false, true, true, false,
                           false, pass == 0, gfx_flat_chained, false, false,
                           gfx_strict_ra, agx3b_vertex_ilp, &dag_state);
                     }
                  }
               }
               if (scheduled) {
                  if (flat_vertex_chained)
                     block->no_hoist_loads = true;
                  continue;
               }
            }
            if (flat_vertex_chained && ra_size16) {
               /* Even when a chained straight-line vertex block sits against a
                * register granule or occupancy ceiling (load_growth <= 0),
                * overlap independent outer loads and interleave ready ALU into
                * pointer-chase stalls at zero modeled register growth. */
               const signed ra_peak =
                  ilp_block_ra_demand(ctx, block, ra_size16, memctx);
               signed limit =
                  MIN2((signed)budget,
                       agx3b_vertex_ilp ? AGX_ILP_AGX3B_MAX_HALVES
                                        : AGX_ILP_M5_MAX_HALVES);
               if (ctx->early_vertex_outputs && ctx->occupancy_remat_cap > 0 &&
                   ctx->m5_dense_sample_cap == 0)
                  limit = MIN2(limit, (signed)ctx->occupancy_remat_cap);
               if (ra_peak > 0 && ra_peak <= limit &&
                   (!agx3b_vertex_ilp || gfx_hard_cap <= 0 ||
                    ra_peak <= gfx_hard_cap)) {
                  const signed zg_cap = ra_peak;
                  static const unsigned flat_zg_windows[] = {12, 8, 6, 4, 2, 1};
                  signed fwd_caps[3];
                  unsigned nr_fwds = 0;
                  fwd_caps[nr_fwds++] =
                     MIN2(AGX_ILP_FS_SAMPLE_HALVES, zg_cap);
                  if (zg_cap > 32) {
                     const signed tight =
                        MIN2(AGX_ILP_FS_SAMPLE_HALVES, zg_cap - 8);
                     if (tight < fwd_caps[nr_fwds - 1])
                        fwd_caps[nr_fwds++] = tight;
                  }
                  if (zg_cap > 40) {
                     const signed tighter =
                        MIN2(AGX_ILP_FS_SAMPLE_HALVES, zg_cap - 16);
                     if (tighter < fwd_caps[nr_fwds - 1])
                        fwd_caps[nr_fwds++] = tighter;
                  }
                  bool scheduled = false;
                  for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                     for (unsigned fi = 0; fi < nr_fwds && !scheduled; ++fi) {
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(flat_zg_windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, 0, zg_cap, ra_size16, false,
                              true, fwd_caps[fi], flat_zg_windows[w], false,
                              true, true, false, false, pass == 0, true, false,
                              false, true, agx3b_vertex_ilp, &dag_state);
                        }
                     }
                  }
                  if (scheduled) {
                     block->no_hoist_loads = true;
                     continue;
                  }
               }
            }
            if (((m5_fragment_ilp && !dynamic) || agx3b_fragment_ilp) &&
                !gfx_fs_need_chained &&
                (gfx_fs_subpeak_spill || gfx_fs_subpeak_flat) && ra_size16 &&
                !ctx->any_interlock &&
                !ilp_block_has_wait_pix_before_sample(block) &&
                !ilp_block_writes_memory(block)) {
               /* Even when a sub-peak device_load block has zero growth
                * headroom below the tier/spill sub-peak ceiling (including
                * straight-line blocks in spilling shaders), batch independent
                * loads at zero modeled register growth (after <= before and
                * ra_after <= ra_peak) while keeping spilling or near-budget
                * blocks in pressure order. */
               const signed ra_peak =
                  ilp_block_ra_demand(ctx, block, ra_size16, memctx);
               const signed max_zero_growth_ra =
                  agx3b_fragment_ilp
                     ? (agx3b_frag_dense_subpeak
                           ? MIN2(agx3b_frag_budget -
                                     AGX_ILP_M5_OCCUPANCY_MARGIN,
                                  (signed)dense_cap_val)
                           : (agx3b_frag_spilling
                                 ? agx3b_frag_budget - AGX_ILP_M5_LOAD_HEADROOM
                                 : agx3b_ra_ceil))
                     : (m5_frag_dense_subpeak
                           ? MIN2(file_budget - AGX_ILP_M5_OCCUPANCY_MARGIN,
                                  (signed)dense_cap_val)
                           : (m5_frag_spilling
                                 ? file_budget - AGX_ILP_M5_LOAD_HEADROOM
                                 : m5_frag_ra_ceil));
               const signed zg_fwd_cap =
                  (agx3b_fragment_ilp && !agx3b_frag_spilling &&
                   agx3b_occ_ceil > 0)
                     ? MIN2(AGX_ILP_FS_SAMPLE_HALVES, agx3b_occ_ceil)
                     : gfx_fwd_cap;
               if (ra_peak > 0 && max_zero_growth_ra > 0 &&
                   ra_peak <= max_zero_growth_ra) {
                  static const unsigned subpeak_windows[] = {4, 2};
                  const bool zg_chained =
                     ilp_block_has_chained_loads(ctx, block, memctx, false);
                  bool scheduled = false;
                  for (unsigned w = 0;
                       w < ARRAY_SIZE(subpeak_windows) && !scheduled; ++w) {
                     for (unsigned pass = 0; pass < 2 && !scheduled; ++pass) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, 0, ra_peak, ra_size16, false, true,
                           zg_fwd_cap, subpeak_windows[w], false, true, true,
                           false, false, pass == 0, zg_chained, false, false,
                           true, false, &dag_state);
                     }
                  }
                  if (scheduled)
                     continue;
               }
            }
         }
         if (flat_vertex_samples && ra_size16 && !ctx->ra_budget_cut) {
            /* Straight-line vertex blocks with >= 2 texture samples and < 2
             * device loads (or non-chained < 8 loads) bypass the device-load
             * scheduler above. Batch their independent texture samples strictly
             * inside the shader's current occupancy tier / granule ceiling with
             * vec4-aware RA sizing so vertex occupancy never regresses. */
            const bool nonreloc =
               (agx3b_vertex_ilp &&
                ilp_block_has_agx3b_nonrelocatable_sample(ctx, block)) ||
               (ctx->key->dev.emit_agx3d &&
                ilp_block_has_g18g_nonrelocatable_sample(block));
            if (!nonreloc) {
               const uint8_t *step_sizes =
                  frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
               const signed peak =
                  size16 ? ilp_block_peak(ctx, block, size16, memctx) : 0;
               const signed ra_peak =
                  ilp_block_ra_demand(ctx, block, step_sizes, memctx);
               signed vtx_cap = 0;
               if (agx2_vertex_ilp) {
                  vtx_cap =
                     agx2_step_cap > 0 ? agx2_step_cap : agx2_subpeak_cap;
               } else {
                  const unsigned vtx_remat_cap =
                     (ctx->early_vertex_outputs &&
                      ctx->m5_dense_sample_cap == 0)
                        ? ctx->occupancy_remat_cap
                        : 0u;
                  signed limit =
                     dynamic
                        ? MIN2((signed)budget,
                               agx3b_vertex_ilp ? AGX_ILP_AGX3B_MAX_HALVES
                                                : AGX_ILP_M5_MAX_HALVES)
                        : (occupancy_cap > 0 ? occupancy_cap : 0);
                  if (vtx_remat_cap > 0)
                     limit = limit > 0 ? MIN2(limit, (signed)vtx_remat_cap)
                                       : (signed)vtx_remat_cap;
                  if (program_ra_peak > 0 && limit > 0) {
                     signed top =
                        program_ra_peak <= AGX_NUM_REGS
                           ? (signed)agx_occupancy_for_register_count(
                                program_ra_peak).max_registers
                           : limit;
                     if (vtx_remat_cap > 0)
                        top = MIN2(top, (signed)vtx_remat_cap);
                     if (agx3b_vertex_ilp &&
                         program_ra_peak <= AGX_ILP_AGX3B_GRANULE_HALVES)
                        top = MIN2(top, AGX_ILP_AGX3B_GRANULE_HALVES);
                     const signed margin =
                        (agx3b_vertex_ilp &&
                         top <= AGX_ILP_AGX3B_GRANULE_HALVES)
                           ? AGX_ILP_M5_OCCUPANCY_MARGIN
                           : 4;
                     if (program_ra_peak + 4 <= limit ||
                         (vtx_remat_cap > 0 && ra_peak + margin < limit))
                        vtx_cap = MIN2(top, limit) - margin;
                  }
               }
               if (ra_peak > 0 && vtx_cap > 0) {
                  const signed sample_growth =
                     (vtx_cap > ra_peak && vtx_cap > peak)
                        ? MIN2(MIN2(vtx_cap - ra_peak, vtx_cap - peak),
                               AGX_ILP_FS_SAMPLE_HALVES)
                        : 0;
                  const signed cap = sample_growth > 0 ? vtx_cap : ra_peak;
                  if (sample_growth > 0 || ra_peak <= vtx_cap) {
                     static const unsigned vtx_sample_windows[] = {6, 4, 3, 2};
                     const signed fwd_cap =
                        MIN2(AGX_ILP_FS_SAMPLE_HALVES, cap);
                     bool scheduled = false;
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(vtx_sample_windows) && !scheduled;
                          ++w) {
                        if (ctx->key->dev.emit_agx3d &&
                            vtx_sample_windows[w] > 4)
                           continue;
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, sample_growth, cap, step_sizes,
                           false, true, fwd_cap, vtx_sample_windows[w], false,
                           false, true, false, false, true, false, false, false,
                           true, false, &dag_state);
                     }
                     if (scheduled)
                        continue;
                  }
               }
            }
         }
      }

      /* Treat every ordered memory operation and barrier as memory across all
       * generations so pure-ALU loop scheduling never reorders protocol/helper
       * barriers, stack adjustments, or RT polling blocks. */
      bool ordered_memory = false;
      bool frag_loop_unsafe_memory = false;
      agx_foreach_instr_in_block(block, I) {
         const enum agx_schedule_class cls =
            agx_opcodes_info[I->op].schedule_class;
         const bool is_ordered = cls == AGX_SCHEDULE_CLASS_LOAD ||
                                 cls == AGX_SCHEDULE_CLASS_STORE ||
                                 cls == AGX_SCHEDULE_CLASS_ATOMIC ||
                                 cls == AGX_SCHEDULE_CLASS_BARRIER;
         ordered_memory |= is_ordered;
         if (is_ordered &&
             !(I->op == AGX_OPCODE_DEVICE_LOAD && !I->coherent))
            frag_loop_unsafe_memory = true;
      }
      if (in_loop[block->index] && !ilp_block_has_memory(block) &&
          !ordered_memory) {
         signed alu_slack = AGX_ILP_SLACK;
         signed alu_cap = 0;
         signed alu_fwd_cap = 0;
         const uint8_t *alu_size16 = NULL;
         bool int_alu_loop = false;
         if (dynamic && ra_size16 && ctx->stage == MESA_SHADER_COMPUTE &&
             ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B) {
            unsigned int_ops = 0;
            bool only_int_ops = true;
            agx_foreach_instr_in_block(block, I) {
               if (!ilp_is_pure_int_loop_op(I)) {
                  only_int_ops = false;
                  break;
               }
               const enum ilp_alu_pipe pipe = ilp_instr_pipe(I, true);
               if (pipe == ILP_PIPE_SCIB || pipe == ILP_PIPE_IC)
                  int_ops++;
            }
            /* Only widen loop lookahead and split IC/SCIB pipes for pure
             * integer compute loops; any FP, SFU, conversion, matrix, or
             * subgroup op disqualifies the block so mixed-precision and SFU
             * loops keep legacy single-bucket integer scheduling. */
            int_alu_loop = only_int_ops && int_ops >= 8;
         }
         bool alu_strict_ra = false;
         bool split_int_pipes = false;
         if (int_alu_loop) {
            const signed ra_peak =
               ilp_block_ra_demand(ctx, block, ra_size16, memctx);
            /* Size the granule tier from allocator-compatible demand
             * (power-of-two vector widths, reserved low registers, and
             * late-kill sources) so bounded ALU lookahead never crosses a
             * 48-half, 96-half, or occupancy boundary. */
            const signed tier_cap = agx_ilp_agx3b_compute_granule_cap(ra_peak);
            const signed max_cap =
               MIN2(MIN2((signed)budget - AGX_ILP_M5_OCCUPANCY_MARGIN,
                         program_ra_peak),
                    tier_cap);
            if (ra_peak + 2 <= max_cap) {
               alu_cap = MIN2(max_cap, ra_peak + 8);
               alu_slack = alu_cap - ra_peak;
               alu_fwd_cap = 8;
               alu_size16 = ra_size16;
               alu_strict_ra = true;
               split_int_pipes = true;
            } else if (ra_peak <= max_cap) {
               alu_cap = MIN2(max_cap, ra_peak + AGX_ILP_SLACK);
               alu_slack = MAX2(0, alu_cap - ra_peak);
               alu_size16 = ra_size16;
               alu_strict_ra = true;
               split_int_pipes = true;
            } else {
               /* Already inside the RA margin of a register boundary: keep
                * legacy single-bucket integer scheduling with zero pressure
                * growth. */
               alu_slack = 0;
               alu_size16 = ra_size16;
               alu_strict_ra = true;
            }
         }
         ilp_schedule_block(ctx, block, memctx, native_uniforms, alu_latency,
                            4 * alu_latency, alu_slack, alu_cap, alu_size16,
                            is_agx3, false, alu_fwd_cap, 0, false, false, false,
                            is_agx3 && !m5, split_int_pipes, false, false,
                            false, false, alu_strict_ra, false, &dag_state);
      } else if (!in_loop[block->index] && ilp_single_tile_blend(ctx, block)) {
         /* Hardware-qualified color-only budget; leave loop pressure alone. */
         ilp_schedule_block(ctx, block, memctx, native_uniforms, alu_latency,
                            4 * alu_latency, 8, 0, NULL, is_agx3, false, 0, 0,
                            false, false, false, false, false, false, false,
                            false, false, false, false, &dag_state);
      } else if (ilp_agx3b_tile_read_sfu_block(ctx, block)) {
         /* Keep the load/sample prefix pinned and schedule post-load SFU/ALU
          * chains strictly inside the block's 48-half register granule
          * (nr_gprs <= 48, max_reg <= 47) so concurrent TA/FS overlap never
          * loses a hardware granule. */
         if (!agx3b_frag_cap_ready) {
            agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
               ctx, &size16, memctx, &agx3b_frag_program_peak);
            agx3b_frag_cap_ready = true;
         }
         if (size16 && agx3b_frag_cap > 0) {
            const signed peak = ilp_block_peak(ctx, block, size16, memctx);
            const signed hard_cap =
               peak <= AGX_ILP_AGX3B_TILE_GRANULE_CAP
                  ? MIN2(agx3b_frag_cap, AGX_ILP_AGX3B_TILE_GRANULE_CAP)
               : peak <= AGX_ILP_AGX3B_GRANULE_HALVES
                  ? MIN2(agx3b_frag_cap, peak)
                  : agx3b_frag_cap;
            const signed base_fwd =
               MAX2(hard_cap, AGX_ILP_AGX3B_TILE_FWD_FLOOR);
            bool scheduled = false;
            for (signed drop = 0; drop <= 16 && !scheduled; drop += 2) {
               const signed fwd =
                  MAX2(base_fwd - drop, AGX_ILP_AGX3B_TILE_FWD_MIN);
               /* Use unit ALU latency so only multi-cycle SFU operations
                * trigger local reordering out of pressure order, hiding SFU
                * stalls without inflating GPR count. */
               scheduled = ilp_schedule_block(
                  ctx, block, memctx, native_uniforms, 1, 1, 0, hard_cap,
                  size16, in_loop[block->index], false, fwd, 0, false, false,
                  false, false, false, false, false, false, true, false, false,
                  &dag_state);
            }
         }
      } else if ((!in_loop[block->index] ||
                  (((m5_fragment_loop_ilp &&
                     samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) ||
                    (agx3b_fragment_ilp && samples >= 1) ||
                    (agx2_fragment_ilp &&
                     samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES)) &&
                   !ctx->any_interlock &&
                   ((m5_fragment_ilp || agx3b_fragment_ilp || agx2_fragment_ilp)
                       ? !frag_loop_unsafe_memory
                       : !ordered_memory) &&
                   !ilp_block_has_discard_or_zs(block) &&
                   !ilp_block_has_wait_pix_before_sample(block) &&
                   !ilp_block_writes_memory(block))) &&
                 !ctx->is_preamble &&
                 ctx->stage == MESA_SHADER_FRAGMENT &&
                 (samples >= AGX_ILP_FS_MIN_SAMPLES ||
                  ((m5_fragment_loop_ilp || agx2_fragment_ilp) &&
                   in_loop[block->index] &&
                   samples >= AGX_ILP_M5_LOOP_MIN_SAMPLES) ||
                  (agx3b_fragment_ilp && in_loop[block->index] &&
                   samples >= 1) ||
                  (agx2_fragment_ilp && !in_loop[block->index] &&
                   samples >= 2 && !ctx->any_interlock &&
                   !ilp_block_has_discard_or_zs(block) &&
                   !ilp_block_has_wait_pix_before_sample(block)) ||
                  ((m5_fragment_ilp || agx3b_fragment_ilp) &&
                   !in_loop[block->index] &&
                   samples >= 2 && !ctx->any_interlock &&
                   !ilp_block_has_discard_or_zs(block) &&
                   !ilp_block_has_wait_pix_before_sample(block)) ||
                  (is_agx3 &&
                   !in_loop[block->index] &&
                   samples >= 2 && !ctx->any_interlock &&
                   !ilp_block_has_discard_or_zs(block) &&
                   !ilp_block_has_wait_pix_before_sample(block) &&
                   ilp_block_sfu_ops(block, false) >= 3))) {
         /* The pressure schedule places each sample's consumers right after
          * it, so the program waits for one sample before issuing the next.
          * Apple's fragment programs issue independent samples back to back
          * and consume the results afterwards: move each sample and what it
          * depends on up, and keep the pressure order for everything else.
          *
          * On AGX3B, also cover 2-3 sample SFU-heavy fragment shaders without
          * discard, zs_emit, or WAIT_PIX interlocks strictly inside their
          * current occupancy step, and interleave independent post-sample
          * SFU/ALU chains across channels as on AGX3C. */
         const bool agx3b_fragment =
            ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;
         const bool agx3b_fragment_loop_samples =
            in_loop[block->index] && agx3b_fragment_ilp;
         const bool agx3b_sfu_only =
            agx3b_fragment && !agx3b_fragment_loop_samples &&
            samples < AGX_ILP_FS_MIN_SAMPLES;
         const bool m5_sfu_only =
            m5_fragment_ilp && !in_loop[block->index] &&
            samples < AGX_ILP_FS_MIN_SAMPLES;
         const bool agx2_sfu_only =
            agx2_fragment_ilp && !in_loop[block->index] &&
            samples < AGX_ILP_FS_MIN_SAMPLES;
         const bool agx2_wait_pix_interlock =
            agx2_fragment_ilp &&
            (ctx->any_interlock || ilp_block_has_wait_pix_before_sample(block));
         signed slack = AGX_ILP_FS_SAMPLE_SLACK;
         signed peak = 0;
         signed m5_strict_slack = 0;
         if (m5_fragment) {
            peak = ilp_block_peak(ctx, block, size16, memctx);
            const signed m5_occ =
               (m5_fragment_ilp &&
                (!m5_frag_has_headroom || m5_frag_dense_subpeak))
                  ? m5_frag_subpeak_cap
                  : occupancy_cap;
            slack = MAX2(slack, m5_occ - peak);
            m5_strict_slack = MIN2(slack, m5_occ - peak);
         } else if (agx3b_fragment) {
            if (!agx3b_frag_cap_ready) {
               agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
                  ctx, &size16, memctx, &agx3b_frag_program_peak);
               agx3b_frag_cap_ready = true;
            }
            if (size16) {
               peak = ilp_block_peak(ctx, block, size16, memctx);
               slack = MAX2(slack, agx3b_frag_cap - peak);
            }
         } else if (agx2_fragment_ilp && size16) {
            peak = ilp_block_peak(ctx, block, size16, memctx);
         }
         const bool agx3b_wait_pix_interlock =
            agx3b_fragment &&
            (ctx->any_interlock || ilp_block_has_wait_pix_before_sample(block));
         const bool agx3b_sfu_block =
            agx3b_fragment && size16 && agx3b_frag_cap > 0 &&
            samples >= AGX_ILP_FS_MIN_SAMPLES &&
            !agx3b_wait_pix_interlock &&
            !ilp_block_has_discard_or_zs(block) &&
            ilp_block_sfu_ops(block, false) >= 3;
         signed agx3b_cap = agx3b_frag_cap;
         signed agx3b_fwd = AGX_ILP_FS_SAMPLE_HALVES;
         if (agx3b_sfu_block && peak >= AGX_ILP_AGX3B_SAMPLE_GRANULE_CAP &&
             peak <= AGX_ILP_AGX3B_GRANULE_HALVES) {
            /* A 4+ sample SFU block already sitting in the top margin of the
             * 48-half granule (44..48 halves) has no headroom left to hoist
             * four samples inside 48 halves; cap #1293 and both retries at
             * peak so RA stays inside the 48-half granule instead of jumping
             * to 72 halves, while smaller blocks (peak < 44) keep #1293's
             * occupancy-step hoisting. */
            agx3b_cap = MIN2(agx3b_frag_cap, peak);
            agx3b_fwd =
               MIN2(AGX_ILP_FS_SAMPLE_HALVES, AGX_ILP_AGX3B_SAMPLE_GRANULE_FWD);
         }
         const signed agx3b_strict_slack =
            agx3b_cap > peak ? MIN2(slack, agx3b_cap - peak) : 0;
         bool scheduled = false;
         const bool m5_fragment_loop_samples =
            in_loop[block->index] && m5_fragment_loop_ilp;
         const bool m5_small_sample_zero_growth =
            m5_sfu_only && !m5_frag_dense_subpeak &&
            ilp_block_sfu_ops(block, false) < 3;
         if (m5_fragment_ilp && !ilp_block_has_discard_or_zs(block)) {
            const signed ra_peak =
               ra_size16 ? ilp_block_ra_demand(ctx, block, ra_size16, memctx)
                         : 0;
            const signed m5_eff_ra_cap =
               (m5_frag_has_headroom && !m5_frag_dense_subpeak)
                  ? m5_ra_cap
                  : m5_frag_subpeak_cap;
            const signed m5_eff_slack =
               (!m5_small_sample_zero_growth && m5_eff_ra_cap > ra_peak &&
                m5_strict_slack > 0)
                  ? MIN2(m5_strict_slack, m5_eff_ra_cap - ra_peak)
                  : 0;
            if (m5_eff_slack > 0 && ra_size16) {
               unsigned pbr_device_loads = 0;
               ilp_block_compute_loads(block, &pbr_device_loads);
               if (m5_frag_has_headroom && !m5_frag_dense_subpeak &&
                   !m5_fragment_loop_samples) {
                  if (pbr_device_loads >= 2) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, m5_eff_slack, m5_ra_cap, ra_size16,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, true, false, false,
                        false, true, false, false, false, true, false,
                        &dag_state);
                  }
                  if (!scheduled) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, m5_eff_slack, m5_ra_cap, ra_size16,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                        false, true, false, false, false, true, false,
                        &dag_state);
                  }
               }
               if (!scheduled) {
                  static const unsigned windows[] = {6, 4, 3, 2};
                  const uint8_t *step_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  const signed step_ra_peak =
                     ilp_block_ra_demand(ctx, block, step_sizes, memctx);
                  const signed m5_step_cap =
                     (m5_frag_has_headroom && !m5_frag_dense_subpeak)
                        ? m5_frag_step_cap
                        : m5_frag_subpeak_cap;
                  const signed m5_step_slack =
                     m5_step_cap > step_ra_peak
                        ? MIN2(m5_eff_slack, m5_step_cap - step_ra_peak)
                        : 0;
                  if (m5_step_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                     const bool loop_chained =
                        m5_fragment_loop_samples && pbr_device_loads >= 2 &&
                        ilp_block_has_chained_loads(ctx, block, memctx, true);
                     if (pbr_device_loads >= 2) {
                        for (unsigned w = 0;
                             w < ARRAY_SIZE(windows) && !scheduled;
                             ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, m5_step_slack, m5_step_cap,
                              step_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                              windows[w], false, true, true, false, false, true,
                              loop_chained, false, false, true, false,
                              &dag_state);
                        }
                     }

                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, m5_step_slack, m5_step_cap,
                           step_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                           windows[w], false, false, true, false, false, true,
                           false, false, false, true, false, &dag_state);
                     }
                  }
               }
            }
            if (!scheduled && ra_size16 && !ctx->ra_budget_cut &&
                samples >= 2 && !ctx->any_interlock &&
                !ilp_block_has_wait_pix_before_sample(block)) {
               /* Even when a block's peak sits within the occupancy-step margin
                * (zeroing growth headroom) or another block in the shader
                * spills, genuinely sub-peak regions can still batch independent
                * texture samples (and co-located device loads) and interleave
                * SFU/ALU chains at zero modeled register growth (after <=
                * before and ra_after <= step_ra_peak). Keep spilling and
                * near-budget blocks in pressure order. */
               const uint8_t *step_sizes =
                  frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
               const signed step_ra_peak =
                  ilp_block_ra_demand(ctx, block, step_sizes, memctx);
               const signed max_zero_growth_ra =
                  m5_frag_dense_subpeak
                     ? MIN2((signed)dense_cap_val,
                            file_budget - AGX_ILP_M5_OCCUPANCY_MARGIN)
                     : (m5_frag_spilling ? file_budget - AGX_ILP_M5_LOAD_HEADROOM
                                         : file_budget);
               if (step_ra_peak > 0 && step_ra_peak <= max_zero_growth_ra) {
                  static const unsigned windows[] = {6, 4, 3, 2};
                  unsigned zg_device_loads = 0;
                  ilp_block_compute_loads(block, &zg_device_loads);
                  if (zg_device_loads >= 2 && !ilp_block_writes_memory(block)) {
                     for (unsigned w = 0; w < ARRAY_SIZE(windows) && !scheduled;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, 0, step_ra_peak, step_sizes, false,
                           true, AGX_ILP_FS_SAMPLE_HALVES, windows[w], false,
                           true, true, false, false, true, false, false, false,
                           true, false, &dag_state);
                     }
                  }
                  for (unsigned w = 0; w < ARRAY_SIZE(windows) && !scheduled;
                       ++w) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, 0, step_ra_peak, step_sizes, false,
                        true, AGX_ILP_FS_SAMPLE_HALVES, windows[w], false,
                        false, true, false, false, true, false, false, false,
                        true, false, &dag_state);
                  }
               }
            }
         } else if (agx3b_fragment && !agx3b_wait_pix_interlock &&
                    !ilp_block_has_discard_or_zs(block)) {
            const signed ra_peak =
               ra_size16 ? ilp_block_ra_demand(ctx, block, ra_size16, memctx) : 0;
            const bool agx3b_subpeak_mode =
               agx3b_fragment_ilp && agx3b_frag_subpeak_cap > 0 &&
               (agx3b_cap <= 0 || agx3b_ra_cap <= 0 ||
                agx3b_frag_dense_subpeak);
            const bool agx3b_dense_trial =
               agx3b_frag_dense_subpeak && !agx3b_frag_spilling;
            const signed eff_ra_cap =
               agx3b_subpeak_mode
                  ? agx3b_frag_subpeak_cap
                  : (agx3b_sfu_block &&
                     peak >= AGX_ILP_AGX3B_SAMPLE_GRANULE_CAP &&
                     peak <= AGX_ILP_AGX3B_GRANULE_HALVES
                        ? MIN2(agx3b_ra_cap, ra_peak)
                        : agx3b_ra_cap);
            const signed eff_occ_cap =
               agx3b_subpeak_mode ? agx3b_frag_subpeak_cap : agx3b_cap;
            const signed eff_strict_slack =
               agx3b_subpeak_mode
                  ? (eff_occ_cap > peak ? eff_occ_cap - peak : 0)
                  : agx3b_strict_slack;
            const bool agx3b_small_sample_zero_growth =
               agx3b_sfu_only && ilp_block_sfu_ops(block, false) < 3;
            const signed agx3b_eff_slack =
               (!agx3b_small_sample_zero_growth && eff_ra_cap > ra_peak)
                  ? MIN2(eff_strict_slack, eff_ra_cap - ra_peak)
                  : 0;
            if (agx3b_eff_slack > 0 && ra_size16) {
               unsigned pbr_device_loads = 0;
               ilp_block_compute_loads(block, &pbr_device_loads);
               if (!agx3b_fragment_loop_samples && !agx3b_subpeak_mode) {
                  if (pbr_device_loads >= 2) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx3b_eff_slack, eff_ra_cap, ra_size16,
                        false, true, agx3b_fwd, AGX_ILP_FS_HOIST_SAMPLES, false,
                        true, false, false, false, true, false, false, false,
                        true, false, &dag_state);
                  }
                  if (!scheduled) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx3b_eff_slack, eff_ra_cap, ra_size16,
                        false, true, agx3b_fwd, AGX_ILP_FS_HOIST_SAMPLES, false,
                        false, false, false, false, true, false, false, false,
                        true, false, &dag_state);
                  }
               }
               if (!scheduled) {
                  static const unsigned windows_default[] = {6, 4, 3, 2, 1};
                  static const unsigned windows_dense[] = {6, 4, 3, 2};
                  const unsigned *windows =
                     agx3b_dense_trial ? windows_dense : windows_default;
                  const unsigned nwindows =
                     agx3b_dense_trial ? ARRAY_SIZE(windows_dense)
                                       : ARRAY_SIZE(windows_default);
                  const uint8_t *step_sizes =
                     frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                  const signed step_ra_peak =
                     ilp_block_ra_demand(ctx, block, step_sizes, memctx);
                  const signed agx3b_step_cap =
                     (eff_occ_cap > 0 && eff_ra_cap > 0)
                        ? MIN2(eff_ra_cap, eff_occ_cap)
                        : 0;
                  const signed agx3b_step_slack =
                     agx3b_step_cap > step_ra_peak
                        ? MIN2(agx3b_eff_slack, agx3b_step_cap - step_ra_peak)
                        : 0;
                  const signed min_headroom =
                     (agx3b_fragment_loop_samples && samples == 1)
                        ? 2
                        : AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
                  if (agx3b_step_slack >= min_headroom) {
                     const bool loop_chained =
                        agx3b_fragment_loop_samples && pbr_device_loads >= 2 &&
                        ilp_block_has_chained_loads(ctx, block, memctx, true);
                     if (pbr_device_loads >= 2) {
                        for (unsigned w = 0; w < nwindows && !scheduled; ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, agx3b_step_slack,
                              agx3b_step_cap, step_sizes, false, true,
                              agx3b_fwd, windows[w], false, true, true, false,
                              false, true, loop_chained, false, false, true,
                              false, &dag_state);
                        }
                     }
                     if (samples >= 2 || !agx3b_dense_trial) {
                        for (unsigned w = 0; w < nwindows && !scheduled; ++w) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, agx3b_step_slack,
                              agx3b_step_cap, step_sizes, false, true,
                              agx3b_fwd, windows[w], false, false, true, false,
                              false, true, false, false, false, true, false,
                              &dag_state);
                           if (!scheduled && agx3b_dense_trial) {
                              scheduled = ilp_schedule_block_drain(
                                 ctx, block, memctx, native_uniforms,
                                 alu_latency, 16 * alu_latency,
                                 agx3b_step_slack, agx3b_step_cap, step_sizes,
                                 false, true, agx3b_fwd, windows[w], false,
                                 false, true, false, false, true, false, false,
                                 false, true, false, &dag_state);
                           }
                           if (!scheduled && agx3b_dense_trial) {
                              scheduled = ilp_schedule_block_drain(
                                 ctx, block, memctx, native_uniforms,
                                 alu_latency, 16 * alu_latency,
                                 agx3b_step_slack, agx3b_step_cap, step_sizes,
                                 false, true, agx3b_fwd, windows[w], false,
                                 false, true, false, false, false, false, false,
                                 false, true, false, &dag_state);
                           }
                        }
                     } else if (agx3b_fragment_loop_samples && samples == 1) {
                        if (pbr_device_loads >= 2 && !scheduled) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, agx3b_step_slack,
                              agx3b_step_cap, step_sizes, false, true,
                              agx3b_fwd, 1, false, true, true, false, false,
                              true, loop_chained, false, false, true, false,
                              &dag_state);
                        }
                        if (!scheduled) {
                           scheduled = ilp_schedule_block(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, agx3b_step_slack,
                              agx3b_step_cap, step_sizes, false, true,
                              agx3b_fwd, 1, false, false, true, false, false,
                              true, false, false, false, true, false,
                              &dag_state);
                        }
                     }
                  }
               }
            }
            if (!scheduled && ra_size16 && !ctx->ra_budget_cut &&
                (samples >= 2 ||
                 (agx3b_frag_dense_subpeak && agx3b_fragment_loop_samples &&
                  samples == 1)) &&
                !ctx->any_interlock &&
                !ilp_block_has_wait_pix_before_sample(block)) {
               const uint8_t *step_sizes =
                  frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
               const signed step_ra_peak =
                  ilp_block_ra_demand(ctx, block, step_sizes, memctx);
               const signed agx3b_zg_limit =
                  agx3b_frag_dense_subpeak
                     ? MIN2((signed)dense_cap_val,
                            MIN2(file_budget - AGX_ILP_M5_OCCUPANCY_MARGIN,
                                 agx3b_frag_max))
                     : (agx3b_frag_spilling
                           ? agx3b_frag_budget - AGX_ILP_M5_LOAD_HEADROOM
                           : agx3b_frag_max);
               if (step_ra_peak > 0 && agx3b_zg_limit > 0 &&
                   step_ra_peak <= agx3b_zg_limit &&
                   (agx3b_frag_spilling || agx3b_frag_dense_subpeak ||
                    program_ra_peak <= agx3b_frag_max)) {
                  static const unsigned windows[] = {6, 4, 3, 2};
                  unsigned zg_device_loads = 0;
                  ilp_block_compute_loads(block, &zg_device_loads);
                  if (zg_device_loads >= 2 &&
                      !ilp_block_writes_memory(block)) {
                     for (unsigned w = 0; w < ARRAY_SIZE(windows) && !scheduled;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, 0, step_ra_peak, step_sizes, false,
                           true, agx3b_fwd, windows[w], false, true, true,
                           false, false, true, false, false, false, true, false,
                           &dag_state);
                     }
                  }
                  if (samples >= 2) {
                     for (unsigned w = 0; w < ARRAY_SIZE(windows) && !scheduled;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, 0, step_ra_peak, step_sizes, false,
                           true, agx3b_fwd, windows[w], false, false, true,
                           false, false, true, false, false, false, true, false,
                           &dag_state);
                        if (!scheduled && agx3b_dense_trial) {
                           scheduled = ilp_schedule_block_drain(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, 0, step_ra_peak, step_sizes,
                              false, true, agx3b_fwd, windows[w], false, false,
                              true, false, false, true, false, false, false,
                              true, false, &dag_state);
                        }
                        if (!scheduled && agx3b_dense_trial) {
                           scheduled = ilp_schedule_block_drain(
                              ctx, block, memctx, native_uniforms, alu_latency,
                              16 * alu_latency, 0, step_ra_peak, step_sizes,
                              false, true, agx3b_fwd, windows[w], false, false,
                              true, false, false, false, false, false, false,
                              true, false, &dag_state);
                        }
                     }
                  }
               }
            }
            if (!scheduled && agx3b_sfu_block) {
               /* When full ALU+sample interleaving exceeds the shader's
                * register cap or has zero slack above peak (e.g. large
                * multi-sample deferred lighting), fall back to unit ALU
                * latency with hard cap agx3b_cap so post-sample SFU chains
                * still interleave strictly inside the applicable bound. */
               scheduled = ilp_schedule_block(
                  ctx, block, memctx, native_uniforms, 1, 16,
                  agx3b_strict_slack, agx3b_cap, size16, false, true, agx3b_fwd,
                  AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false, false,
                  true, false, false, false, false, false, &dag_state);
            }
         } else if (agx2_fragment_ilp && !ctx->any_interlock &&
                    !ilp_block_has_wait_pix_before_sample(block) &&
                    !ilp_block_has_discard_or_zs(block) && ra_size16) {
            const uint8_t *step_sizes =
               frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
            const signed step_ra_peak =
               ilp_block_ra_demand(ctx, block, step_sizes, memctx);
            const signed eff_cap =
               agx2_step_cap > 0 ? agx2_step_cap : agx2_subpeak_cap;
            const signed agx2_step_slack =
               (eff_cap > step_ra_peak && eff_cap > peak)
                  ? MIN2(eff_cap - step_ra_peak, eff_cap - peak)
                  : 0;
            static const unsigned windows[] = {6, 4, 3, 2};
            if (agx2_step_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
               unsigned pbr_device_loads = 0;
               ilp_block_compute_loads(block, &pbr_device_loads);
               if (!in_loop[block->index] && agx2_step_cap > 0 &&
                   samples <= 16u) {
                  /* Mirror AGX3B/M5 straight-line sample hoisting first so
                   * multi-tap scalar filters (e.g. 9-tap 3x3 shadow PCF) issue
                   * the full tap run back-to-back within the static occupancy
                   * tier (<= 16 ops across AGX2's 2 scoreboard slots), falling
                   * back to the windowed in-flight ladder when wider samples
                   * would exceed agx2_step_cap. */
                  if (pbr_device_loads >= 2 &&
                      samples + pbr_device_loads <= 16u) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx2_step_slack, eff_cap, step_sizes,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, true, false, false,
                        false, true, false, false, false, true, false,
                        &dag_state);
                  }
                  if (!scheduled) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx2_step_slack, eff_cap, step_sizes,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                        false, true, false, false, false, true, false,
                        &dag_state);
                  }
               }
               if (!scheduled) {
                  const bool loop_chained =
                     in_loop[block->index] && pbr_device_loads >= 2 &&
                     ilp_block_has_chained_loads(ctx, block, memctx, true);
                  if (pbr_device_loads >= 2) {
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled; ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, agx2_step_slack, eff_cap,
                           step_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                           windows[w], false, true, true, false, false, true,
                           loop_chained, false, false, true, false, &dag_state);
                     }
                  }
                  for (unsigned w = 0; w < ARRAY_SIZE(windows) && !scheduled;
                       ++w) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, agx2_step_slack, eff_cap, step_sizes,
                        false, true, AGX_ILP_FS_SAMPLE_HALVES, windows[w],
                        false, false, true, false, false, true, false, false,
                        false, true, false, &dag_state);
                  }
               }
            }
            if (!scheduled && !in_loop[block->index] && samples >= 2 &&
                step_ra_peak > 0 &&
                program_ra_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= AGX_NUM_REGS &&
                step_ra_peak < AGX_NUM_REGS - AGX_ILP_M5_OCCUPANCY_MARGIN) {
               for (unsigned w = 0; w < ARRAY_SIZE(windows) && !scheduled;
                    ++w) {
                  scheduled = ilp_schedule_block(
                     ctx, block, memctx, native_uniforms, alu_latency,
                     16 * alu_latency, 0, step_ra_peak, step_sizes, false, true,
                     AGX_ILP_FS_SAMPLE_HALVES, windows[w], false, false, true,
                     false, false, true, false, false, false, true, false,
                     &dag_state);
               }
            }
         }
         if (!scheduled && !agx3b_sfu_only && !m5_sfu_only && !agx2_sfu_only &&
             !agx3b_wait_pix_interlock && !agx2_wait_pix_interlock) {
            const bool agx3_frag = agx3b_fragment || m5_fragment;
            const signed agx3_ra_peak =
               agx3_frag && ra_size16
                  ? ilp_block_ra_demand(ctx, block, ra_size16, memctx)
                  : 0;
            const signed agx3_ra_cap =
               (m5_fragment_ilp && !m5_frag_has_headroom)
                  ? m5_frag_subpeak_cap
                  : (m5_fragment ? m5_ra_cap : agx3b_ra_cap);
            const signed agx3_raw_slack =
               m5_fragment ? m5_strict_slack : agx3b_strict_slack;
            const signed agx3_fb_slack =
               agx3_ra_cap > agx3_ra_peak
                  ? MIN2(agx3_raw_slack, agx3_ra_cap - agx3_ra_peak)
                  : 0;
            const signed fallback_slack =
               agx3_frag ? agx3_fb_slack : slack;
            const signed fallback_cap =
               agx3_frag ? agx3_ra_cap : 0;
            const uint8_t *fallback_sizes =
               agx3_frag ? ra_size16 : NULL;
            if (!agx3_frag ||
                (fallback_sizes && fallback_cap > 0 && fallback_slack > 0)) {
               if (m5_fragment_ilp) {
                  if (m5_frag_has_headroom && !m5_fragment_loop_samples) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, fallback_slack, fallback_cap,
                        fallback_sizes, false, true, AGX_ILP_FS_SAMPLE_HALVES,
                        AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                        false, false, false, false, false, true, false,
                        &dag_state);
                  }
                  if (!scheduled) {
                     const uint8_t *fb_step_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : fallback_sizes;
                     const signed fb_step_peak =
                        ilp_block_ra_demand(ctx, block, fb_step_sizes, memctx);
                     const signed fb_cap =
                        m5_frag_has_headroom ? m5_frag_step_cap
                                             : m5_frag_subpeak_cap;
                     const signed fb_slack =
                        fb_cap > fb_step_peak
                           ? MIN2(fallback_slack, fb_cap - fb_step_peak)
                           : 0;
                     static const unsigned windows[] = {6, 4, 3, 2};
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled &&
                          fb_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, fb_slack, fb_cap, fb_step_sizes,
                           false, true, AGX_ILP_FS_SAMPLE_HALVES, windows[w],
                           false, false, true, false, false, false, false,
                           false, false, true, false, &dag_state);
                     }
                  }
               } else if (agx3b_fragment_ilp) {
                  if (!agx3b_fragment_loop_samples) {
                     scheduled = ilp_schedule_block(
                        ctx, block, memctx, native_uniforms, alu_latency,
                        16 * alu_latency, fallback_slack, fallback_cap,
                        fallback_sizes, false, true, agx3b_fwd,
                        AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                        false, false, false, false, false, true, false,
                        &dag_state);
                  }
                  if (!scheduled) {
                     const uint8_t *fb_step_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : fallback_sizes;
                     const signed fb_step_peak =
                        ilp_block_ra_demand(ctx, block, fb_step_sizes, memctx);
                     const signed fb_cap =
                        (agx3b_cap > 0 && fallback_cap > 0)
                           ? MIN2(fallback_cap, agx3b_cap)
                           : 0;
                     const signed fb_slack =
                        fb_cap > fb_step_peak
                           ? MIN2(fallback_slack, fb_cap - fb_step_peak)
                           : 0;
                     static const unsigned windows[] = {6, 4, 2};
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled &&
                          fb_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, fb_slack, fb_cap, fb_step_sizes,
                           false, true, agx3b_fwd, windows[w], false, false,
                           true, false, false, false, false, false, false, true,
                           false, &dag_state);
                     }
                  }
               } else if (agx2_fragment_ilp) {
                  if (ra_size16) {
                     const uint8_t *fb_step_sizes =
                        frag_step_ra_size16 ? frag_step_ra_size16 : ra_size16;
                     const signed fb_step_peak =
                        ilp_block_ra_demand(ctx, block, fb_step_sizes, memctx);
                     const signed fb_cap =
                        agx2_step_cap > 0 ? agx2_step_cap : agx2_subpeak_cap;
                     const signed fb_slack =
                        (fb_cap > fb_step_peak && fb_cap > peak)
                           ? MIN2(fb_cap - fb_step_peak, fb_cap - peak)
                           : 0;
                     if (!in_loop[block->index] && agx2_step_cap > 0 &&
                         samples <= 16u &&
                         fb_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, fb_slack, fb_cap, fb_step_sizes,
                           false, true, AGX_ILP_FS_SAMPLE_HALVES,
                           AGX_ILP_FS_HOIST_SAMPLES, false, false, false, false,
                           false, false, false, false, false, true, false,
                           &dag_state);
                     }
                     static const unsigned windows[] = {6, 4, 3, 2};
                     for (unsigned w = 0;
                          w < ARRAY_SIZE(windows) && !scheduled &&
                          fb_slack >= AGX_ILP_M5_FRAG_SAMPLE_MIN_HEADROOM;
                          ++w) {
                        scheduled = ilp_schedule_block(
                           ctx, block, memctx, native_uniforms, alu_latency,
                           16 * alu_latency, fb_slack, fb_cap, fb_step_sizes,
                           false, true, AGX_ILP_FS_SAMPLE_HALVES, windows[w],
                           false, false, true, false, false, false, false,
                           false, false, true, false, &dag_state);
                     }
                  }
               } else {
                  ilp_schedule_block(ctx, block, memctx, native_uniforms,
                                     alu_latency, 16 * alu_latency, fallback_slack,
                                     fallback_cap, fallback_sizes, false, true,
                                     AGX_ILP_FS_SAMPLE_HALVES,
                                     AGX_ILP_FS_HOIST_SAMPLES, false, false, false,
                                     false, false, false, false, false, false,
                                     agx3_frag, false, &dag_state);
               }
            }
         }
      } else if (!in_loop[block->index] && !ctx->is_preamble &&
                 ctx->stage == MESA_SHADER_FRAGMENT &&
                 ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                 !ilp_block_has_memory(block) && !ordered_memory &&
                 !ilp_block_has_wait_pix_or_zs(block) &&
                 ilp_block_sfu_ops(block, true) >= 2) {
         if (!agx3b_frag_cap_ready) {
            agx3b_frag_cap = agx_ilp_agx3b_fragment_cap(
               ctx, &size16, memctx, &agx3b_frag_program_peak);
            agx3b_frag_cap_ready = true;
         }
         if (size16 && agx3b_frag_cap > 0) {
            /* Preserve the 48-half and 96-half register allocation granules
             * when the shader already fits within them, and enforce both the
             * granule cap and the 16-half relative growth bound
             * simultaneously. */
            signed granule_cap = agx3b_frag_cap;
            if (agx3b_frag_program_peak <= 48) {
               granule_cap =
                  agx3b_frag_program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= 48
                     ? MIN2(granule_cap, 48 - AGX_ILP_M5_OCCUPANCY_MARGIN)
                     : 0;
            } else if (agx3b_frag_program_peak <= 96) {
               granule_cap =
                  agx3b_frag_program_peak + AGX_ILP_M5_OCCUPANCY_MARGIN <= 96
                     ? MIN2(granule_cap, 96 - AGX_ILP_M5_OCCUPANCY_MARGIN)
                     : 0;
            }
            const signed peak = ilp_block_peak(ctx, block, size16, memctx);
            if (granule_cap > peak) {
               const signed sfu_cap = MIN2(granule_cap, peak + 16);
               const signed sfu_slack = sfu_cap - peak;
               ilp_schedule_block(ctx, block, memctx, native_uniforms,
                                  alu_latency, 4 * alu_latency, sfu_slack,
                                  sfu_cap, size16, false, false, 0, 0,
                                  false, false, false, false, false, false,
                                  false, true, false, false, false, &dag_state);
            }
         }
      } else if (!in_loop[block->index] && ctx->is_preamble) {
         /* A constant program's device loads are mostly independent, but the
          * pressure schedule places each right before its uniform store, so
          * the program waits on one load at a time: 85 loads with about 50
          * separate waits in Subnautica's scene fragment. Apple's constant
          * programs issue their loads in batches of up to about twenty before
          * storing. Its registers are counted separately from the main
          * program's (preshader_register_count), so pressure is bounded only
          * to keep allocation comfortably inside the file.
          *
          * On static-register-split compute shaders (AGX2, AGX3D), the split
          * caps preamble registers to
          * agx_max_registers_for_occupancy(threads_per_workgroup) (104 halves
          * at 1024 threads); stay strictly under that limit so preambles never
          * spill into legacy scratch. */
         signed cprog_cap = AGX_ILP_CPROG_HALVES;
         signed cprog_slack = AGX_ILP_SLACK;
         if (is_agx3 && !ctx->key->dev.emit_agx3d) {
            /* Keep the same 64-half RA headroom below the physical register
             * file on larger dynamic-allocation files (252h on AGX3C vs 192h
             * on AGX3B) so wide constant programs parallelize without
             * spilling. */
            signed arch_cap = (signed)agx3_register_budget(ctx) - 64;
            if (arch_cap > cprog_cap)
               cprog_cap = arch_cap;
         }
         if ((!is_agx3 || ctx->key->dev.emit_agx3d) &&
             mesa_shader_stage_is_compute(ctx->stage)) {
            signed static_cap = ilp_static_compute_cap(ctx);
            if (static_cap < cprog_cap) {
               cprog_cap = static_cap;
               cprog_slack = 0;
            }
         }
         if (cprog_cap > 16) {
            const bool has_indep_loads =
               has_independent_load_candidate(block);
            const struct {
               signed fwd;
               bool drain;
            } cprog_tries[] = {
               {cprog_cap - 16, false},
               {has_indep_loads ? cprog_cap - 16 : 0, true},
               {(has_indep_loads && cprog_cap > 40) ? cprog_cap - 32 : 0, true},
               {(has_indep_loads && cprog_cap > 56) ? cprog_cap / 2 : 0, true},
            };
            bool scheduled = false;
            for (unsigned i = 0; i < ARRAY_SIZE(cprog_tries) && !scheduled;
                 ++i) {
               if (cprog_tries[i].fwd <= 0)
                  continue;
               scheduled = ilp_schedule_block_with_width(
                  ctx, block, memctx, native_uniforms, alu_latency,
                  16 * alu_latency, cprog_slack, cprog_cap, size16, false, true,
                  cprog_tries[i].fwd, 0, false, false, false, false, false,
                  false, has_indep_loads, false, false, false, false, 0, false,
                  cprog_tries[i].drain, &dag_state);
            }
            if (scheduled)
               block->no_hoist_loads = true;
         }
      }
   }

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

#ifndef NDEBUG
   if (dag_state.tile_bank_ready && !dag_state.tile_bank_oom &&
       dag_state.tile_width) {
      assert(dag_state.tile_bank == agx3_tile_store_bank(ctx));
      assert(dag_state.tile_reserved == agx_reserved_registers(ctx));
   }
   if (compute_file_budget > 0)
      assert(compute_file_budget == (signed)agx3_register_budget(ctx));
   if (sampled_cap_ready) {
      unsigned check_level = ctx->sampled_cap_level;
      assert(sampled_cap_cached ==
             agx_sampled_compute_cap_for_ctx(ctx, &check_level));
      assert(sampled_cap_level_cached == check_level);
   }
#endif

   if (dag_state.last_write)
      util_dynarray_fini(&dag_state.touched_writes);
   free(dag_state.last_write);
   free(dag_state.tile_width);
   free(dag_state.preload_mask);
   ralloc_free(memctx);
}

/* Maximum number of instructions a load may hoist across by default. */

static bool
hoist_uniform_store_conflict(const agx_instr *store, const agx_instr *instr)
{
   if (store->src[1].type != AGX_INDEX_IMMEDIATE)
      return true;

   unsigned lo = store->src[1].value, hi = lo + 16;

   agx_foreach_src(instr, s) {
      agx_index src = instr->src[s];
      if (src.type != AGX_INDEX_UNIFORM)
         continue;

      unsigned src_lo = src.value, src_hi = src_lo + agx_index_size_16(src);
      if (src_lo < hi && lo < src_hi)
         return true;
   }

   return false;
}

/* Compute the comparable byte interval [start, end) of a non-coherent device
 * load relative to its base (plus optional SSA/physical index). Returns false
 * when the format, mask, or immediate shift is outside the comparable domain. */
bool
agx3_device_load_byte_range(const agx_instr *I, int64_t *start_out,
                            int64_t *end_out, unsigned *total_shift_out)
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

   if (!I->mask || (I->mask & ~0xfu))
      return false;

   const unsigned shift =
      (unsigned)I->shift + (I->memory_index_is_bytes ? 0 : w);
   const unsigned elem_bytes = 1u << w;
   const unsigned span = (unsigned)util_last_bit(I->mask) * elem_bytes;

   int64_t start;
   if (I->src[1].type == AGX_INDEX_IMMEDIATE) {
      if (I->src[1].abs || I->src[1].neg || I->src[1].memory ||
          (I->src[1].value && shift >= 16))
         return false;
      start = ((int64_t)I->src[1].value << (I->src[1].value ? shift : 0)) +
              I->memory_byte_offset;
   } else if ((I->src[1].type == AGX_INDEX_NORMAL ||
               I->src[1].type == AGX_INDEX_REGISTER) &&
              !I->src[1].memory) {
      start = I->memory_byte_offset;
   } else {
      return false;
   }

   *start_out = start;
   *end_out = start + span;
   *total_shift_out = shift;
   return true;
}

/* True when non-coherent load A accesses strictly lower, non-overlapping bytes
 * than non-coherent load B from the same base/index, so placing A before B
 * forms an ascending pair that needs no AGX3 scoreboard wait. */
bool
agx3_device_load_strictly_below(const agx_instr *A, const agx_instr *B)
{
   if (!agx_is_equiv(A->src[0], B->src[0]))
      return false;

   int64_t a_start, a_end, b_start, b_end;
   unsigned a_shift, b_shift;
   if (!agx3_device_load_byte_range(A, &a_start, &a_end, &a_shift) ||
       !agx3_device_load_byte_range(B, &b_start, &b_end, &b_shift))
      return false;

   if (A->src[1].type != B->src[1].type)
      return false;

   if ((A->src[1].type == AGX_INDEX_NORMAL ||
        A->src[1].type == AGX_INDEX_REGISTER) &&
       (A->src[1].value != B->src[1].value ||
        A->src[1].size != B->src[1].size ||
        A->src[1].abs != B->src[1].abs ||
        A->src[1].neg != B->src[1].neg ||
        a_shift != b_shift))
      return false;

   return a_end <= b_start;
}

static unsigned
agx_instr_dest_halves(const agx_instr *I)
{
   unsigned halves = 0;
   agx_foreach_ssa_dest(I, d)
      halves += agx_index_size_16(I->dest[d]);
   return halves;
}

static bool
agx3_device_load_disjoint(const agx_instr *A, const agx_instr *B)
{
   if (!agx_is_equiv(A->src[0], B->src[0]))
      return false;

   int64_t a_start, a_end, b_start, b_end;
   unsigned a_shift, b_shift;
   if (!agx3_device_load_byte_range(A, &a_start, &a_end, &a_shift) ||
       !agx3_device_load_byte_range(B, &b_start, &b_end, &b_shift))
      return false;

   if (A->src[1].type != B->src[1].type)
      return false;

   if ((A->src[1].type == AGX_INDEX_NORMAL ||
        A->src[1].type == AGX_INDEX_REGISTER) &&
       (A->src[1].value != B->src[1].value ||
        A->src[1].size != B->src[1].size ||
        A->src[1].abs != B->src[1].abs ||
        A->src[1].neg != B->src[1].neg ||
        a_shift != b_shift))
      return false;

   return a_end <= b_start || b_end <= a_start;
}

static bool
hoist_can_cross(const agx_instr *P, const agx_instr *instr, bool agx3,
                bool keep_other_base_order, bool allow_narrow_cross_wide)
{
   /* A barrier with global memory modes becomes memory_barrier followed by
    * threadgroup_barrier. The memory_barrier alone cannot order a load after
    * it: until the rendezvous, other invocations may not have stored yet. So
    * only a load of memory that nothing writes may cross threadgroup_barrier,
    * as in agx_insert_waits. */
   if (P->op == AGX_OPCODE_THREADGROUP_BARRIER)
      return instr->op != AGX_OPCODE_TEXTURE_SAMPLE &&
             instr->op != AGX_OPCODE_TEXTURE_LOAD &&
             instr->op != AGX_OPCODE_IMAGE_LOAD &&
             instr->op != AGX_OPCODE_LOCAL_LOAD &&
             (instr->op != AGX_OPCODE_DEVICE_LOAD ||
              instr->memory_can_reorder);
   if (P->op == AGX_OPCODE_LOCAL_LOAD || P->op == AGX_OPCODE_LOCAL_STORE)
      return instr->op != AGX_OPCODE_LOCAL_LOAD;
   if (P->op == AGX_OPCODE_ST_VARY)
      return true;

   /* On AGX3, same-base non-coherent loads stay in ascending address order so
    * scoreboard assignment can keep them in flight together without waits: a
    * strictly lower disjoint load may cross a higher one (turning descending
    * into ascending), while higher/overlapping/incomparable loads stay behind.
    * Non-same-base loads also stay behind earlier loads so hoisting a sequence
    * of loads (e.g. separate bounds-checked pointers) preserves earliest-use
    * issue order instead of reversing it.
    *
    * In narrow-first pass 0, narrow loads (<= 4 halves, e.g. bindless texture
    * descriptors or index words) may cross wide (> 4-half) non-coherent loads
    * when their addresses are distinct-base or disjoint, so texture fetches
    * batch ahead of wide vector loads and kill shared coord/grad vectors early. */
   if (P->op == AGX_OPCODE_DEVICE_LOAD) {
      if (P->coherent || instr->op == AGX_OPCODE_LOCAL_LOAD)
         return false;
      if (agx3 && instr->op == AGX_OPCODE_DEVICE_LOAD) {
         if (allow_narrow_cross_wide && agx_instr_dest_halves(P) > 4u &&
             agx_instr_dest_halves(instr) <= 4u) {
            if (!agx_is_equiv(P->src[0], instr->src[0]))
               return true;
            return agx3_device_load_disjoint(instr, P);
         }
         if (agx_is_equiv(P->src[0], instr->src[0]))
            return agx3_device_load_strictly_below(instr, P);
         return !keep_other_base_order;
      }
      return true;
   }

   if (P->op == AGX_OPCODE_UNIFORM_STORE)
      return !hoist_uniform_store_conflict(P, instr);

   /* An M5 fragment program that opens with its coverage word carries the
    * fragment-input entry marker on that read, which the packer places only
    * on the first instruction. */
   if (agx3 && P->op == AGX_OPCODE_GET_SR &&
       (P->sr == AGX_SR_INPUT_SAMPLE_MASK || P->sr == AGX_SR_COVERAGE_MASK))
      return false;

   /* On AGX3 straight-line fragment shaders, pixel-transaction entry is
    * emitted before the first texture sample and must stay after coefficient
    * interpolation. Never hoist a texture/image read across interpolation. */
   if (P->op == AGX_OPCODE_ITER || P->op == AGX_OPCODE_ITERPROJ ||
       P->op == AGX_OPCODE_INTERP_AGX3 ||
       P->op == AGX_OPCODE_RHW_INTERP_AGX3 ||
       P->op == AGX_OPCODE_ITRCOORDS_AGX3 ||
       P->op == AGX_OPCODE_PERSP_MUL_AGX3 ||
       P->op == AGX_OPCODE_PERSP_RCP_AGX3 || P->op == AGX_OPCODE_LDCF) {
      if (instr->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          instr->op == AGX_OPCODE_TEXTURE_LOAD ||
          instr->op == AGX_OPCODE_IMAGE_LOAD)
         return false;
   }

   const struct agx_opcode_info *info = &agx_opcodes_info[P->op];
   return info->schedule_class == AGX_SCHEDULE_CLASS_NONE &&
          info->can_reorder && info->can_eliminate;
}

static bool
hoist_is_pure_addr_producer(const agx_instr *P)
{
   if (P->op == AGX_OPCODE_PHI || P->op == AGX_OPCODE_PRELOAD ||
       P->op == AGX_OPCODE_TEXTURE_SAMPLE ||
       P->op == AGX_OPCODE_TEXTURE_LOAD ||
       P->op == AGX_OPCODE_IMAGE_LOAD ||
       P->op == AGX_OPCODE_ITER || P->op == AGX_OPCODE_ITERPROJ ||
       P->op == AGX_OPCODE_INTERP_AGX3 ||
       P->op == AGX_OPCODE_RHW_INTERP_AGX3 ||
       P->op == AGX_OPCODE_ITRCOORDS_AGX3 ||
       P->op == AGX_OPCODE_PERSP_MUL_AGX3 ||
       P->op == AGX_OPCODE_PERSP_RCP_AGX3 || P->op == AGX_OPCODE_LDCF ||
       P->nr_dests == 0)
      return false;

   const struct agx_opcode_info *info = &agx_opcodes_info[P->op];
   if (info->schedule_class != AGX_SCHEDULE_CLASS_NONE ||
       !info->can_reorder || !info->can_eliminate)
      return false;

   agx_foreach_dest(P, d) {
      if (!agx_is_null(P->dest[d]) && P->dest[d].type != AGX_INDEX_NORMAL)
         return false;
   }

   agx_foreach_src(P, s) {
      if (agx_is_null(P->src[s]))
         continue;
      enum agx_index_type t = P->src[s].type;
      if (t != AGX_INDEX_NORMAL && t != AGX_INDEX_UNIFORM &&
          t != AGX_INDEX_IMMEDIATE)
         return false;
   }

   return true;
}

static bool
hoist_is_explicit_lod_sample(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE &&
          (I->lod_mode == AGX_LOD_MODE_LOD_MIN ||
           I->lod_mode == AGX_LOD_MODE_LOD_MIN_UNIFORM ||
           I->lod_mode == AGX_LOD_MODE_LOD_GRAD ||
           I->lod_mode == AGX_LOD_MODE_LOD_GRAD_MIN);
}

static bool
hoist_is_async_op(const agx_instr *I)
{
   return agx_opcodes_info[I->op].immediates & AGX_IMMEDIATE_SCOREBOARD;
}

/* Maximum number of async memory/texture operations simultaneously in flight
 * in a block. Used on AGX2 RA-capped hoisting so hoisted loads/samples do not
 * exceed AGX_MAX_PENDING (8 per scoreboard slot) and trigger mid-burst waits. */
static unsigned
hoist_block_max_async_in_flight(agx_context *ctx, agx_block *block,
                                const bool *ssa_is_async, void *memctx)
{
   const unsigned live_words = BITSET_WORDS(ctx->alloc);
   BITSET_WORD live_stack[BITSET_WORDS(2048)];
   BITSET_WORD *pending = live_words <= ARRAY_SIZE(live_stack)
                             ? live_stack
                             : ralloc_array(memctx, BITSET_WORD, live_words);
   if (!pending)
      return 0;
   memset(pending, 0, live_words * sizeof(BITSET_WORD));

   unsigned in_flight = 0;
   unsigned max_in_flight = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;

      if (I->op == AGX_OPCODE_MEMORY_BARRIER) {
         memset(pending, 0, live_words * sizeof(BITSET_WORD));
         in_flight = 0;
         continue;
      }

      agx_foreach_ssa_src(I, s) {
         const unsigned v = I->src[s].value;
         if (v < ctx->alloc && BITSET_TEST(pending, v)) {
            BITSET_CLEAR(pending, v);
            assert(in_flight > 0);
            in_flight--;
         }
      }

      if (hoist_is_async_op(I)) {
         bool marked = false;
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v < ctx->alloc && ssa_is_async[v] && !BITSET_TEST(pending, v)) {
               BITSET_SET(pending, v);
               in_flight++;
               marked = true;
               break;
            }
         }
         max_in_flight = MAX2(max_in_flight, marked ? in_flight : in_flight + 1);
      }
   }

   if (pending != live_stack)
      ralloc_free(pending);
   return max_in_flight;
}

#define AGX2_HOIST_MAX_ASYNC_IN_FLIGHT 8u
#define AGX_HOIST_MAX_CHAIN            20u

static bool
agx3_instr_dest_in_bitset(const agx_instr *I, unsigned alloc,
                          const BITSET_WORD *bs)
{
   agx_foreach_ssa_dest(I, d) {
      if (I->dest[d].value < alloc && BITSET_TEST(bs, I->dest[d].value))
         return true;
   }
   return false;
}

static void
agx3_mark_instr_dests(const agx_instr *I, unsigned alloc, BITSET_WORD *bs)
{
   agx_foreach_ssa_dest(I, d) {
      if (I->dest[d].value < alloc)
         BITSET_SET(bs, I->dest[d].value);
   }
}

static bool
agx3_hoist_shared_grad_sample_groups(agx_context *ctx, agx_block *block,
                                     const uint8_t *ra_size16, signed ra_cap,
                                     signed orig_demand, signed prog_ra_peak,
                                     unsigned hoist_window,
                                     bool keep_other_base_order,
                                     const bool *ssa_is_async,
                                     unsigned block_async_cap, void *memctx)
{
   unsigned nr_ins = 0;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I))
         break;
      nr_ins++;
   }
   if (nr_ins < 4u)
      return false;

   agx_instr *ins_stack[256];
   agx_instr **ins =
      nr_ins <= ARRAY_SIZE(ins_stack)
         ? ins_stack
         : ralloc_array(memctx, agx_instr *, nr_ins);
   int32_t *def_pos = ralloc_array(memctx, int32_t, ctx->alloc);
   BITSET_WORD *grouped_def =
      rzalloc_array(memctx, BITSET_WORD, BITSET_WORDS(MAX2(ctx->alloc, 1u)));
   bool *in_union = rzalloc_array(memctx, bool, nr_ins);
   bool *in_sib = rzalloc_array(memctx, bool, nr_ins);
   unsigned *wl = ralloc_array(memctx, unsigned, nr_ins);
   if (!ins || !def_pos || !grouped_def || !in_union || !in_sib || !wl)
      return false;

   /* Never raise demand above the shader's existing global peak on blocks
    * already past ra_cap (peak blocks right on a register-tier edge cannot
    * absorb +2/+4h without overflowing the tier, whereas a demand-neutral
    * subset still overlaps samples inside the loop for free). Sub-peak blocks
    * below prog_ra_peak may absorb up to +4h without raising global peak. */
   const signed group_cap =
      prog_ra_peak > ra_cap
         ? MIN2(prog_ra_peak, MAX2(ra_cap, orig_demand + 4))
         : ra_cap;
   const unsigned scan_limit = hoist_window * 2u;
   bool progress = false;

   for (;;) {
      for (unsigned v = 0; v < ctx->alloc; ++v)
         def_pos[v] = -1;

      unsigned idx = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         ins[idx] = I;
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v < ctx->alloc)
               def_pos[v] = (int32_t)idx;
         }
         idx++;
      }
      assert(idx == nr_ins);

      bool moved_group = false;
      for (unsigned a_pos = 0; a_pos < nr_ins && !moved_group; ++a_pos) {
         agx_instr *A = ins[a_pos];
         if (!ilp_agx3b_is_bank0_grad_sample(A) || A->coherent ||
             agx3_instr_dest_in_bitset(A, ctx->alloc, grouped_def))
            continue;

         unsigned sib_pos[8];
         unsigned nr_sibs = 0;
         unsigned sib_slice_cnt[8];
         unsigned *sib_slices[8];
         memset(in_union, 0, nr_ins * sizeof(*in_union));

         const unsigned end_pos = MIN2(nr_ins, a_pos + scan_limit + 1u);
         for (unsigned s_pos = a_pos + 1u; s_pos < end_pos && nr_sibs < 8u;
              ++s_pos) {
            agx_instr *S = ins[s_pos];
            if (S->op == AGX_OPCODE_THREADGROUP_BARRIER ||
                S->op == AGX_OPCODE_MEMORY_BARRIER || S->coherent)
               break;
            if (agx3_instr_dest_in_bitset(S, ctx->alloc, grouped_def) ||
                !ilp_agx3b_grad_samples_share_bank0(A, S))
               continue;

            /* Collect S's in-block backwards slice strictly after a_pos. */
            memset(in_sib, 0, nr_ins * sizeof(*in_sib));
            unsigned qh = 0, qt = 0;
            bool slice_ok = true;
            agx_foreach_ssa_src(S, s) {
               const unsigned v = S->src[s].value;
               if (v < ctx->alloc && def_pos[v] >= (int32_t)a_pos) {
                  if (def_pos[v] == (int32_t)a_pos) {
                     slice_ok = false;
                     break;
                  }
                  const unsigned p = (unsigned)def_pos[v];
                  if (!in_sib[p]) {
                     in_sib[p] = true;
                     wl[qt++] = p;
                  }
               }
            }
            while (slice_ok && qh < qt) {
               const unsigned p = wl[qh++];
               agx_instr *P = ins[p];
               if (agx3_instr_dest_in_bitset(P, ctx->alloc, grouped_def) ||
                   qt > 24u) {
                  slice_ok = false;
                  break;
               }
               const bool is_narrow_load =
                  P->op == AGX_OPCODE_DEVICE_LOAD && !P->coherent &&
                  agx_instr_dest_halves(P) <= 4u;
               if (!is_narrow_load && !hoist_is_pure_addr_producer(P)) {
                  slice_ok = false;
                  break;
               }
               agx_foreach_ssa_src(P, s) {
                  const unsigned v = P->src[s].value;
                  if (v < ctx->alloc && def_pos[v] >= (int32_t)a_pos) {
                     if (def_pos[v] == (int32_t)a_pos) {
                        slice_ok = false;
                        break;
                     }
                     const unsigned dp = (unsigned)def_pos[v];
                     if (!in_sib[dp]) {
                        in_sib[dp] = true;
                        wl[qt++] = dp;
                     }
                  }
               }
            }
            if (!slice_ok)
               continue;

            /* Verify every instruction in slice(S) and S itself can cross every
             * non-moved instruction strictly between a_pos and its position. */
            for (unsigned p = a_pos + 1u; p <= s_pos && slice_ok; ++p) {
               if (p != s_pos && !in_sib[p])
                  continue;
               agx_instr *M = ins[p];
               for (unsigned x = a_pos + 1u; x < p; ++x) {
                  if (in_sib[x] || in_union[x])
                     continue;
                  bool x_is_prev_sib = false;
                  for (unsigned si = 0; si < nr_sibs; ++si) {
                     if (sib_pos[si] == x) {
                        x_is_prev_sib = true;
                        break;
                     }
                  }
                  if (x_is_prev_sib)
                     continue;
                  if (!hoist_can_cross(ins[x], M, true, keep_other_base_order,
                                       true)) {
                     slice_ok = false;
                     break;
                  }
               }
            }
            if (!slice_ok)
               continue;

            unsigned *slist = qt ? ralloc_array(memctx, unsigned, qt) : NULL;
            if (qt && !slist)
               return progress;
            unsigned sc = 0;
            for (unsigned p = a_pos + 1u; p < s_pos; ++p) {
               if (in_sib[p]) {
                  slist[sc++] = p;
                  in_union[p] = true;
               }
            }
            sib_pos[nr_sibs] = s_pos;
            sib_slices[nr_sibs] = slist;
            sib_slice_cnt[nr_sibs] = sc;
            nr_sibs++;
         }

         if (!nr_sibs)
            continue;

         /* Try largest prefix k = nr_sibs .. 1 whose combined move stays within
          * group_cap, placing each sibling's narrow descriptor slice right
          * before that sibling immediately after A in original ascending order
          * so shared-coord/grad samples issue back-to-back without stacking
          * multiple sibling descriptors live across A. */
         for (unsigned k = nr_sibs; k >= 1u; --k) {
            memset(in_union, 0, nr_ins * sizeof(*in_union));
            for (unsigned si = 0; si < k; ++si) {
               for (unsigned ci = 0; ci < sib_slice_cnt[si]; ++ci)
                  in_union[sib_slices[si][ci]] = true;
            }

            unsigned nr_move = 0;
            for (unsigned p = a_pos + 1u; p < nr_ins; ++p) {
               if (in_union[p])
                  nr_move++;
            }

            /* Skip no-op when all moved instructions are already contiguous
             * immediately after A. */
            const unsigned total_moved = nr_move + k;
            if (sib_pos[k - 1u] == a_pos + total_moved) {
               agx3_mark_instr_dests(A, ctx->alloc, grouped_def);
               for (unsigned si = 0; si < k; ++si)
                  agx3_mark_instr_dests(ins[sib_pos[si]], ctx->alloc,
                                        grouped_def);
               break;
            }

            agx_instr **moved = ralloc_array(memctx, agx_instr *, total_moved);
            struct list_head **orig_next =
               ralloc_array(memctx, struct list_head *, total_moved);
            if (!moved || !orig_next)
               return progress;

            /* Record in original ascending block order so moving preserves
             * relative order among A, slices, and siblings (avoiding stacking
             * multiple sibling descriptors live across A), and reversing
             * restores the exact pre-move doubly linked list. */
            unsigned mi = 0;
            for (unsigned p = a_pos + 1u; p < nr_ins; ++p) {
               bool is_sib = false;
               for (unsigned si = 0; si < k; ++si) {
                  if (sib_pos[si] == p) {
                     is_sib = true;
                     break;
                  }
               }
               if (in_union[p] || is_sib) {
                  moved[mi] = ins[p];
                  orig_next[mi] = ins[p]->link.next;
                  mi++;
               }
            }
            assert(mi == total_moved);

            /* Place each sibling's descriptor slice right before that sibling
             * immediately after A, preserving original ascending order. */
            struct list_head *insert_after = &A->link;
            for (unsigned i = 0; i < total_moved; ++i) {
               agx_instr *M = moved[i];
               agx_remove_instruction(M);
               list_add(&M->link, insert_after);
               insert_after = &M->link;
            }

            const signed new_demand =
               ilp_block_ra_demand(ctx, block, ra_size16, memctx);
            const bool async_ok =
               !ssa_is_async ||
               hoist_block_max_async_in_flight(ctx, block, ssa_is_async,
                                               memctx) <= block_async_cap;
            if (new_demand <= group_cap && async_ok) {
               agx3_mark_instr_dests(A, ctx->alloc, grouped_def);
               for (unsigned si = 0; si < k; ++si)
                  agx3_mark_instr_dests(ins[sib_pos[si]], ctx->alloc,
                                        grouped_def);
               for (unsigned p = a_pos + 1u; p < nr_ins; ++p) {
                  if (in_union[p])
                     agx3_mark_instr_dests(ins[p], ctx->alloc, grouped_def);
               }
               progress = true;
               moved_group = true;
               break;
            }

            /* Restore exact pre-move order in reverse. */
            for (int ri = (int)total_moved - 1; ri >= 0; --ri) {
               agx_remove_instruction(moved[ri]);
               list_addtail(&moved[ri]->link, orig_next[ri]);
            }
         }
      }

      if (!moved_group)
         break;
   }

   return progress;
}

bool
agx_hoist_loads(agx_context *ctx)
{
   const bool agx3 = ctx->key && agx_isa_is_agx3(ctx->key->dev.encoding);
   const bool agx2 = ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2;
   const bool keep_other_base_order =
      agx3 && ctx->stage != MESA_SHADER_VERTEX;
   const bool hoist_tex =
      (agx3 ||
       (agx2 && !(ctx->stage == MESA_SHADER_FRAGMENT && ctx->any_interlock))) &&
      !ctx->is_preamble;
   const bool keep_tex_order =
      hoist_tex && agx3 && ctx->stage != MESA_SHADER_VERTEX;
   const unsigned chain_limit =
      agx3 ? (ctx->stage == MESA_SHADER_VERTEX ? AGX_HOIST_MAX_CHAIN : 8u)
           : 4u;
   bool moved = false;
   const unsigned hoist_window =
      ctx->m5_hoist_window ? ctx->m5_hoist_window : AGX_HOIST_WINDOW;
   ctx->m5_hoist_max_dist = 0;
   const bool agx3b =
      ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B;
   BITSET_WORD *branch_cone_ssa =
      (agx3b && ctx->alloc) ? BITSET_CALLOC(ctx->alloc) : NULL;
   BITSET_WORD *consumed_in_block =
      (agx3b && ctx->alloc) ? BITSET_CALLOC(ctx->alloc) : NULL;
   BITSET_WORD *vtx_from_load =
      (agx3 && ctx->stage == MESA_SHADER_VERTEX && ctx->alloc)
         ? BITSET_CALLOC(ctx->alloc)
         : NULL;
   agx_instr **direct_defs = NULL;

   /* Never let load hoisting undo an explicit occupancy_remat_cap target. */
   unsigned eff_hoist_ra_cap =
      ctx->m5_hoist_ra_cap ? ctx->m5_hoist_ra_cap : ctx->occupancy_remat_cap;
   bool subpeak_only_cap = false;
   bool narrow_first_cap = false;
   if (eff_hoist_ra_cap != AGX_HOIST_RA_CAP_TIER &&
       eff_hoist_ra_cap != AGX_HOIST_RA_CAP_TIER_SAFE &&
       (eff_hoist_ra_cap & AGX_HOIST_RA_CAP_FLAGS)) {
      subpeak_only_cap =
         (eff_hoist_ra_cap & AGX_HOIST_RA_CAP_SUBPEAK_ONLY) != 0;
      narrow_first_cap =
         (eff_hoist_ra_cap & AGX_HOIST_RA_CAP_NARROW_FIRST) != 0;
      eff_hoist_ra_cap &= ~AGX_HOIST_RA_CAP_FLAGS;
   }
   const bool use_ra_cap = eff_hoist_ra_cap != 0 && (agx3 || agx2);
   const bool nonloop_only =
      ctx->stage == MESA_SHADER_COMPUTE && ctx->m5_dense_sample_cap != 0 &&
      use_ra_cap;
   void *memctx = NULL;
   uint8_t *ra_size16 = NULL;
   uint8_t *local_ra_size16 = NULL;
   bool *ssa_is_async = NULL;
   bool *hoist_in_loop = NULL;
   unsigned hoist_nr_blocks = 0;
   signed ra_cap = 0;
   signed prog_ra_peak = 0;
   bool ra_peak_failed = false;
   const bool try_uncapped_local =
      !use_ra_cap && agx3 && ctx->stage == MESA_SHADER_COMPUTE &&
      !ctx->is_preamble;
   const bool coalesce_uncapped_splits =
      try_uncapped_local && agx_trial_coalesces_killed_split(ctx);
   if (try_uncapped_local) {
      bool any_local_load = false;
      agx_foreach_block(ctx, block) {
         if (block->no_hoist_loads)
            continue;
         agx_foreach_instr_in_block(block, I) {
            if (instr_after_logical_end(I))
               break;
            if (I->op == AGX_OPCODE_LOCAL_LOAD && !I->coherent &&
                agx_instr_dest_halves(I) <= 2u) {
               any_local_load = true;
               break;
            }
         }
         if (any_local_load)
            break;
      }
      if (any_local_load) {
         agx_compute_liveness(ctx);
         memctx = ralloc_context(ctx);
         local_ra_size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
         if (local_ra_size16) {
            agx_foreach_instr_global(ctx, I) {
               agx_foreach_ssa_dest(I, d) {
                  const uint8_t sz = agx_index_size_16(I->dest[d]);
                  local_ra_size16[I->dest[d].value] = util_next_power_of_two(sz);
               }
            }
         }
      }
   }
   if (use_ra_cap) {
      agx_compute_liveness(ctx);
      memctx = ralloc_context(ctx);
      ra_size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1));
      if (agx2)
         ssa_is_async = rzalloc_array(memctx, bool, MAX2(ctx->alloc, 1));
      if (nonloop_only) {
         agx_foreach_block(ctx, block)
            hoist_nr_blocks = MAX2(hoist_nr_blocks, block->index + 1);
         hoist_in_loop =
            rzalloc_array(memctx, bool, MAX2(hoist_nr_blocks, 1));
         if (hoist_in_loop) {
            agx_foreach_block(ctx, block) {
               agx_foreach_successor(block, succ) {
                  if (succ->loop_header && succ->index <= block->index) {
                     for (unsigned i = succ->index; i <= block->index; ++i)
                        hoist_in_loop[i] = true;
                  }
               }
            }
         }
      }
      if (ra_size16) {
         agx_foreach_instr_global(ctx, I) {
            const bool is_async = ssa_is_async && hoist_is_async_op(I);
            agx_foreach_ssa_dest(I, d) {
               const uint8_t sz = agx_index_size_16(I->dest[d]);
               ra_size16[I->dest[d].value] = util_next_power_of_two(sz);
               if (is_async)
                  ssa_is_async[I->dest[d].value] = true;
            }
         }
         if (eff_hoist_ra_cap == AGX_HOIST_RA_CAP_TIER ||
             eff_hoist_ra_cap == AGX_HOIST_RA_CAP_TIER_SAFE) {
            agx_foreach_block(ctx, block) {
               const signed demand = ilp_block_ra_demand_ex(
                  ctx, block, ra_size16, memctx, false);
               if (demand < 0) {
                  ra_peak_failed = true;
                  break;
               }
               prog_ra_peak = MAX2(prog_ra_peak, demand);
            }
            const signed budget =
               agx3 ? (signed)agx3_register_budget(ctx) : AGX_NUM_REGS;
            const signed step_top =
               (signed)agx_occupancy_for_register_count(
                  MIN2(prog_ra_peak, 256)).max_registers;
            const signed raw_cap = MIN2(step_top, budget);
            const signed margin =
               eff_hoist_ra_cap == AGX_HOIST_RA_CAP_TIER_SAFE
                  ? (agx2 ? AGX_ILP_M5_OCCUPANCY_MARGIN : 4)
                  : 0;
            ra_cap = raw_cap > margin ? raw_cap - margin : raw_cap;
            /* On AGX2 (no static TPS), do not grow past the 232-half tier
             * toward the 256-half spill threshold. */
            if (agx2 && step_top >= AGX_NUM_REGS)
               ra_cap = 0;
         } else {
            ra_cap = (signed)eff_hoist_ra_cap;
            if (agx3 && hoist_tex) {
               agx_foreach_block(ctx, block) {
                  const signed demand = ilp_block_ra_demand_ex(
                     ctx, block, ra_size16, memctx, false);
                  if (demand < 0) {
                     ra_peak_failed = true;
                     break;
                  }
                  prog_ra_peak = MAX2(prog_ra_peak, demand);
               }
            }
         }
      }
   }

   agx_foreach_block(ctx, block) {
      if (ra_peak_failed)
         break;
      if (block->no_hoist_loads)
         continue;
      if (hoist_in_loop && block->index < hoist_nr_blocks &&
          hoist_in_loop[block->index])
         continue;
      /* If the whole program fits, every original block already fits. */
      signed orig_demand = 0;
      signed block_eff_cap = ra_cap;
      if (ra_size16 && (!prog_ra_peak || prog_ra_peak > ra_cap)) {
         orig_demand =
            ilp_block_ra_demand_ex(ctx, block, ra_size16, memctx, false);
         if (orig_demand < 0)
            continue;
         if (subpeak_only_cap && orig_demand > ra_cap)
            continue;
         block_eff_cap = MAX2(ra_cap, orig_demand);
      }
      const unsigned block_async_cap =
         ssa_is_async
            ? MAX2(AGX2_HOIST_MAX_ASYNC_IN_FLIGHT,
                   hoist_block_max_async_in_flight(ctx, block, ssa_is_async,
                                                   memctx))
            : 0;
      const bool load_dep_if =
         branch_cone_ssa && consumed_in_block &&
         agx3_block_has_load_dependent_if(ctx, block, branch_cone_ssa,
                                          consumed_in_block);
      const bool block_no_hoist_past_local_store =
         g18_block_has_direct_matmad_local_stores(ctx, block, NULL,
                                                  &direct_defs, false);
      unsigned block_dev_loads = 0;
      bool block_moved_dev_load = false;
      if (ra_size16 && agx3 && hoist_tex && !block->no_hoist_tex) {
         if (agx3_hoist_shared_grad_sample_groups(
                ctx, block, ra_size16, ra_cap, orig_demand, prog_ra_peak,
                hoist_window, keep_other_base_order, ssa_is_async,
                block_async_cap, memctx)) {
            moved = true;
            ctx->m5_hoist_max_dist = MAX2(ctx->m5_hoist_max_dist, 1u);
         }
      }
      /* On AGX3 compute blocks with an RA demand cap, threadgroup SRAM
       * local_load instructions are async scoreboarded reads (e.g. shared
       * lookup tables in quantized GEMM/GEMV decode loops) that otherwise stay
       * serialized one consumer at a time. When a block contains non-coherent
       * local_load instructions, schedule hoisting in three passes ordered by
       * latency/register-cost hierarchy:
       *   Pass 0: narrow (<= 4-half) device loads and texture reads
       *   Pass 1: non-coherent local_loads (FIFO-ordered, never crossing
       *           barriers, local stores/atomics, or device loads)
       *   Pass 2: wide (> 4-half) vector device loads into remaining headroom
       *
       * Uncapped AGX3 compute blocks (ra_size16 == NULL, e.g. large unrolled
       * quantized GEMV kernels above the trial-ladder instruction cutoff) run
       * Pass 0 uncapped as before, followed by an RA-capped Pass 1 that
       * batches narrow (<= 2-half) non-coherent local_loads directly behind an
       * earlier local_load or device_load within 24 instructions strictly
       * without growing the block's existing peak RA demand.
       * Blocks without eligible local_loads keep the existing 1- or 2-pass
       * flow unchanged. */
      bool split_local = false;
      bool uncapped_local = false;
      if (agx3 && ctx->stage == MESA_SHADER_COMPUTE &&
          (ra_size16 || local_ra_size16)) {
         agx_foreach_instr_in_block(block, I) {
            if (instr_after_logical_end(I))
               break;
            if (I->op == AGX_OPCODE_LOCAL_LOAD && !I->coherent) {
               if (ra_size16) {
                  split_local = true;
                  break;
               } else if (agx_instr_dest_halves(I) <= 2u) {
                  uncapped_local = true;
                  break;
               }
            }
         }
      }
      const unsigned nr_passes =
         split_local ? 3u
                     : ((uncapped_local || (narrow_first_cap && ra_size16))
                           ? 2u
                           : 1u);
      for (unsigned hoist_pass = 0; hoist_pass < nr_passes; ++hoist_pass) {
         const bool local_pass =
            (split_local || uncapped_local) && hoist_pass == 1u;
         const bool narrow_pass =
            split_local ? (hoist_pass == 0u)
                        : (narrow_first_cap && ra_size16 && hoist_pass == 0u);
         const bool wide_pass =
            split_local ? (hoist_pass == 2u)
                        : (narrow_first_cap && ra_size16 && hoist_pass == 1u);
         const bool allow_narrow_cross_wide =
            narrow_first_cap && ra_size16 && narrow_pass;
         const uint8_t *pass_ra_size16 =
            ra_size16 ? ra_size16 : (local_pass ? local_ra_size16 : NULL);
         const bool pass_coalesce_splits =
            !ra_size16 && local_pass && coalesce_uncapped_splits;
         if (uncapped_local && local_pass && pass_ra_size16) {
            block_eff_cap = ilp_block_ra_demand_ex(
               ctx, block, pass_ra_size16, memctx, pass_coalesce_splits);
            if (block_eff_cap <= 0)
               continue;
         }
         if (narrow_first_cap && ra_size16) {
            if (narrow_pass || local_pass) {
               /* Pass 0 / local pass: on non-compute blocks already above
                * ra_cap, stop after the surgical shared-grad group pass so
                * unrelated high-width sample/gradient chains do not inflate RA
                * above the tier. On compute blocks (unless SUBPEAK_ONLY is
                * set), hoist narrow (<= 4-half) loads and non-coherent
                * local_loads strictly without growing orig_demand while the
                * wide pass still skips wide loads above ra_cap. */
               if (orig_demand > ra_cap) {
                  if (ctx->stage != MESA_SHADER_COMPUTE || subpeak_only_cap)
                     continue;
                  block_eff_cap = orig_demand;
               } else {
                  block_eff_cap = ra_cap;
               }
            } else {
               /* Wide pass: strictly cap wide (> 4-half) vector loads at ra_cap
                * so peak blocks do not overflow the tier with simultaneous
                * 8-half vector loads. */
               const signed cur_demand =
                  ilp_block_ra_demand_ex(ctx, block, ra_size16, memctx, false);
               if (cur_demand < 0 || cur_demand > ra_cap)
                  continue;
               block_eff_cap = ra_cap;
            }
         }
         if (vtx_from_load) {
            memset(vtx_from_load, 0,
                   BITSET_WORDS(ctx->alloc) * sizeof(BITSET_WORD));
         }
         agx_foreach_instr_in_block_safe(block, I) {
         if (instr_after_logical_end(I))
            break;

         const bool is_dev_load =
            !local_pass && I->op == AGX_OPCODE_DEVICE_LOAD && !I->coherent;
         const bool is_local_load =
            local_pass && I->op == AGX_OPCODE_LOCAL_LOAD && !I->coherent &&
            (!uncapped_local || agx_instr_dest_halves(I) <= 2u);
         const bool is_tex_load =
            !local_pass && hoist_tex && !block->no_hoist_tex && !I->coherent &&
            (I->op == AGX_OPCODE_TEXTURE_LOAD ||
             I->op == AGX_OPCODE_IMAGE_LOAD ||
             hoist_is_explicit_lod_sample(I));
         bool instr_from_load = false;
         if (vtx_from_load) {
            agx_foreach_ssa_src(I, s) {
               const unsigned v = I->src[s].value;
               if (v < ctx->alloc && BITSET_TEST(vtx_from_load, v)) {
                  instr_from_load = true;
                  break;
               }
            }
            if (instr_from_load || is_dev_load || is_tex_load) {
               agx_foreach_ssa_dest(I, d) {
                  const unsigned v = I->dest[d].value;
                  if (v < ctx->alloc)
                     BITSET_SET(vtx_from_load, v);
               }
            }
         }
         if (!is_dev_load && !is_tex_load && !is_local_load)
            continue;
         if (is_dev_load && hoist_pass == 0)
            block_dev_loads++;
         if (!local_pass && (narrow_pass || wide_pass)) {
            unsigned dest_halves = 0;
            agx_foreach_ssa_dest(I, d)
               dest_halves += agx_index_size_16(I->dest[d]);
            const bool is_wide_dev = is_dev_load && dest_halves > 4u;
            if ((narrow_pass && is_wide_dev) ||
                (wide_pass && !is_wide_dev))
               continue;
         }
         if (load_dep_if &&
             agx3_load_is_independent_live_out(I, branch_cone_ssa,
                                               consumed_in_block))
            continue;

         agx_instr *chain[AGX_HOIST_MAX_CHAIN];
         unsigned chain_len = 1;
         chain[0] = I;

         struct {
            agx_instr *target;
            unsigned chain_len;
            unsigned dist;
         } cands[AGX_HOIST_WINDOW];
         unsigned nr_cands = 0;

         agx_instr *best_target = NULL;
         unsigned best_chain_len = 0;
         unsigned best_dist = 0;
         unsigned n = 0;
         const unsigned pass_window =
            (uncapped_local && local_pass) ? MIN2(hoist_window, 24u)
                                           : hoist_window;
         bool hit_load_anchor = false;

         for (agx_instr *P = list_entry(I->link.prev, agx_instr, link);
              &P->link != &block->instructions && n < pass_window;
              P = list_entry(P->link.prev, agx_instr, link), ++n) {

            /* Preserve FIFO issue order across texture/image loads: stop
             * hoisting a texture/image load before an earlier one so hardware
             * fetches stay ordered and avoid LIFO scoreboard stalls.
             */
            if (keep_tex_order && is_tex_load &&
                (P->op == AGX_OPCODE_TEXTURE_LOAD ||
                 P->op == AGX_OPCODE_TEXTURE_SAMPLE ||
                 P->op == AGX_OPCODE_IMAGE_LOAD))
               break;

            bool dep = false;
            for (unsigned ci = 0; ci < chain_len && !dep; ++ci) {
               agx_foreach_ssa_dest(P, d) {
                  agx_foreach_ssa_src(chain[ci], s) {
                     if (chain[ci]->src[s].value == P->dest[d].value)
                        dep = true;
                  }
               }
            }

            if (dep) {
               if (chain_len < chain_limit &&
                   hoist_is_pure_addr_producer(P)) {
                  chain[chain_len++] = P;
                  continue;
               }
               break;
            }

            const bool keep_order = keep_other_base_order || instr_from_load;
            bool can_cross_all = true;
            for (unsigned ci = 0; ci < chain_len; ++ci) {
               if ((block_no_hoist_past_local_store &&
                    P->op == AGX_OPCODE_LOCAL_STORE &&
                    chain[ci]->op == AGX_OPCODE_DEVICE_LOAD) ||
                   !hoist_can_cross(P, chain[ci], agx3, keep_order,
                                    allow_narrow_cross_wide)) {
                  can_cross_all = false;
                  break;
               }
            }
            if (!can_cross_all) {
               if (!P->coherent &&
                   (P->op == AGX_OPCODE_LOCAL_LOAD ||
                    P->op == AGX_OPCODE_DEVICE_LOAD))
                  hit_load_anchor = true;
               break;
            }

            best_target = P;
            best_chain_len = chain_len;
            best_dist = n + 1;
            if (pass_ra_size16 && nr_cands < ARRAY_SIZE(cands)) {
               cands[nr_cands].target = P;
               cands[nr_cands].chain_len = chain_len;
               cands[nr_cands].dist = n + 1;
               nr_cands++;
            }
         }

         if (uncapped_local && local_pass && !hit_load_anchor) {
            nr_cands = 0;
            best_target = NULL;
         }

         if (pass_ra_size16 && nr_cands > 0) {
            struct list_head *orig_next[AGX_HOIST_MAX_CHAIN];
            for (unsigned ci = 0; ci < chain_len; ++ci)
               orig_next[ci] = chain[ci]->link.next;

            int chosen = -1;
            const int last = (int)nr_cands - 1;
            for (int ci = (int)cands[last].chain_len - 1; ci >= 0; --ci) {
               agx_remove_instruction(chain[ci]);
               list_addtail(&chain[ci]->link, &cands[last].target->link);
            }
            const signed last_demand = ilp_block_ra_demand_ex(
               ctx, block, pass_ra_size16, memctx, pass_coalesce_splits);
            if (last_demand > 0 && last_demand <= block_eff_cap &&
                (!ssa_is_async ||
                 hoist_block_max_async_in_flight(ctx, block, ssa_is_async,
                                                 memctx) <= block_async_cap)) {
               chosen = last;
            } else {
               for (unsigned ci = 0; ci < cands[last].chain_len; ++ci) {
                  agx_remove_instruction(chain[ci]);
                  list_addtail(&chain[ci]->link, orig_next[ci]);
               }

               /* On uncapped blocks, only batch directly behind the preceding
                * local_load or device_load; do not leave the load stranded
                * mid-ALU. */
               int lo = 0, hi = (uncapped_local && local_pass) ? -1 : last - 1;
               while (lo <= hi) {
                  const int mid = lo + (hi - lo) / 2;
                  const unsigned clen = cands[mid].chain_len;
                  for (int ci = (int)clen - 1; ci >= 0; --ci) {
                     agx_remove_instruction(chain[ci]);
                     list_addtail(&chain[ci]->link, &cands[mid].target->link);
                  }
                  const signed d = ilp_block_ra_demand_ex(
                     ctx, block, pass_ra_size16, memctx, pass_coalesce_splits);
                  const bool async_ok =
                     !ssa_is_async ||
                     hoist_block_max_async_in_flight(ctx, block, ssa_is_async,
                                                     memctx) <= block_async_cap;
                  for (unsigned ci = 0; ci < clen; ++ci) {
                     agx_remove_instruction(chain[ci]);
                     list_addtail(&chain[ci]->link, orig_next[ci]);
                  }
                  if (d > 0 && d <= block_eff_cap && async_ok) {
                     chosen = mid;
                     lo = mid + 1;
                  } else {
                     hi = mid - 1;
                  }
               }

               if (chosen >= 0) {
                  for (int ci = (int)cands[chosen].chain_len - 1; ci >= 0; --ci) {
                     agx_remove_instruction(chain[ci]);
                     list_addtail(&chain[ci]->link, &cands[chosen].target->link);
                  }
               }
            }

            if (chosen >= 0) {
               moved = true;
               if (is_dev_load)
                  block_moved_dev_load = true;
               ctx->m5_hoist_max_dist =
                  MAX2(ctx->m5_hoist_max_dist, cands[chosen].dist);
            }
         } else if (!pass_ra_size16 && best_target) {
            moved = true;
            if (is_dev_load)
               block_moved_dev_load = true;
            ctx->m5_hoist_max_dist = MAX2(ctx->m5_hoist_max_dist, best_dist);
            for (int ci = (int)best_chain_len - 1; ci >= 0; --ci) {
               agx_remove_instruction(chain[ci]);
               list_addtail(&chain[ci]->link, &best_target->link);
            }
         }
         }
      }

      /* Narrowing f2f16 matmad tile loops (e.g. G18G f32 mul_mm) skip
       * agx_ilp_schedule_ex() load hoisting so agx_hoist_loads() forms their
       * multi-load [LDx4, STx2] waves. Record m5_matmad_ilp_capped once a
       * device load actually hoists in such a multi-load block so
       * check_compute_hoist does not fall back to m5_hoist_window = 0 and
       * serialize the tile loads back to 1x MLP for a single occupancy step. */
      if (block_moved_dev_load && block_dev_loads >= 2 && ctx->out &&
          !block_no_hoist_past_local_store &&
          g18_block_has_direct_matmad_local_stores(ctx, block, NULL,
                                                   &direct_defs, true))
         ctx->out->m5_matmad_ilp_capped = true;
   }

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }
   ralloc_free(memctx);
   free(branch_cone_ssa);
   free(consumed_in_block);
   free(vtx_from_load);
   free(direct_defs);
   return moved;
}

static signed
agx_prev_occupancy_tier_max(signed peak)
{
   if (peak <= 104)
      return 0;

   const unsigned capped = (unsigned)MIN2(peak, 256);
   const unsigned cur_threads =
      agx_occupancy_for_register_count(capped).max_threads;
   for (unsigned r = capped; r > 104;) {
      r = r > 8 ? r - 8 : 104;
      const struct agx_occupancy occ = agx_occupancy_for_register_count(r);
      if (occ.max_threads > cur_threads)
         return (signed)occ.max_registers;
   }
   return 104;
}

static bool
remat_chain_is_pure_alu(const agx_instr *I, bool uniforms_written)
{
   switch (I->op) {
   case AGX_OPCODE_MOV:
      if (I->src[0].type != AGX_INDEX_NORMAL)
         return false;
      break;
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_CONVERT:
   case AGX_OPCODE_FLTNORM_AGX3:
   case AGX_OPCODE_NORMFLT_AGX3:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_ICMP:
   case AGX_OPCODE_FCMP:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_SIGNEXT:
   case AGX_OPCODE_NOT:
   case AGX_OPCODE_BITREV:
   case AGX_OPCODE_POPCOUNT:
   case AGX_OPCODE_FFS:
      break;
   default:
      return false;
   }

   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory || agx_channels(I->dest[0]) != 1 ||
       I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
       I->agx3_tex_coord_start)
      return false;

   agx_foreach_src(I, s) {
      const agx_index src = I->src[s];
      if (src.type == AGX_INDEX_UNIFORM) {
         if (uniforms_written)
            return false;
      } else if (src.type == AGX_INDEX_NORMAL) {
         if (src.memory)
            return false;
      } else if (src.type != AGX_INDEX_IMMEDIATE &&
                 src.type != AGX_INDEX_NULL) {
         return false;
      }
   }

   return true;
}

static bool
remat_is_imm_or_uniform(const agx_context *ctx, const agx_instr *I,
                        bool uniforms_written)
{
   return I && (I->op == AGX_OPCODE_MOV_IMM ||
                (!uniforms_written && agx_can_rematerialize_uniform(ctx, I)));
}

static bool
remat_chain_is_const_def(const agx_context *ctx, const agx_instr *I,
                         bool uniforms_written)
{
   return (I && I->op == AGX_OPCODE_GET_SR) ||
          remat_is_imm_or_uniform(ctx, I, uniforms_written);
}

/* Return the single distinct non-constant SSA source of I, or ~0u if 0 or >= 2. */
static unsigned
remat_chain_single_ssa_src(const agx_context *ctx, const agx_instr *I,
                           agx_instr *const *def_instr, unsigned orig_alloc,
                           bool uniforms_written)
{
   unsigned found = ~0u;
   agx_foreach_ssa_src(I, s) {
      const unsigned v = I->src[s].value;
      if (v < orig_alloc &&
          remat_chain_is_const_def(ctx, def_instr[v], uniforms_written))
         continue;
      if (found == ~0u)
         found = v;
      else if (found != v)
         return ~0u;
   }
   return found;
}

static agx_instr *
remat_clone_instr(agx_builder *b, const agx_instr *orig, agx_index dst,
                  unsigned old_src, agx_index new_src)
{
   agx_instr *I = agx_alloc_instr(b, orig->op, 1, orig->nr_srcs);
   agx_index *dest = I->dest;
   agx_index *src = I->src;
   memcpy(I, orig, sizeof(*I));
   I->dest = dest;
   I->src = src;
   I->nr_dests = 1;
   memcpy(src, orig->src, sizeof(*src) * orig->nr_srcs);
   dest[0] = dst;

   agx_foreach_ssa_src(I, s) {
      if (I->src[s].value == old_src) {
         I->src[s].value = new_src.value;
         I->src[s].kill = false;
      }
   }

   agx_builder_insert(&b->cursor, I);
   return I;
}

/*
 * Two extracts used together can carry one input across the region instead
 * of carrying both results. Keep the first use, and repeat the extracts at
 * the second collect. Require exactly two uses of each extract so shortening
 * either live range cannot carry its result through a third use.
 */
static bool
remat_extract_pair(agx_context *ctx, agx_instr *I, agx_block *block,
                   agx_instr **defs, agx_block **def_blocks,
                   const uint32_t *uses, unsigned nr_defs)
{
   if (I->op != AGX_OPCODE_COLLECT || I->nr_srcs != 2 ||
       I->src[0].type != AGX_INDEX_NORMAL || I->src[1].type != AGX_INDEX_NORMAL)
      return false;

   const unsigned x = I->src[0].value, y = I->src[1].value;
   if (x >= nr_defs || y >= nr_defs || x == y || uses[x] != 2 || uses[y] != 2 ||
       !defs[x] || !defs[y] || def_blocks[x] != def_blocks[y] ||
       def_blocks[x] == block)
      return false;

   const agx_instr *a = defs[x], *b = defs[y];
   if (a->op != AGX_OPCODE_BFEIL || b->op != AGX_OPCODE_BFEIL ||
       !remat_chain_is_pure_alu(a, true) || !remat_chain_is_pure_alu(b, true))
      return false;

   const agx_index root = a->src[1];
   if (root.type != AGX_INDEX_NORMAL || !agx_is_equiv(root, b->src[1]) ||
       root.size != b->src[1].size ||
       a->src[0].type != AGX_INDEX_IMMEDIATE ||
       b->src[0].type != AGX_INDEX_IMMEDIATE ||
       a->src[2].type != AGX_INDEX_IMMEDIATE ||
       b->src[2].type != AGX_INDEX_IMMEDIATE ||
       agx_index_size_16(root) >= agx_index_size_16(a->dest[0]) +
                                agx_index_size_16(b->dest[0]))
      return false;

   /* The first uses are in the definition block. Every operand of either
    * extract dominates I because that extract's SSA definition dominates I.
    */
   bool first_collect = false;
   agx_foreach_instr_in_block(def_blocks[x], J) {
      if (J->op == AGX_OPCODE_COLLECT && J->nr_srcs == 2 &&
          agx_is_equiv(J->src[0], I->src[0]) &&
          agx_is_equiv(J->src[1], I->src[1])) {
         first_collect = true;
         break;
      }
   }
   if (!first_collect)
      return false;

   agx_builder builder = agx_init_builder(ctx, agx_before_instr(I));
   agx_foreach_src(I, i) {
      agx_instr *def = defs[I->src[i].value];
      agx_index dst = agx_temp_like(ctx, def->dest[0]);
      remat_clone_instr(&builder, def, dst, ~0u, agx_null());
      I->src[i].value = dst.value;
      I->src[i].kill = false;
   }
   return true;
}

/*
 * Pre-RA live-range splitting by rematerialization of short pure single-root
 * ALU chains across high-pressure regions in spilling blocks.
 *
 * When a block exceeds its active AGX3 register budget and an intra-block
 * value y = f_k(...f_1(root)...) (1 <= k <= 4 pure scalar ops) is live across
 * a high-pressure gap where `root` is also live (with size(root) <= size(y)),
 * cloning the chain right before the post-gap uses kills y before the peak
 * without increasing pressure anywhere in the block.
 */
static unsigned
agx_remat_register_budget(agx_context *ctx)
{
   if (agx_isa_is_agx3(ctx->key->dev.encoding))
      return agx3_register_budget(ctx);

   unsigned budget = AGX_NUM_REGS;
   if (ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble && ctx->nir) {
      unsigned threads_per_workgroup = 1024;
      if (!ctx->nir->info.workgroup_size_variable) {
         threads_per_workgroup = ctx->nir->info.workgroup_size[0] *
                                 ctx->nir->info.workgroup_size[1] *
                                 ctx->nir->info.workgroup_size[2];
      }
      budget = MIN2(budget,
                    agx_max_registers_for_occupancy(threads_per_workgroup));
   }
   return budget;
}

static bool
instr_may_modify_or_sync_local_mem(const agx_instr *I)
{
   switch (I->op) {
   case AGX_OPCODE_LOCAL_STORE:
   case AGX_OPCODE_LOCAL_ATOMIC:
   case AGX_OPCODE_ATOMIC:
   case AGX_OPCODE_DOORBELL:
   case AGX_OPCODE_THREADGROUP_BARRIER:
   case AGX_OPCODE_MEMORY_BARRIER:
   case AGX_OPCODE_SCOPED_BARRIER_AGX3:
   case AGX_OPCODE_FENCE_UVB_GEN1:
      return true;
   default:
      break;
   }
   const enum agx_schedule_class sc = agx_opcodes_info[I->op].schedule_class;
   return sc == AGX_SCHEDULE_CLASS_BARRIER || sc == AGX_SCHEDULE_CLASS_ATOMIC;
}

struct ll_remat_cand {
   agx_instr *load;
   agx_instr *split;
   agx_block *def_b;
   unsigned chans[4];
   uint8_t chan_idx[4];
   bool chan_used_in_def_b[4];
   unsigned nr_chans;
   unsigned ssa_srcs[2];
   unsigned nr_ssa_srcs;
   unsigned saved_halves;
   unsigned nr_use_blks;
   agx_block *use_blks[2];
   unsigned hits_hot;
   unsigned max_first_use_in_hot;
   bool used_in_def_b;
};

static int
cmp_ll_remat_cand(const void *a, const void *b)
{
   const struct ll_remat_cand *ca = a;
   const struct ll_remat_cand *cb = b;
   if (ca->hits_hot != cb->hits_hot)
      return cb->hits_hot > ca->hits_hot ? 1 : -1;
   if (ca->max_first_use_in_hot != cb->max_first_use_in_hot)
      return cb->max_first_use_in_hot > ca->max_first_use_in_hot ? 1 : -1;
   if (ca->saved_halves != cb->saved_halves)
      return cb->saved_halves > ca->saved_halves ? 1 : -1;
   return 0;
}

/*
 * Rematerialize provably read-only post-barrier local_load vectors into
 * downstream use blocks to cross an AGX3 compute occupancy tier.
 *
 * When threadgroup memory is never modified or synchronized again after a
 * non-coherent local_load L (no local_store/atomic/barrier after L in def_b
 * and none in any block reachable from def_b's successors), carrying L's
 * narrow address/offset SSA source(s) (<= 2 halves) instead of L's wide result
 * (4-8 halves) kills wide live ranges both live-through hot blocks and live-in
 * to late-use spans inside hot blocks. Each cloned load is placed up to 6
 * instructions ahead of its first use in the use block to hide SRAM latency,
 * and cloning stops greedily once all hot blocks fit within target.
 */
static bool
remat_readonly_local_loads(agx_context *ctx, signed target, agx_block **hot,
                           unsigned nr_hot, const unsigned *loop_depth,
                           agx_block *const *blk_by_idx, unsigned nr_blocks,
                           const bool *cb_split, unsigned orig_alloc,
                           BITSET_WORD *reach, unsigned *bfs_q)
{
   bool any_local_load = false;
   agx_foreach_instr_global(ctx, I) {
      if (I->op == AGX_OPCODE_LOCAL_LOAD && !I->coherent) {
         any_local_load = true;
         break;
      }
   }
   if (!any_local_load || !nr_hot || !nr_blocks)
      return false;

   const unsigned cur_alloc = ctx->alloc;
   unsigned cap_alloc = cur_alloc + 128u;
   bool *blk_has_mod = calloc(nr_blocks, sizeof(*blk_has_mod));
   uint32_t *ll_use_cnt = calloc(cur_alloc, sizeof(*ll_use_cnt));
   agx_instr **ll_sole_use = calloc(cur_alloc, sizeof(*ll_sole_use));
   agx_block **ll_sole_blk = calloc(cur_alloc, sizeof(*ll_sole_blk));
   uint8_t *cur_ra_size = calloc(cap_alloc, sizeof(*cur_ra_size));
   BITSET_WORD *cur_live = BITSET_CALLOC(cap_alloc);
   bool *ll_locked = calloc(cur_alloc, sizeof(*ll_locked));
   bool *ll_rematted = calloc(cur_alloc, sizeof(*ll_rematted));

   if (!blk_has_mod || !ll_use_cnt || !ll_sole_use || !ll_sole_blk ||
       !cur_ra_size || !cur_live || !ll_locked || !ll_rematted) {
      free(blk_has_mod);
      free(ll_use_cnt);
      free(ll_sole_use);
      free(ll_sole_blk);
      free(cur_ra_size);
      free(cur_live);
      free(ll_locked);
      free(ll_rematted);
      return false;
   }

   agx_foreach_block(ctx, B) {
      agx_foreach_instr_in_block(B, I) {
         if (B->index < nr_blocks && instr_may_modify_or_sync_local_mem(I))
            blk_has_mod[B->index] = true;
         agx_foreach_ssa_dest(I, d) {
            const unsigned dv = I->dest[d].value;
            if (dv < cur_alloc) {
               cur_ra_size[dv] =
                  util_next_power_of_two(agx_index_size_16(I->dest[d]));
            }
         }
         agx_foreach_ssa_src(I, s) {
            const unsigned sv = I->src[s].value;
            if (sv < cur_alloc) {
               ll_use_cnt[sv]++;
               if (ll_use_cnt[sv] == 1) {
                  ll_sole_use[sv] = I;
                  ll_sole_blk[sv] = B;
               }
            }
         }
      }
   }

   /* Verify at least one hot block still exceeds target before scanning. */
   bool any_still_hot = false;
   for (unsigned h = 0; h < nr_hot; ++h) {
      if (ilp_block_ra_demand_live(ctx, hot[h], cur_ra_size, cur_live) > target) {
         any_still_hot = true;
         break;
      }
   }
   if (!any_still_hot) {
      free(blk_has_mod);
      free(ll_use_cnt);
      free(ll_sole_use);
      free(ll_sole_blk);
      free(cur_ra_size);
      free(cur_live);
      free(ll_locked);
      free(ll_rematted);
      return false;
   }

   struct util_dynarray cands = UTIL_DYNARRAY_INIT;

   agx_foreach_block(ctx, def_b) {
      if (def_b->index >= nr_blocks)
         continue;

      /* Quick check whether def_b even contains a non-coherent LOCAL_LOAD. */
      int32_t last_mod_pos = -1;
      bool has_ll_after_mod = false;
      int32_t pos = 0;
      agx_foreach_instr_in_block(def_b, I) {
         if (instr_may_modify_or_sync_local_mem(I)) {
            last_mod_pos = pos;
            has_ll_after_mod = false;
         } else if (I->op == AGX_OPCODE_LOCAL_LOAD && !I->coherent) {
            has_ll_after_mod = true;
         }
         pos++;
      }
      if (!has_ll_after_mod)
         continue;

      /* BFS from def_b's successors: require ZERO reachable local writes,
       * atomics, or barriers (including def_b itself if in a loop). */
      memset(reach, 0, BITSET_BYTES(nr_blocks));
      unsigned qh = 0, qt = 0;
      bool readonly_after = true;
      agx_foreach_successor(def_b, succ) {
         if (succ->index < nr_blocks && !BITSET_TEST(reach, succ->index)) {
            BITSET_SET(reach, succ->index);
            bfs_q[qt++] = succ->index;
         }
      }
      while (qh < qt) {
         const unsigned bi = bfs_q[qh++];
         if (blk_has_mod[bi]) {
            readonly_after = false;
            break;
         }
         agx_block *B = blk_by_idx[bi];
         if (!B)
            continue;
         agx_foreach_successor(B, succ) {
            if (succ->index < nr_blocks && !BITSET_TEST(reach, succ->index)) {
               BITSET_SET(reach, succ->index);
               bfs_q[qt++] = succ->index;
            }
         }
      }
      if (!readonly_after || qt == 0)
         continue;

      /* Reject if def_b loops back to itself via reach (keep CFG acyclic
       * between def_b and use blocks). */
      if (BITSET_TEST(reach, def_b->index))
         continue;

      const unsigned def_depth = loop_depth[def_b->index];

      pos = 0;
      agx_foreach_instr_in_block(def_b, L) {
         const int32_t cur_pos = pos++;
         if (cur_pos <= last_mod_pos)
            continue;
         if (L->op != AGX_OPCODE_LOCAL_LOAD || L->coherent ||
             L->nr_dests != 1 || L->dest[0].type != AGX_INDEX_NORMAL ||
             L->dest[0].memory)
            continue;

         /* Check narrow SSA sources (<= 2 halves total, e.g. u16/u32 offset). */
         unsigned ssa_srcs[2];
         unsigned nr_ssa_srcs = 0;
         unsigned src_halves = 0;
         bool src_ok = true;
         agx_foreach_ssa_src(L, s) {
            if (L->src[s].memory) {
               src_ok = false;
               break;
            }
            const unsigned sv = L->src[s].value;
            if (sv >= cur_alloc || (cb_split && sv < orig_alloc && cb_split[sv])) {
               src_ok = false;
               break;
            }
            bool dup = false;
            for (unsigned k = 0; k < nr_ssa_srcs; ++k)
               dup |= ssa_srcs[k] == sv;
            if (dup)
               continue;
            if (nr_ssa_srcs >= ARRAY_SIZE(ssa_srcs)) {
               src_ok = false;
               break;
            }
            ssa_srcs[nr_ssa_srcs++] = sv;
            src_halves += cur_ra_size[sv];
         }
         if (!src_ok || src_halves > 2u)
            continue;

         struct ll_remat_cand cand = {
            .load = L,
            .def_b = def_b,
            .nr_ssa_srcs = nr_ssa_srcs,
         };
         for (unsigned k = 0; k < nr_ssa_srcs; ++k)
            cand.ssa_srcs[k] = ssa_srcs[k];

         const unsigned lv = L->dest[0].value;
         if (lv < cur_alloc && ll_use_cnt[lv] == 1 && ll_sole_use[lv] &&
             ll_sole_use[lv]->op == AGX_OPCODE_SPLIT &&
             ll_sole_blk[lv] == def_b) {
            agx_instr *S = ll_sole_use[lv];
            if (S->nr_dests > ARRAY_SIZE(cand.chans))
               continue;
            bool split_ok = true;
            cand.split = S;
            agx_foreach_ssa_dest(S, d) {
               if (S->dest[d].memory || S->dest[d].value >= cur_alloc) {
                  split_ok = false;
                  break;
               }
               cand.chans[cand.nr_chans] = S->dest[d].value;
               cand.chan_idx[cand.nr_chans] = (uint8_t)d;
               cand.nr_chans++;
            }
            if (!split_ok)
               continue;
         } else if (lv < cur_alloc) {
            cand.chans[0] = lv;
            cand.chan_idx[0] = 0;
            cand.nr_chans = 1;
         }
         if (!cand.nr_chans)
            continue;

         /* Check uses in def_b itself. */
         unsigned found_uses = 0;
         agx_foreach_instr_in_block(def_b, DI) {
            if (DI == L || DI == cand.split)
               continue;
            agx_foreach_ssa_src(DI, s) {
               const unsigned sv = DI->src[s].value;
               for (unsigned j = 0; j < cand.nr_chans; ++j) {
                  if (sv == cand.chans[j]) {
                     cand.chan_used_in_def_b[j] = true;
                     cand.used_in_def_b = true;
                     found_uses++;
                  }
               }
            }
         }

         /* Scan all reachable blocks for uses of any channel. */
         bool chan_used_out[4] = {false};
         unsigned hot_use_first[2] = {0, 0};
         bool ok = true;
         unsigned bi;
         BITSET_FOREACH_SET(bi, reach, nr_blocks) {
            agx_block *U = blk_by_idx[bi];
            if (!U)
               continue;
            bool preload_use = false;
            int32_t first_pos = -1;
            int32_t upos = 0;
            agx_foreach_instr_in_block(U, UI) {
               if (agx_opcodes_info[UI->op].schedule_class ==
                   AGX_SCHEDULE_CLASS_PRELOAD) {
                  agx_foreach_ssa_src(UI, s) {
                     const unsigned sv = UI->src[s].value;
                     for (unsigned j = 0; j < cand.nr_chans; ++j) {
                        if (sv == cand.chans[j])
                           preload_use = true;
                     }
                  }
               } else {
                  agx_foreach_ssa_src(UI, s) {
                     const unsigned sv = UI->src[s].value;
                     for (unsigned j = 0; j < cand.nr_chans; ++j) {
                        if (sv == cand.chans[j]) {
                           chan_used_out[j] = true;
                           found_uses++;
                           if (first_pos < 0)
                              first_pos = upos;
                        }
                     }
                  }
               }
               upos++;
            }
            if (preload_use) {
               ok = false;
               break;
            }
            if (first_pos < 0)
               continue;
            if (loop_depth[bi] > def_depth ||
                cand.nr_use_blks >= ARRAY_SIZE(cand.use_blks)) {
               ok = false;
               break;
            }
            hot_use_first[cand.nr_use_blks] = (unsigned)first_pos;
            cand.use_blks[cand.nr_use_blks++] = U;
         }
         unsigned expected_uses = 0;
         for (unsigned j = 0; j < cand.nr_chans; ++j)
            expected_uses += ll_use_cnt[cand.chans[j]];
         if (!ok || cand.nr_use_blks == 0 || found_uses != expected_uses)
            continue;

         unsigned saved = 0;
         for (unsigned j = 0; j < cand.nr_chans; ++j) {
            if (chan_used_out[j])
               saved += cur_ra_size[cand.chans[j]];
         }
         if (saved < src_halves + 3u)
            continue;
         cand.saved_halves = saved;

         /* Check which hot blocks this candidate relieves (either live-through
          * H, live-in to a later use inside H, or live-out of hot def_b). */
         for (unsigned h = 0; h < nr_hot; ++h) {
            agx_block *H = hot[h];
            if (H == def_b) {
               cand.hits_hot++;
               continue;
            }
            bool is_use_blk = false;
            unsigned use_first = 0;
            for (unsigned ui = 0; ui < cand.nr_use_blks; ++ui) {
               if (cand.use_blks[ui] == H) {
                  is_use_blk = true;
                  use_first = hot_use_first[ui];
                  break;
               }
            }
            if (is_use_blk) {
               if (use_first > 0) {
                  cand.hits_hot++;
                  cand.max_first_use_in_hot =
                     MAX2(cand.max_first_use_in_hot, use_first);
               }
            } else {
               bool live_through = false;
               for (unsigned j = 0; j < cand.nr_chans; ++j) {
                  if (chan_used_out[j] &&
                      u_sparse_bitset_test(&H->live_in, cand.chans[j]) &&
                      u_sparse_bitset_test(&H->live_out, cand.chans[j])) {
                     live_through = true;
                     break;
                  }
               }
               if (live_through)
                  cand.hits_hot++;
            }
         }
         if (!cand.hits_hot)
            continue;

         util_dynarray_append(&cands, cand);
      }
   }

   const unsigned nr_cands =
      util_dynarray_num_elements(&cands, struct ll_remat_cand);
   bool any_cloned = false;

   if (nr_cands > 0) {
      qsort(cands.data, nr_cands, sizeof(struct ll_remat_cand),
            cmp_ll_remat_cand);

      unsigned cloned_cands = 0;
      unsigned added_loads = 0;
      const unsigned max_cloned_cands = 8u;
      const unsigned max_added_loads = 16u;

      util_dynarray_foreach(&cands, struct ll_remat_cand, C) {
         if (cloned_cands >= max_cloned_cands)
            break;
         const unsigned added =
            C->used_in_def_b ? C->nr_use_blks : (C->nr_use_blks - 1u);
         if (added_loads + added > max_added_loads)
            continue;

         bool dep_conflict = false;
         for (unsigned k = 0; k < C->nr_ssa_srcs; ++k) {
            if (ll_rematted[C->ssa_srcs[k]])
               dep_conflict = true;
         }
         for (unsigned j = 0; j < C->nr_chans; ++j) {
            if (ll_locked[C->chans[j]])
               dep_conflict = true;
         }
         if (dep_conflict)
            continue;

         for (unsigned ui = 0; ui < C->nr_use_blks; ++ui) {
            agx_block *U = C->use_blks[ui];
            agx_instr *first_use = NULL;
            bool used_chan[4] = {false};

            agx_foreach_instr_in_block(U, UI) {
               if (agx_opcodes_info[UI->op].schedule_class ==
                   AGX_SCHEDULE_CLASS_PRELOAD)
                  continue;
               agx_foreach_ssa_src(UI, s) {
                  const unsigned sv = UI->src[s].value;
                  for (unsigned j = 0; j < C->nr_chans; ++j) {
                     if (sv == C->chans[j]) {
                        used_chan[j] = true;
                        if (!first_use)
                           first_use = UI;
                     }
                  }
               }
            }
            if (!first_use)
               continue;

            agx_cursor cur;
            if (instr_after_logical_end(first_use)) {
               cur = agx_after_block_logical(U);
            } else {
               agx_instr *ins_pt = first_use;
               unsigned lead = 0;
               while (lead < 6u && ins_pt->link.prev != &U->instructions) {
                  agx_instr *prev =
                     list_entry(ins_pt->link.prev, agx_instr, link);
                  const enum agx_schedule_class psc =
                     agx_opcodes_info[prev->op].schedule_class;
                  if (psc == AGX_SCHEDULE_CLASS_PRELOAD ||
                      psc == AGX_SCHEDULE_CLASS_INVALID ||
                      prev->op == AGX_OPCODE_BEGIN_CF ||
                      instr_after_logical_end(prev) ||
                      instr_may_modify_or_sync_local_mem(prev))
                     break;
                  bool defines_src = false;
                  agx_foreach_ssa_dest(prev, d) {
                     for (unsigned k = 0; k < C->nr_ssa_srcs; ++k) {
                        if (prev->dest[d].value == C->ssa_srcs[k])
                           defines_src = true;
                     }
                  }
                  if (defines_src)
                     break;
                  ins_pt = prev;
                  lead++;
               }
               cur = agx_before_instr(ins_pt);
            }

            agx_builder b = agx_init_builder(ctx, cur);
            agx_index clone_load_dst = agx_temp_like(ctx, C->load->dest[0]);
            agx_instr *clone_load = remat_clone_instr(
               &b, C->load, clone_load_dst, ~0u, agx_null());
            agx_foreach_ssa_src(clone_load, s)
               clone_load->src[s].kill = false;

            agx_index new_chans[4];
            if (C->split) {
               agx_instr *clone_sp =
                  agx_split(&b, C->split->nr_dests, clone_load_dst);
               for (unsigned d = 0; d < C->split->nr_dests; ++d)
                  clone_sp->dest[d] = agx_null();
               for (unsigned j = 0; j < C->nr_chans; ++j) {
                  if (!used_chan[j])
                     continue;
                  const unsigned d = C->chan_idx[j];
                  new_chans[j] = agx_temp_like(ctx, C->split->dest[d]);
                  clone_sp->dest[d] = new_chans[j];
               }
            } else {
               new_chans[0] = clone_load_dst;
            }

            agx_foreach_instr_in_block(U, UI) {
               if (agx_opcodes_info[UI->op].schedule_class ==
                   AGX_SCHEDULE_CLASS_PRELOAD)
                  continue;
               agx_foreach_ssa_src(UI, s) {
                  const unsigned sv = UI->src[s].value;
                  for (unsigned j = 0; j < C->nr_chans; ++j) {
                     if (used_chan[j] && sv == C->chans[j]) {
                        UI->src[s].value = new_chans[j].value;
                        UI->src[s].kill = false;
                        break;
                     }
                  }
               }
            }

            /* Keep cur_ra_size / cur_live sized to ctx->alloc. */
            if (ctx->alloc > cap_alloc) {
               unsigned new_cap = MAX2(ctx->alloc + 64u, cap_alloc * 2u);
               uint8_t *nsz = realloc(cur_ra_size, new_cap * sizeof(*nsz));
               BITSET_WORD *nlive = BITSET_CALLOC(new_cap);
               if (!nsz || !nlive) {
                  if (nsz)
                     cur_ra_size = nsz;
                  free(nlive);
                  goto done;
               }
               memset(nsz + cap_alloc, 0, (new_cap - cap_alloc) * sizeof(*nsz));
               cur_ra_size = nsz;
               free(cur_live);
               cur_live = nlive;
               cap_alloc = new_cap;
            }
            cur_ra_size[clone_load_dst.value] =
               util_next_power_of_two(agx_index_size_16(clone_load_dst));
            if (C->split) {
               for (unsigned j = 0; j < C->nr_chans; ++j) {
                  if (used_chan[j]) {
                     cur_ra_size[new_chans[j].value] = util_next_power_of_two(
                        agx_index_size_16(new_chans[j]));
                  }
               }
            }
         }

         if (!C->used_in_def_b) {
            if (C->split)
               agx_remove_instruction(C->split);
            agx_remove_instruction(C->load);
         } else {
            agx_foreach_ssa_src(C->load, s)
               C->load->src[s].kill = false;
            if (C->split) {
               for (unsigned j = 0; j < C->nr_chans; ++j) {
                  if (!C->chan_used_in_def_b[j])
                     C->split->dest[C->chan_idx[j]] = agx_null();
               }
            }
         }

         for (unsigned j = 0; j < C->nr_chans; ++j)
            ll_rematted[C->chans[j]] = true;
         for (unsigned k = 0; k < C->nr_ssa_srcs; ++k)
            ll_locked[C->ssa_srcs[k]] = true;

         cloned_cands++;
         added_loads += added;
         if (ctx->out && added > 0)
            ctx->out->remat_readonly_local_loads += (uint16_t)added;
         any_cloned = true;

         agx_compute_liveness(ctx);
         const signed fit_target = target > 8 ? target - 4 : target;
         bool all_fit = true;
         for (unsigned h = 0; h < nr_hot; ++h) {
            if (ilp_block_ra_demand_live(ctx, hot[h], cur_ra_size, cur_live) >
                fit_target) {
               all_fit = false;
               break;
            }
         }
         if (all_fit)
            break;
      }
   }

done:
   util_dynarray_fini(&cands);
   free(blk_has_mod);
   free(ll_use_cnt);
   free(ll_sole_use);
   free(ll_sole_blk);
   free(cur_ra_size);
   free(cur_live);
   free(ll_locked);
   free(ll_rematted);
   return any_cloned;
}

bool
agx_remat_high_pressure_chains_ex(agx_context *ctx, bool live_sets_valid)
{
   if (ctx->out)
      ctx->out->remat_readonly_local_loads = 0;
   if (!ctx->key || ctx->is_preamble || !ctx->alloc)
      return false;

   const bool is_agx3 = agx_isa_is_agx3(ctx->key->dev.encoding);
   const signed hw_budget = (signed)agx_remat_register_budget(ctx);
   const signed spill_budget =
      is_agx3 ? (signed)agx_ilp_effective_register_budget(ctx) : hw_budget;
   /* The local pressure excludes the register allocator's reserved halves.
    * In a packed occupancy trial, use the target budget here as well. */
   const signed local_budget = ctx->occupancy_remat_cap
      ? MIN2(spill_budget, (signed)ctx->occupancy_remat_cap -
                             (signed)agx_reserved_registers(ctx))
      : spill_budget;
   const bool optional_sampled_cap =
      spill_budget < hw_budget && !(ctx->out && ctx->out->uses_ray_traversal);

   bool progress = false;
   const bool agx3_compute_trial_elig =
      ilp_m5_compute(ctx) ||
      ((ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2 ||
        agx_isa_is_agx3(ctx->key->dev.encoding)) &&
       (ctx->stage == MESA_SHADER_COMPUTE ||
        ctx->stage == MESA_SHADER_FRAGMENT ||
        ctx->stage == MESA_SHADER_VERTEX) &&
       !ctx->is_preamble);
   const bool compute_trial = ctx->compute_split_remat && agx3_compute_trial_elig;

   /* Fast O(N) early-exit for small shaders whose total SSA destination halves
    * cannot exceed either the intra-block spill budget or the 104-half minimum
    * occupancy-cliff threshold, avoiding liveness and 23 heap allocations. */
   bool uniforms_written = false;
   if (!compute_trial && !ctx->occupancy_remat_cap) {
      const signed min_threshold =
         ctx->num_blocks > 1 ? MIN2(local_budget, 104) : local_budget;
      signed total_halves = ilp_ra_reserved_halves(ctx);
      bool may_exceed = total_halves > min_threshold;
      agx_foreach_instr_global(ctx, I) {
         if (native_uniform_write(I) || I->op == AGX_OPCODE_UNIFORM_STORE)
            uniforms_written = true;
         if (!may_exceed) {
            agx_foreach_ssa_dest(I, d) {
               total_halves +=
                  util_next_power_of_two(agx_index_size_16(I->dest[d]));
            }
            if (total_halves > min_threshold)
               may_exceed = true;
         }
         if (may_exceed && uniforms_written)
            break;
      }
      if (!may_exceed)
         return false;
   } else {
      agx_foreach_instr_global(ctx, I) {
         if (native_uniform_write(I) || I->op == AGX_OPCODE_UNIFORM_STORE) {
            uniforms_written = true;
            break;
         }
      }
   }

   if (compute_trial) {
      const unsigned pre_alloc = ctx->alloc;
      agx_instr **pre_def_instr = calloc(pre_alloc, sizeof(*pre_def_instr));
      agx_block **pre_def_block = calloc(pre_alloc, sizeof(*pre_def_block));
      uint32_t *pre_use_count = calloc(pre_alloc, sizeof(*pre_use_count));
      if (pre_def_instr && pre_def_block && pre_use_count) {
         agx_foreach_block(ctx, block) {
            agx_foreach_instr_in_block(block, I) {
               agx_foreach_ssa_dest(I, d) {
                  const unsigned v = I->dest[d].value;
                  pre_def_instr[v] = I;
                  pre_def_block[v] = block;
               }
               agx_foreach_ssa_src(I, i)
                  pre_use_count[I->src[i].value]++;
            }
         }
         agx_foreach_block(ctx, block) {
            agx_foreach_instr_in_block(block, I)
               progress |= remat_extract_pair(ctx, I, block, pre_def_instr,
                                              pre_def_block, pre_use_count,
                                              pre_alloc);
         }
      }
      free(pre_def_instr);
      free(pre_def_block);
      free(pre_use_count);
   }

   if (!live_sets_valid || progress)
      agx_compute_liveness(ctx);

   const unsigned orig_alloc = ctx->alloc;
   uint8_t *size16 = calloc(orig_alloc, sizeof(*size16));
   agx_instr **def_instr = calloc(orig_alloc, sizeof(*def_instr));
   agx_block **def_block = calloc(orig_alloc, sizeof(*def_block));
   int32_t *def_pos = malloc(orig_alloc * sizeof(*def_pos));
   int32_t *last_use = malloc(orig_alloc * sizeof(*last_use));
   uint32_t *use_count = calloc(orig_alloc, sizeof(*use_count));
   bool *locked_as_root = calloc(orig_alloc, sizeof(*locked_as_root));
   BITSET_WORD *live = BITSET_CALLOC(orig_alloc);
   BITSET_WORD *pinned_out = BITSET_CALLOC(orig_alloc);

   if (!size16 || !def_instr || !def_block || !def_pos || !last_use ||
       !use_count || !locked_as_root || !live || !pinned_out) {
      free(size16);
      free(def_instr);
      free(def_block);
      free(def_pos);
      free(last_use);
      free(use_count);
      free(locked_as_root);
      free(live);
      free(pinned_out);
      return progress;
   }

   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            size16[v] = agx_index_size_16(I->dest[d]);
            def_instr[v] = I;
            def_block[v] = block;
         }
      }
   }

   agx_foreach_block(ctx, block) {
      unsigned nr_ins = 0;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         nr_ins++;
      }
      if (nr_ins < 32)
         continue;

      agx_instr **ins_arr = malloc(nr_ins * sizeof(*ins_arr));
      signed *pressure = malloc((nr_ins + 1) * sizeof(*pressure));
      if (!ins_arr || !pressure) {
         free(ins_arr);
         free(pressure);
         continue;
      }

      memset(live, 0, BITSET_BYTES(orig_alloc));
      memset(pinned_out, 0, BITSET_BYTES(orig_alloc));

      signed cur_pressure = 0;
      U_SPARSE_BITSET_FOREACH_SET(&block->live_out, v) {
         if (v < orig_alloc) {
            BITSET_SET(live, v);
            BITSET_SET(pinned_out, v);
            cur_pressure += size16[v];
         }
      }

      /* Account for trailing control flow / exports after logical end. */
      bool past_end = false;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I)) {
            past_end = true;
            break;
         }
      }
      if (past_end) {
         agx_foreach_instr_in_block_rev(block, I) {
            agx_foreach_ssa_src(I, s) {
               const unsigned v = I->src[s].value;
               if (v < orig_alloc) {
                  BITSET_SET(pinned_out, v);
                  if (!BITSET_TEST(live, v)) {
                     BITSET_SET(live, v);
                     cur_pressure += size16[v];
                  }
               }
            }
            agx_foreach_ssa_dest(I, d) {
               const unsigned v = I->dest[d].value;
               if (v < orig_alloc && BITSET_TEST(live, v)) {
                  BITSET_CLEAR(live, v);
                  cur_pressure -= size16[v];
               }
            }
            if (instr_after_logical_end(I)) {
               agx_instr *prev = agx_prev_op(I);
               if (!prev || !instr_after_logical_end(prev))
                  break;
            }
         }
      }

      unsigned idx = 0;
      agx_foreach_instr_in_block(block, I) {
         if (idx == nr_ins)
            break;
         ins_arr[idx++] = I;
      }

      signed block_peak = cur_pressure;
      pressure[nr_ins] = cur_pressure;
      for (unsigned i = nr_ins; i-- > 0;) {
         const agx_instr *I = ins_arr[i];
         cur_pressure += calculate_pressure_delta_dense(I, live);
         pressure[i] = cur_pressure;
         block_peak = MAX2(block_peak, cur_pressure);
         sched_liveness_update_dense(live, I);
      }

      if (block_peak <= local_budget) {
         free(ins_arr);
         free(pressure);
         continue;
      }

      /* Reset and collect per-SSA def_pos, last_use, and use_count for all
       * values defined or read in this block (including cross-block live-ins). */
      for (unsigned i = 0; i < nr_ins; ++i) {
         const agx_instr *I = ins_arr[i];
         agx_foreach_ssa_dest(I, d) {
            const unsigned v = I->dest[d].value;
            if (v >= orig_alloc)
               continue;
            def_pos[v] = (int32_t)i;
            last_use[v] = -1;
            use_count[v] = 0;
            locked_as_root[v] = false;
         }
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (v >= orig_alloc)
               continue;
            if (def_block[v] != block) {
               def_pos[v] = -1;
               last_use[v] = -1;
               use_count[v] = 0;
               locked_as_root[v] = false;
            }
         }
      }
      for (unsigned i = 0; i < nr_ins; ++i) {
         const agx_instr *I = ins_arr[i];
         agx_foreach_ssa_src(I, s) {
            const unsigned v = I->src[s].value;
            if (v >= orig_alloc)
               continue;
            last_use[v] = (int32_t)i;
            use_count[v]++;
         }
      }

      /* Build per-SSA use position arrays only for candidate defs in this block. */
      struct util_dynarray uses_pos = UTIL_DYNARRAY_INIT;

      for (unsigned i = 0; i < nr_ins; ++i) {
         agx_instr *I = ins_arr[i];
         if (!remat_chain_is_pure_alu(I, uniforms_written))
            continue;

         const unsigned v = I->dest[0].value;
         if (v >= orig_alloc || BITSET_TEST(pinned_out, v) ||
             locked_as_root[v] || use_count[v] == 0)
            continue;

         const uint8_t sz_v = size16[v];
         if (last_use[v] <= (int32_t)i + 16)
            continue;

         /* Walk pure single-SSA-root chain up to length 4. */
         agx_instr *chain[4];
         unsigned chain_len = 0;
         unsigned cur = v;
         unsigned root = ~0u;

         while (chain_len < 4) {
            agx_instr *J = def_instr[cur];
            if (!J || def_block[cur] != block ||
                !remat_chain_is_pure_alu(J, uniforms_written) ||
                size16[cur] > sz_v) {
               root = ~0u;
               break;
            }
            const unsigned s = remat_chain_single_ssa_src(
               ctx, J, def_instr, orig_alloc, uniforms_written);
            if (s == ~0u || s >= orig_alloc) {
               root = ~0u;
               break;
            }
            chain[chain_len++] = J;

            /* Stop if s is a valid root candidate (already live past def of v,
             * or defined in another block, or has multiple uses, or is not a
             * single-use pure ALU intermediate). */
            const bool s_can_continue =
               def_block[s] == block && !BITSET_TEST(pinned_out, s) &&
               use_count[s] == 1 && def_instr[s] &&
               remat_chain_is_pure_alu(def_instr[s], uniforms_written) &&
               size16[s] <= sz_v && chain_len < 4;

            if (!s_can_continue) {
               root = s;
               break;
            }
            cur = s;
         }

         if (root == ~0u || size16[root] > sz_v)
            continue;

         const bool root_pinned = BITSET_TEST(pinned_out, root);
         const int32_t root_end = root_pinned ? (int32_t)nr_ins : last_use[root];
         if (root_end <= (int32_t)i)
            continue;

         /* Gather each use instruction once. For a single source operand
          * last_use already identifies the only possible instruction.
          * Recheck the operand as with a multi-use value.
          */
         util_dynarray_clear(&uses_pos);
         const unsigned last = last_use[v];
         const unsigned first = use_count[v] == 1 ? last : i + 1;
         for (unsigned p = first; p <= last; ++p) {
            const agx_instr *U = ins_arr[p];
            bool reads_v = false;
            agx_foreach_ssa_src(U, s) {
               if (U->src[s].value == v) {
                  reads_v = true;
                  break;
               }
            }
            if (reads_v)
               util_dynarray_append(&uses_pos, p);
         }

         const unsigned nu = util_dynarray_num_elements(&uses_pos, unsigned);
         if (nu == 0)
            continue;
         const unsigned *uarr = uses_pos.data;

         /* Find best gap (gap_start, gap_end) where v and root overlap across a
          * pressure peak > local_budget. */
         unsigned best_gap_start = 0, best_gap_end = 0;
         unsigned best_use = 0;
         signed best_overlap_peak = local_budget;

         for (unsigned g = 0; g < nu; ++g) {
            const unsigned gs = (g == 0) ? i : uarr[g - 1];
            const unsigned ge = uarr[g];
            if (ge <= gs + 16)
               continue;
            if ((int32_t)gs >= root_end)
               continue;

            const unsigned overlap_hi = MIN2(ge, (unsigned)root_end);
            signed overlap_peak = 0;
            for (unsigned p = gs + 1; p < overlap_hi; ++p)
               overlap_peak = MAX2(overlap_peak, pressure[p]);

            if (overlap_peak <= best_overlap_peak)
               continue;

            /* v (size sz_v) is already live at `ge` (included in pressure[ge])
             * and size16[root] <= sz_v, so cloning the chain right before `ge`
             * only adds any dead auxiliary constant def cloned locally. */
            signed aux_const_sz = 0;
            for (unsigned step = 0; step < chain_len; ++step) {
               const agx_instr *orig = chain[step];
               agx_foreach_ssa_src(orig, cs) {
                  const unsigned cv = orig->src[cs].value;
                  if (cv >= orig_alloc)
                     continue;
                  if (remat_chain_is_const_def(ctx, def_instr[cv],
                                               uniforms_written) &&
                      !BITSET_TEST(pinned_out, cv) &&
                      last_use[cv] < (int32_t)ge) {
                     aux_const_sz = MAX2(aux_const_sz, (signed)size16[cv]);
                  }
               }
            }
            const bool allow_plateau =
               !optional_sampled_cap || block_peak <= local_budget + 32;
            const signed remat_peak =
               allow_plateau ? (pressure[ge] + aux_const_sz)
                             : (pressure[ge] + sz_v);
            const signed allowed_peak =
               (allow_plateau && (gs == i || (ge - gs >= 32 && aux_const_sz == 0)))
                  ? MAX2(local_budget, overlap_peak)
                  : MAX2(local_budget, overlap_peak - sz_v);
            if (remat_peak > allowed_peak)
               continue;

            best_overlap_peak = overlap_peak;
            best_gap_start = gs;
            best_gap_end = ge;
            best_use = g;
         }

         if (best_overlap_peak <= local_budget)
            continue;

         /* Clone the chain right before ins_arr[best_gap_end]. */
         agx_builder b =
            agx_init_builder(ctx, agx_before_instr(ins_arr[best_gap_end]));
         agx_index cur_val = agx_get_index(root, def_instr[root]
                                              ? def_instr[root]->dest[0].size
                                              : AGX_SIZE_32);
         /* Match exact size/channels of the root operand in the innermost op. */
         const agx_instr *inner = chain[chain_len - 1];
         agx_foreach_ssa_src(inner, s) {
            if (inner->src[s].value == root) {
               cur_val = inner->src[s];
               cur_val.abs = false;
               cur_val.neg = false;
               cur_val.kill = false;
               break;
            }
         }
         unsigned prev_orig = root;

         for (unsigned step = chain_len; step-- > 0;) {
            const agx_instr *orig = chain[step];
            agx_index next_dst = agx_temp_like(ctx, orig->dest[0]);
            agx_instr *cloned =
               remat_clone_instr(&b, orig, next_dst, prev_orig, cur_val);
            /* If an auxiliary constant source died before best_gap_end, clone
             * it locally right before `cloned` so we never extend its live range.
             * Rewrite every matching SSA source on `cloned` to the same temp so
             * tied-operand forms such as fmin/fmax fcmpsel(a, b, a, b, LTN/GTN)
             * stay tied and do not duplicate the constant materialization. */
            agx_foreach_ssa_src(cloned, cs) {
               const unsigned cv = cloned->src[cs].value;
               if (cv == cur_val.value || cv >= orig_alloc)
                  continue;
               if (remat_chain_is_const_def(ctx, def_instr[cv], uniforms_written) &&
                   !BITSET_TEST(pinned_out, cv) &&
                   last_use[cv] < (int32_t)best_gap_end) {
                  agx_builder cb = agx_init_builder(ctx, agx_before_instr(cloned));
                  agx_index ctmp = agx_temp_like(ctx, def_instr[cv]->dest[0]);
                  remat_clone_instr(&cb, def_instr[cv], ctmp, ~0u, agx_null());
                  agx_foreach_ssa_src(cloned, cs2) {
                     if (cloned->src[cs2].value == cv) {
                        cloned->src[cs2].value = ctmp.value;
                        cloned->src[cs2].kill = false;
                     }
                  }
               }
            }
            prev_orig = orig->dest[0].value;
            cur_val = next_dst;
         }

         /* Cloning inserts new instructions without changing ins_arr.
          * Revisit just the recorded uses in the chosen suffix. Rewrite
          * every matching operand, including tied sources.
          */
         assert(best_use < nu && uarr[best_use] == best_gap_end);
         for (unsigned u = best_use; u < nu; ++u) {
            agx_instr *U = ins_arr[uarr[u]];
            agx_foreach_ssa_src(U, s) {
               if (U->src[s].value == v) {
                  U->src[s].value = cur_val.value;
                  U->src[s].kill = false;
               }
            }
         }

         /* Update incremental pressure[] and root_end. */
         const unsigned overlap_hi = MIN2(best_gap_end, (unsigned)root_end);
         for (unsigned p = best_gap_start + 1; p < overlap_hi; ++p)
            pressure[p] -= sz_v;
         const signed tail_delta = (signed)size16[root] - (signed)sz_v;
         if (tail_delta != 0) {
            for (unsigned p = overlap_hi; p < best_gap_end; ++p)
               pressure[p] += tail_delta;
         }
         if (!root_pinned && (int32_t)best_gap_end > last_use[root])
            last_use[root] = (int32_t)best_gap_end;
         last_use[v] = (best_gap_start == i) ? -1 : (int32_t)best_gap_start;

         locked_as_root[root] = true;
         progress = true;

         /* When splitting a later gap on a hard-spilling or near-budget block,
          * re-inspect this instruction with its shortened last_use[v] so a
          * dead prefix gap [i .. first_use] can also sink cleanly. */
         if ((!optional_sampled_cap || block_peak <= local_budget + 32) &&
             best_gap_start > i && last_use[v] > (int32_t)i + 16)
            i--;
      }

      util_dynarray_fini(&uses_pos);
      free(ins_arr);
      free(pressure);
   }

   /* Cross-block pure ALU live-range splitting on AGX3:
    * When a pure scalar 1-op ALU value v = f(srcs...) is live-through one or
    * more high-pressure bottleneck blocks H (spilling blocks > spill_budget,
    * or all-or-nothing occupancy-cliff blocks above the next higher occupancy
    * tier), and every block U reachable from H that uses v already has all of
    * f's SSA sources live-in without entering a deeper loop or rewriting phis,
    * clone f right before the first use of v in each such U. This kills v
    * across H without raising register pressure in any block. */
   const bool compute_split_trial =
      ctx->compute_split_remat && agx3_compute_trial_elig;
   const bool occupancy_trial =
      ctx->occupancy_remat_cap && !ctx->is_preamble &&
      ((agx_isa_is_agx3(ctx->key->dev.encoding) &&
        (ctx->stage == MESA_SHADER_FRAGMENT ||
         ((ctx->stage == MESA_SHADER_COMPUTE ||
           ctx->stage == MESA_SHADER_VERTEX) &&
          ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B))) ||
       (ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX2 &&
        (ctx->stage == MESA_SHADER_COMPUTE ||
         ctx->stage == MESA_SHADER_FRAGMENT ||
         ctx->stage == MESA_SHADER_VERTEX)));
   const bool trial_extended_remat = compute_split_trial || occupancy_trial;
   const bool m5_compute_remat =
      ctx->key && ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3C &&
      ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble;
   /* Allow single-pass cross-block pure-ALU splitting on AGX3B/AGX3C to
    * rematerialize dead immutable operands and split 3-SSA-src ALUs across
    * spilling bottlenecks or all-or-nothing occupancy cliffs, without opening
    * trial-only partial commits or occupancy_remat_cap targeting. */
   const bool extended_remat = trial_extended_remat || !ctx->is_preamble;
   const unsigned nr_blocks = ctx->num_blocks;
   const bool check_occ_cap =
      trial_extended_remat && ctx->occupancy_remat_cap > 0;
   signed cb_min_thresh = MIN2(spill_budget, 104);
   if (check_occ_cap)
      cb_min_thresh = MIN2(cb_min_thresh, (signed)ctx->occupancy_remat_cap);
   if (nr_blocks > 1 &&
       (cb_min_thresh <= 0 ||
        shader_ra_demand_upper_bound(ctx) > (uint64_t)cb_min_thresh)) {
      if (progress)
         agx_compute_liveness(ctx);

      BITSET_DECLARE(cb_live_stack, 4096);
      BITSET_WORD *cb_live = ctx->alloc <= 4096 ? cb_live_stack
                                                : BITSET_CALLOC(ctx->alloc);
      if (cb_live == cb_live_stack)
         memset(cb_live_stack, 0, BITSET_BYTES(ctx->alloc));

      uint8_t stack_ra_size16[1024];
      uint8_t *ra_size16 = ctx->alloc <= ARRAY_SIZE(stack_ra_size16)
                              ? stack_ra_size16
                              : calloc(ctx->alloc, sizeof(*ra_size16));
      if (ra_size16 == stack_ra_size16)
         memset(stack_ra_size16, 0, ctx->alloc * sizeof(*ra_size16));

      signed stack_ra_peaks[128];
      signed *ra_peaks = nr_blocks <= ARRAY_SIZE(stack_ra_peaks)
                            ? stack_ra_peaks
                            : calloc(nr_blocks, sizeof(*ra_peaks));
      if (ra_peaks == stack_ra_peaks)
         memset(stack_ra_peaks, 0, nr_blocks * sizeof(*ra_peaks));

      if (cb_live && ra_size16 && ra_peaks) {
         agx_foreach_instr_global(ctx, I) {
            agx_foreach_ssa_dest(I, d) {
               const unsigned dv = I->dest[d].value;
               if (dv >= ctx->alloc)
                  continue;
               ra_size16[dv] =
                  util_next_power_of_two(agx_index_size_16(I->dest[d]));
            }
         }

         bool has_loop = false;
         signed prog_ra_peak = 0;
         agx_foreach_block(ctx, block) {
            has_loop |= block->loop_header;
            if (block->index >= nr_blocks)
               continue;
            ra_peaks[block->index] =
               ilp_block_ra_demand_live(ctx, block, ra_size16, cb_live);
            prog_ra_peak = MAX2(prog_ra_peak, ra_peaks[block->index]);
         }

         const bool spill_mode = prog_ra_peak > spill_budget;
         signed targets[2] = {0, 0};
         unsigned nr_targets = 0;

         if (check_occ_cap && prog_ra_peak > ctx->occupancy_remat_cap) {
            targets[nr_targets++] = ctx->occupancy_remat_cap;
         } else if (spill_mode) {
            if (!optional_sampled_cap || !has_loop ||
                prog_ra_peak <= spill_budget + 32) {
               targets[nr_targets++] = spill_budget;
            }
         } else if (prog_ra_peak > 104) {
            const signed raw_target = agx_prev_occupancy_tier_max(prog_ra_peak);
            if (raw_target > 0 && prog_ra_peak - raw_target <= 24) {
               bool ra_remat_already_reaches = false;
               if (!has_loop && !ctx->key->is_helper) {
                  uint8_t stack_remat_size16[1024];
                  uint8_t *remat_size16 =
                     ctx->alloc <= ARRAY_SIZE(stack_remat_size16)
                        ? stack_remat_size16
                        : calloc(ctx->alloc, sizeof(*remat_size16));
                  if (remat_size16 == stack_remat_size16)
                     memset(stack_remat_size16, 0,
                            ctx->alloc * sizeof(*remat_size16));
                  if (remat_size16) {
                     agx_foreach_instr_global(ctx, I) {
                        const bool is_remat =
                           I->op == AGX_OPCODE_MOV_IMM ||
                           (!uniforms_written &&
                            agx_can_rematerialize_uniform(ctx, I));
                        agx_foreach_ssa_dest(I, d) {
                           const unsigned dv = I->dest[d].value;
                           if (dv < ctx->alloc)
                              remat_size16[dv] = is_remat ? 0 : ra_size16[dv];
                        }
                     }
                     const signed remat_slack =
                        4 + (signed)MAX2(2u, agx_reserved_registers(ctx));
                     /* Since remat_size16[v] <= ra_size16[v], a block's remat
                      * peak cannot exceed its RA peak; only test blocks that
                      * could push prog_remat_peak + remat_slack above
                      * raw_target. */
                     ra_remat_already_reaches = true;
                     agx_foreach_block(ctx, block) {
                        if (block->index >= nr_blocks ||
                            ra_peaks[block->index] + remat_slack <= raw_target)
                           continue;
                        if (ilp_block_ra_demand_live(ctx, block, remat_size16,
                                                     cb_live) +
                               remat_slack >
                            raw_target) {
                           ra_remat_already_reaches = false;
                           break;
                        }
                     }
                  }
                  if (remat_size16 != stack_remat_size16)
                     free(remat_size16);
               }

               if (!ra_remat_already_reaches) {
                  /* If ilp_block_ra_demand sits within 6 halves of raw_target,
                   * actual RA coloring may already be <= raw_target; try the
                   * next deeper occupancy tier first, falling back to
                   * raw_target. */
                  if (prog_ra_peak - raw_target <= 6 && raw_target > 104) {
                     const signed deeper =
                        agx_prev_occupancy_tier_max(raw_target);
                     if (deeper > 0 && prog_ra_peak - deeper <= 24)
                        targets[nr_targets++] = deeper;
                  }
                  targets[nr_targets++] = raw_target;
               }
            }
         }

         unsigned *loop_depth = NULL;
         unsigned *loop_end = NULL;
         unsigned *inner_loop_lo = NULL;
         unsigned *inner_loop_hi = NULL;
         agx_block **blk_by_idx = NULL;
         bool *cb_locked = NULL;
         bool *cb_split = NULL;
         BITSET_WORD *reach = NULL;
         BITSET_WORD *relieved_hot = NULL;
         unsigned *bfs_q = NULL;

         if (nr_targets > 0) {
            loop_depth = calloc(nr_blocks, sizeof(*loop_depth));
            loop_end = calloc(nr_blocks, sizeof(*loop_end));
            inner_loop_lo = malloc(nr_blocks * sizeof(*inner_loop_lo));
            inner_loop_hi = malloc(nr_blocks * sizeof(*inner_loop_hi));
            blk_by_idx = calloc(nr_blocks, sizeof(*blk_by_idx));
            cb_locked = calloc(orig_alloc, sizeof(*cb_locked));
            cb_split = calloc(orig_alloc, sizeof(*cb_split));
            reach = BITSET_CALLOC(nr_blocks);
            relieved_hot = BITSET_CALLOC(nr_blocks);
            bfs_q = malloc(nr_blocks * sizeof(*bfs_q));

            if (loop_depth && loop_end && inner_loop_lo && inner_loop_hi &&
                blk_by_idx && cb_locked && cb_split && reach && relieved_hot &&
                bfs_q) {
               /* Sentinel: inner_loop_hi[idx] == nr_blocks means block idx is
                * not in any loop (strictly wider than any real [lo, hi] with
                * hi < nr_blocks). */
               for (unsigned idx = 0; idx < nr_blocks; ++idx) {
                  inner_loop_lo[idx] = 0;
                  inner_loop_hi[idx] = nr_blocks;
               }
               agx_foreach_block(ctx, block) {
                  if (block->index < nr_blocks)
                     blk_by_idx[block->index] = block;
               }

               agx_foreach_block(ctx, block) {
                  agx_foreach_successor(block, succ) {
                     if (succ->loop_header && succ->index <= block->index &&
                         succ->index < nr_blocks) {
                        const unsigned hi = MIN2(block->index, nr_blocks - 1);
                        if (hi + 1 > loop_end[succ->index])
                           loop_end[succ->index] = hi + 1;
                     }
                  }
               }
               for (unsigned lo = 0; lo < nr_blocks; ++lo) {
                  if (!loop_end[lo])
                     continue;
                  const unsigned hi = loop_end[lo] - 1;
                  for (unsigned idx = lo; idx <= hi; ++idx) {
                     loop_depth[idx]++;
                     if (hi - lo < inner_loop_hi[idx] - inner_loop_lo[idx]) {
                        inner_loop_lo[idx] = lo;
                        inner_loop_hi[idx] = hi;
                     }
                  }
               }
            } else {
               nr_targets = 0;
            }
         }

         for (unsigned ti = 0; ti < nr_targets; ++ti) {
            const signed target = targets[ti];
            memset(cb_locked, 0, orig_alloc * sizeof(*cb_locked));
            memset(cb_split, 0, orig_alloc * sizeof(*cb_split));

            struct util_dynarray hot_blks = UTIL_DYNARRAY_INIT;
            signed *rem_over = calloc(nr_blocks, sizeof(*rem_over));
            agx_foreach_block(ctx, block) {
               if (block->index < nr_blocks &&
                   ra_peaks[block->index] > target) {
                  util_dynarray_append(&hot_blks, block);
                  rem_over[block->index] = ra_peaks[block->index] - target;
               }
            }

            struct cb_cand {
               unsigned v;
               unsigned nr_use_blks;
               agx_block *use_blks[8];
            };
            struct util_dynarray cands = UTIL_DYNARRAY_INIT;
            bool committed_this_target = false;

            if (rem_over &&
                util_dynarray_num_elements(&hot_blks, agx_block *) > 0) {
               agx_block **hot = hot_blks.data;
               const unsigned nr_hot =
                  util_dynarray_num_elements(&hot_blks, agx_block *);
               BITSET_WORD *cand_set = BITSET_CALLOC(orig_alloc);

               /* The hot blocks each value is live through, in hot_blks order:
                * hot_list[hot_off[v]] .. hot_list[hot_off[v + 1] - 1]. Testing
                * every hot block's sparse live sets for every candidate costs
                * candidates x hot blocks tree lookups, which is most of the
                * compile time of a large spilling shader. */
               uint32_t *hot_off = calloc(orig_alloc + 1, sizeof(*hot_off));
               uint32_t *hot_pos = malloc(orig_alloc * sizeof(*hot_pos));
               BITSET_WORD *out_set = BITSET_CALLOC(orig_alloc);
               uint32_t *hot_list = NULL;
               if (cand_set && hot_off && hot_pos && out_set) {
                  for (unsigned pass = 0; pass < 2; ++pass) {
                     for (unsigned h = 0; h < nr_hot; ++h) {
                        agx_block *H = hot[h];
                        U_SPARSE_BITSET_FOREACH_SET(&H->live_out, v) {
                           if (v < orig_alloc)
                              BITSET_SET(out_set, v);
                        }
                        U_SPARSE_BITSET_FOREACH_SET(&H->live_in, v) {
                           if (v >= orig_alloc || !BITSET_TEST(out_set, v))
                              continue;
                           if (pass == 0) {
                              BITSET_SET(cand_set, v);
                              hot_off[v + 1]++;
                           } else {
                              hot_list[hot_pos[v]++] = h;
                           }
                        }
                        U_SPARSE_BITSET_FOREACH_SET(&H->live_out, v) {
                           if (v < orig_alloc)
                              BITSET_CLEAR(out_set, v);
                        }
                     }
                     if (pass == 0) {
                        for (unsigned v = 0; v < orig_alloc; ++v)
                           hot_off[v + 1] += hot_off[v];
                        memcpy(hot_pos, hot_off, orig_alloc * sizeof(*hot_pos));
                        hot_list = malloc(MAX2(hot_off[orig_alloc], 1) *
                                          sizeof(*hot_list));
                        if (!hot_list)
                           break;
                     }
                  }
               }
               free(hot_pos);
               free(out_set);

               /* Hot blocks still over the target. rem_over only decreases. */
               unsigned nr_over = nr_hot;

               if (cand_set && hot_off && hot_list) {
                  unsigned v;
                  BITSET_FOREACH_SET(v, cand_set, orig_alloc) {
                     if (cb_locked[v] || cb_split[v])
                        continue;
                     agx_instr *I = def_instr[v];
                     agx_block *def_b = def_block[v];
                     if (!I || !def_b || def_b->index >= nr_blocks)
                        continue;
                     if (!remat_chain_is_pure_alu(I, uniforms_written))
                        continue;

                     unsigned ssa_srcs[3];
                     unsigned nr_ssa_srcs = 0;
                     bool src_ok = true;
                     agx_foreach_ssa_src(I, s) {
                        const unsigned sv = I->src[s].value;
                        if (sv >= orig_alloc || cb_split[sv]) {
                           src_ok = false;
                           break;
                        }
                        /* An immutable operand can be recreated at the use
                         * without carrying it across the bottleneck. */
                        if (extended_remat &&
                            remat_is_imm_or_uniform(ctx, def_instr[sv],
                                                    uniforms_written))
                           continue;
                        bool duplicate = false;
                        for (unsigned k = 0; k < nr_ssa_srcs; ++k)
                           duplicate |= sv == ssa_srcs[k];
                        if (duplicate)
                           continue;
                        if (nr_ssa_srcs >= (extended_remat ? 3 : 2)) {
                           src_ok = false;
                           break;
                        }
                        ssa_srcs[nr_ssa_srcs++] = sv;
                     }
                     if (!src_ok || (!extended_remat && nr_ssa_srcs == 0))
                        continue;

                     memset(reach, 0, BITSET_BYTES(nr_blocks));
                     memset(relieved_hot, 0, BITSET_BYTES(nr_blocks));
                     unsigned qh = 0, qt = 0;
                     unsigned hits_hot = 0;

                     for (uint32_t k = hot_off[v]; k < hot_off[v + 1]; ++k) {
                        agx_block *H = hot[hot_list[k]];
                        if (rem_over[H->index] <= 0)
                           continue;

                        bool used_in_H = false;
                        agx_foreach_instr_in_block(H, HI) {
                           agx_foreach_ssa_src(HI, s) {
                              if (HI->src[s].value == v) {
                                 used_in_H = true;
                                 break;
                              }
                           }
                           if (used_in_H)
                              break;
                        }
                        if (used_in_H)
                           continue;

                        hits_hot++;
                        BITSET_SET(relieved_hot, H->index);
                        agx_foreach_successor(H, succ) {
                           if (succ->index < nr_blocks &&
                               !BITSET_TEST(reach, succ->index)) {
                              BITSET_SET(reach, succ->index);
                              bfs_q[qt++] = succ->index;
                           }
                        }
                     }
                     if (!hits_hot)
                        continue;

                     bool reach_ok = true;
                     while (qh < qt) {
                        const unsigned bi = bfs_q[qh++];
                        agx_block *B = blk_by_idx[bi];
                        if (!B)
                           continue;
                        if (B == def_b) {
                           reach_ok = false;
                           break;
                        }
                        agx_foreach_successor(B, succ) {
                           if (succ->index < nr_blocks &&
                               !BITSET_TEST(reach, succ->index)) {
                              BITSET_SET(reach, succ->index);
                              bfs_q[qt++] = succ->index;
                           }
                        }
                     }
                     if (!reach_ok)
                        continue;

                     struct cb_cand cand = {.v = v, .nr_use_blks = 0};
                     const unsigned def_depth = loop_depth[def_b->index];

                     unsigned bi;
                     BITSET_FOREACH_SET(bi, reach, nr_blocks) {
                        agx_block *U = blk_by_idx[bi];
                        if (!U)
                           continue;

                        bool phi_use = false;
                        int32_t first_v_pos = -1;
                        int32_t last_src_pos[3] = {-1, -1, -1};
                        int32_t pos = 0;

                        agx_foreach_instr_in_block(U, UI) {
                           if (UI->op == AGX_OPCODE_PHI) {
                              agx_foreach_ssa_src(UI, s) {
                                 if (UI->src[s].value == v)
                                    phi_use = true;
                              }
                           } else {
                              agx_foreach_ssa_src(UI, s) {
                                 const unsigned sv = UI->src[s].value;
                                 if (sv == v && first_v_pos < 0)
                                    first_v_pos = pos;
                                 for (unsigned k = 0; k < nr_ssa_srcs; ++k) {
                                    if (sv == ssa_srcs[k])
                                       last_src_pos[k] = pos;
                                 }
                              }
                           }
                           pos++;
                        }

                        if (phi_use) {
                           reach_ok = false;
                           break;
                        }
                        if (first_v_pos < 0)
                           continue;

                        /* Allow sinking a single-root pure ALU into an outer
                         * loop block whose innermost loop encloses a nested
                         * hot bottleneck block the candidate relieves (e.g.
                         * pre-loop matrix selects used in an outer loop and
                         * carried across a high-pressure inner raymarch loop).
                         * Do not sink into an unrelated loop at shallower
                         * depth. */
                        bool allow_outer_loop_sink = false;
                        const bool agx3b_outer_sink =
                           ctx->key &&
                           ctx->key->dev.encoding == AGX_ISA_ENCODING_AGX3B &&
                           ctx->stage == MESA_SHADER_COMPUTE &&
                           !ctx->is_preamble &&
                           (trial_extended_remat || !spill_mode);
                        if ((m5_compute_remat || agx3b_outer_sink) &&
                            nr_ssa_srcs <= 1 &&
                            loop_depth[bi] > 0 &&
                            inner_loop_hi[bi] < nr_blocks) {
                           unsigned hi_idx;
                           BITSET_FOREACH_SET(hi_idx, relieved_hot, nr_blocks) {
                              if (loop_depth[bi] < loop_depth[hi_idx] &&
                                  inner_loop_lo[bi] <= hi_idx &&
                                  hi_idx <= inner_loop_hi[bi]) {
                                 allow_outer_loop_sink = true;
                                 break;
                              }
                           }
                        }
                        if ((loop_depth[bi] > def_depth &&
                             !allow_outer_loop_sink) ||
                            cand.nr_use_blks >= ARRAY_SIZE(cand.use_blks) ||
                            !u_sparse_bitset_test(&U->live_in, v)) {
                           reach_ok = false;
                           break;
                        }

                        for (unsigned k = 0; k < nr_ssa_srcs; ++k) {
                           const unsigned sv = ssa_srcs[k];
                           if (!u_sparse_bitset_test(&U->live_in, sv)) {
                              reach_ok = false;
                              break;
                           }
                           const bool sv_still_live =
                              u_sparse_bitset_test(&U->live_out, sv) ||
                              last_src_pos[k] >= first_v_pos;
                           /* A live source overlaps the clone. A dead source
                            * can be replaced only by one result that is no wider.
                            */
                           if (!sv_still_live &&
                               !(nr_ssa_srcs == 1 &&
                                 ra_size16[sv] <= ra_size16[v])) {
                              reach_ok = false;
                              break;
                           }
                        }
                        if (!reach_ok)
                           break;

                        cand.use_blks[cand.nr_use_blks++] = U;
                     }

                     if (!reach_ok || cand.nr_use_blks == 0)
                        continue;

                     util_dynarray_append(&cands, cand);
                     cb_split[v] = true;
                     for (unsigned k = 0; k < nr_ssa_srcs; ++k)
                        cb_locked[ssa_srcs[k]] = true;

                     for (uint32_t k = hot_off[v]; k < hot_off[v + 1]; ++k) {
                        agx_block *H = hot[hot_list[k]];
                        if (rem_over[H->index] <= 0)
                           continue;
                        bool used_in_H = false;
                        agx_foreach_instr_in_block(H, HI) {
                           agx_foreach_ssa_src(HI, s) {
                              if (HI->src[s].value == v) {
                                 used_in_H = true;
                                 break;
                              }
                           }
                           if (used_in_H)
                              break;
                        }
                        if (!used_in_H) {
                           rem_over[H->index] -= (signed)ra_size16[v];
                           if (rem_over[H->index] <= 0)
                              nr_over--;
                        }
                     }

                     if (!nr_over)
                        break;
                  }
               }

               free(cand_set);
               free(hot_off);
               free(hot_list);

               bool commit_cb =
                  util_dynarray_num_elements(&cands, struct cb_cand) > 0;
               if (!spill_mode && !trial_extended_remat) {
                  util_dynarray_foreach(&hot_blks, agx_block *, hp) {
                     if (rem_over[(*hp)->index] > 0) {
                        commit_cb = false;
                        break;
                     }
                  }
               }

               if (commit_cb) {
                  util_dynarray_foreach(&cands, struct cb_cand, cp) {
                     const unsigned v = cp->v;
                     const agx_instr *orig = def_instr[v];
                     for (unsigned ui = 0; ui < cp->nr_use_blks; ++ui) {
                        agx_block *U = cp->use_blks[ui];
                        agx_instr *first_use = NULL;
                        agx_foreach_instr_in_block(U, UI) {
                           if (UI->op == AGX_OPCODE_PHI)
                              continue;
                           agx_foreach_ssa_src(UI, s) {
                              if (UI->src[s].value == v) {
                                 first_use = UI;
                                 break;
                              }
                           }
                           if (first_use)
                              break;
                        }
                        if (!first_use)
                           continue;

                        /* Nothing may separate the instructions past the logical
                         * end. If one of them reads v first, put the clone, and
                         * the operands cloned before it, ahead of all of them. */
                        agx_builder b = agx_init_builder(
                           ctx, instr_after_logical_end(first_use)
                                   ? agx_after_block_logical(U)
                                   : agx_before_instr(first_use));
                        agx_index clone_dst = agx_temp_like(ctx, orig->dest[0]);
                        agx_instr *clone =
                           remat_clone_instr(&b, orig, clone_dst, ~0u, agx_null());

                        if (extended_remat) {
                           agx_foreach_ssa_src(clone, s) {
                              unsigned sv = clone->src[s].value;
                              if (sv >= orig_alloc)
                                 continue;
                              agx_instr *def = def_instr[sv];
                              if (!remat_is_imm_or_uniform(ctx, def,
                                                          uniforms_written))
                                 continue;
                              agx_builder cb =
                                 agx_init_builder(ctx, agx_before_instr(clone));
                              agx_index tmp = agx_temp_like(ctx, def->dest[0]);
                              remat_clone_instr(&cb, def, tmp, ~0u, agx_null());
                              agx_foreach_ssa_src(clone, s2) {
                                 if (clone->src[s2].value == sv) {
                                    clone->src[s2].value = tmp.value;
                                    clone->src[s2].kill = false;
                                 }
                              }
                           }
                        }

                        agx_foreach_instr_in_block(U, UI) {
                           if (UI->op == AGX_OPCODE_PHI)
                              continue;
                           agx_foreach_ssa_src(UI, s) {
                              if (UI->src[s].value == v) {
                                 UI->src[s].value = clone_dst.value;
                                 UI->src[s].kill = false;
                              }
                           }
                        }
                     }
                     progress = true;
                  }
                  committed_this_target = true;
               }

               if (!spill_mode && ctx->occupancy_remat_cap != 0 &&
                   ctx->m5_dense_sample_cap == 0 &&
                   ctx->stage == MESA_SHADER_COMPUTE && !ctx->is_preamble &&
                   is_agx3 && nr_over > 0) {
                  if (commit_cb)
                     agx_compute_liveness(ctx);
                  if (remat_readonly_local_loads(ctx, target, hot, nr_hot,
                                                 loop_depth, blk_by_idx,
                                                 nr_blocks,
                                                 commit_cb ? cb_split : NULL,
                                                 orig_alloc, reach, bfs_q)) {
                     progress = true;
                     committed_this_target = true;
                  }
               }
            }

            util_dynarray_fini(&cands);
            util_dynarray_fini(&hot_blks);
            free(rem_over);
            if (committed_this_target)
               break;
         }

         free(loop_depth);
         free(loop_end);
         free(inner_loop_lo);
         free(inner_loop_hi);
         free(blk_by_idx);
         free(cb_locked);
         free(cb_split);
         free(reach);
         free(relieved_hot);
         free(bfs_q);
      }

      if (ra_peaks != stack_ra_peaks)
         free(ra_peaks);
      if (ra_size16 != stack_ra_size16)
         free(ra_size16);
      if (cb_live != cb_live_stack)
         free(cb_live);
   }

   /* Clear liveness kill flags as agx_pressure_schedule() does. */
   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   free(size16);
   free(def_instr);
   free(def_block);
   free(def_pos);
   free(last_use);
   free(use_count);
   free(locked_as_root);
   free(live);
   free(pinned_out);
   return progress;
}

bool
agx_remat_high_pressure_chains(agx_context *ctx)
{
   return agx_remat_high_pressure_chains_ex(ctx, false);
}

static bool
is_fifo_sample_op(const agx_instr *I)
{
   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD;
}

static bool
is_pure_sample_consumer_alu(const agx_instr *I)
{
   if (instr_after_logical_end(I))
      return false;

   switch (I->op) {
   case AGX_OPCODE_PHI:
   case AGX_OPCODE_SPLIT:
   case AGX_OPCODE_COLLECT:
   case AGX_OPCODE_POP_EXEC:
   case AGX_OPCODE_DEVICE_LOAD:
   case AGX_OPCODE_LOCAL_LOAD:
   case AGX_OPCODE_STACK_LOAD:
   case AGX_OPCODE_LOAD_CPROG_AGX3:
   case AGX_OPCODE_QUAD_REDUCE:
   case AGX_OPCODE_SIMD_REDUCE:
   case AGX_OPCODE_QUAD_PREFIX:
   case AGX_OPCODE_SIMD_PREFIX:
   case AGX_OPCODE_SHUFFLE:
   case AGX_OPCODE_SHUFFLE_XOR:
   case AGX_OPCODE_SHUFFLE_UP:
   case AGX_OPCODE_SHUFFLE_DOWN:
   case AGX_OPCODE_QUAD_SHUFFLE:
   case AGX_OPCODE_QUAD_SHUFFLE_XOR:
   case AGX_OPCODE_QUAD_SHUFFLE_UP:
   case AGX_OPCODE_QUAD_SHUFFLE_DOWN:
   case AGX_OPCODE_BALLOT:
   case AGX_OPCODE_QUAD_BALLOT:
   case AGX_OPCODE_ICMP_BALLOT:
   case AGX_OPCODE_FCMP_BALLOT:
   case AGX_OPCODE_ICMP_QUAD_BALLOT:
   case AGX_OPCODE_FCMP_QUAD_BALLOT:
      return false;
   default:
      break;
   }

   return hoist_is_pure_addr_producer(I);
}

static bool
order_fifo_sample_consumers_block(agx_context *ctx, agx_block *block,
                                  const uint8_t *ra_size16, void *memctx)
{
   unsigned num_samples = 0;
   unsigned blk_len = 0;
   agx_foreach_instr_in_block(block, I) {
      if (is_fifo_sample_op(I))
         num_samples++;
      blk_len++;
   }
   if (num_samples < 2 || blk_len < 4)
      return false;

   const unsigned alloc = MAX2(ctx->alloc, 1u);
   unsigned *sample_ord = ralloc_array(memctx, unsigned, alloc);
   unsigned *blk_uses = rzalloc_array(memctx, unsigned, alloc);
   int *def_in_run = ralloc_array(memctx, int, alloc);
   agx_instr **saved = ralloc_array(memctx, agx_instr *, blk_len);
   if (!sample_ord || !blk_uses || !def_in_run || !saved)
      return false;

   for (unsigned v = 0; v < alloc; ++v) {
      sample_ord[v] = ~0u;
      def_in_run[v] = -1;
   }

   unsigned next_ord = 0;
   agx_foreach_instr_in_block(block, I) {
      if (is_fifo_sample_op(I)) {
         agx_foreach_ssa_dest(I, d)
            sample_ord[I->dest[d].value] = next_ord;
         next_ord++;
      } else if (I->op == AGX_OPCODE_SPLIT && I->nr_srcs >= 1 &&
                 I->src[0].type == AGX_INDEX_NORMAL &&
                 sample_ord[I->src[0].value] != ~0u) {
         const unsigned ord = sample_ord[I->src[0].value];
         agx_foreach_ssa_dest(I, d)
            sample_ord[I->dest[d].value] = ord;
      }

      agx_foreach_ssa_src(I, s)
         blk_uses[I->src[s].value]++;
   }

   bool block_changed = false;
   agx_instr *cur = agx_first_instr(block);
   while (cur) {
      /* Advance to the start of a pure-ALU run. */
      while (cur && !is_pure_sample_consumer_alu(cur))
         cur = cur->link.next != &block->instructions
                  ? list_entry(cur->link.next, agx_instr, link)
                  : NULL;
      if (!cur)
         break;

      agx_instr *run[128];
      unsigned run_len = 0;
      agx_instr *p = cur;
      while (p && is_pure_sample_consumer_alu(p) && run_len < ARRAY_SIZE(run)) {
         run[run_len++] = p;
         p = p->link.next != &block->instructions
                ? list_entry(p->link.next, agx_instr, link)
                : NULL;
      }
      agx_instr *run_after = p;
      cur = run_after;

      /* Only reorder a tight post-sample consumer cluster immediately
       * following a texture sample (allowing zero-cost sample SPLITs directly
       * between the sample and its first ALU consumer); avoid hoisting
       * consumers across large unrelated regions of a block. */
      if (run_len < 2 || run[0]->link.prev == &block->instructions)
         continue;
      agx_instr *before_run = list_entry(run[0]->link.prev, agx_instr, link);
      while (before_run->op == AGX_OPCODE_SPLIT && before_run->nr_srcs >= 1 &&
             before_run->src[0].type == AGX_INDEX_NORMAL &&
             sample_ord[before_run->src[0].value] != ~0u &&
             before_run->link.prev != &block->instructions) {
         before_run = list_entry(before_run->link.prev, agx_instr, link);
      }
      if (!is_fifo_sample_op(before_run))
         continue;
      if (run_len > 24)
         run_len = 24;

      for (unsigned k = 0; k < run_len; ++k) {
         agx_foreach_ssa_dest(run[k], d)
            def_in_run[run[k]->dest[d].value] = (int)k;
      }

      unsigned direct_ord[128];
      bool dep_sample[128];
      for (unsigned k = 0; k < run_len; ++k) {
         unsigned max_ord = 0;
         bool has_sample = false;
         bool dep = false;
         agx_foreach_ssa_src(run[k], s) {
            const unsigned v = run[k]->src[s].value;
            if (sample_ord[v] != ~0u) {
               has_sample = true;
               max_ord = MAX2(max_ord, sample_ord[v]);
            }
            if (def_in_run[v] >= 0 && dep_sample[def_in_run[v]])
               dep = true;
         }
         direct_ord[k] = has_sample ? max_ord : ~0u;
         dep_sample[k] = has_sample || dep;
      }

      /* Identify first-level sample consumers and attach their exclusive
       * single-user pure addends from earlier in the run. */
      int member_group[128];
      for (unsigned k = 0; k < run_len; ++k)
         member_group[k] = -1;

      struct consumer_group {
         unsigned ord;
         unsigned consumer;
         unsigned helpers[8];
         unsigned nr_helpers;
         bool valid;
      } groups[64];
      unsigned nr_groups = 0;

      for (unsigned k = 0; k < run_len && nr_groups < ARRAY_SIZE(groups); ++k) {
         if (direct_ord[k] == ~0u)
            continue;
         bool reads_sample_dep = false;
         agx_foreach_ssa_src(run[k], s) {
            const unsigned v = run[k]->src[s].value;
            if (def_in_run[v] >= 0 && dep_sample[def_in_run[v]]) {
               reads_sample_dep = true;
               break;
            }
         }
         if (reads_sample_dep)
            continue;

         struct consumer_group *g = &groups[nr_groups];
         g->ord = direct_ord[k];
         g->consumer = k;
         g->nr_helpers = 0;
         g->valid = true;

         /* Attach direct exclusive pure addends (depth 1) whose single SSA
          * dest is not live out and is used solely by run[k]. */
         agx_foreach_ssa_src(run[k], s) {
            const unsigned v = run[k]->src[s].value;
            const int j = def_in_run[v];
            if (j < 0 || member_group[j] >= 0 || dep_sample[j])
               continue;
            if (u_sparse_bitset_test(&block->live_out, v))
               continue;

            unsigned uses_in_k = 0;
            agx_foreach_ssa_src(run[k], s2) {
               if (run[k]->src[s2].value == v)
                  uses_in_k++;
            }
            if (blk_uses[v] != uses_in_k)
               continue;

            /* Helper itself must have no in-run SSA inputs. */
            bool helper_ok = true;
            unsigned nr_ssa_dests = 0;
            agx_foreach_ssa_dest(run[j], d)
               nr_ssa_dests++;
            if (nr_ssa_dests != 1)
               helper_ok = false;
            agx_foreach_ssa_src(run[j], hs) {
               if (def_in_run[run[j]->src[hs].value] >= 0)
                  helper_ok = false;
            }
            if (!helper_ok || g->nr_helpers >= ARRAY_SIZE(g->helpers))
               continue;

            bool dup = false;
            for (unsigned h = 0; h < g->nr_helpers; ++h) {
               if (g->helpers[h] == (unsigned)j)
                  dup = true;
            }
            if (!dup)
               g->helpers[g->nr_helpers++] = (unsigned)j;
         }

         member_group[k] = (int)nr_groups;
         for (unsigned h = 0; h < g->nr_helpers; ++h)
            member_group[g->helpers[h]] = (int)nr_groups;
         nr_groups++;
      }

      /* Drop any group that still depends on a non-group instruction at or
       * after the earliest group member, iterating until fixed point. */
      bool pruned = true;
      unsigned first_group_pos = run_len;
      while (pruned) {
         pruned = false;
         first_group_pos = run_len;
         for (unsigned gi = 0; gi < nr_groups; ++gi) {
            if (!groups[gi].valid)
               continue;
            first_group_pos = MIN2(first_group_pos, groups[gi].consumer);
            for (unsigned h = 0; h < groups[gi].nr_helpers; ++h)
               first_group_pos = MIN2(first_group_pos, groups[gi].helpers[h]);
         }
         for (unsigned gi = 0; gi < nr_groups; ++gi) {
            if (!groups[gi].valid)
               continue;
            const unsigned c = groups[gi].consumer;
            bool bad = false;
            agx_foreach_ssa_src(run[c], s) {
               const int j = def_in_run[run[c]->src[s].value];
               if (j >= (int)first_group_pos && member_group[j] != (int)gi) {
                  bad = true;
                  break;
               }
            }
            if (bad) {
               groups[gi].valid = false;
               member_group[c] = -1;
               for (unsigned h = 0; h < groups[gi].nr_helpers; ++h)
                  member_group[groups[gi].helpers[h]] = -1;
               pruned = true;
            }
         }
      }

      unsigned valid_idx[64];
      unsigned nr_valid = 0;
      for (unsigned gi = 0; gi < nr_groups; ++gi) {
         if (groups[gi].valid)
            valid_idx[nr_valid++] = gi;
      }

      bool out_of_order = false;
      for (unsigned i = 1; i < nr_valid; ++i) {
         if (groups[valid_idx[i]].ord < groups[valid_idx[i - 1]].ord) {
            out_of_order = true;
            break;
         }
      }

      if (nr_valid >= 2 && out_of_order) {
         /* Sort valid_idx by ascending (ord, consumer) via insertion sort. */
         for (unsigned i = 1; i < nr_valid; ++i) {
            unsigned key_gi = valid_idx[i];
            unsigned j = i;
            while (j > 0) {
               unsigned prev_gi = valid_idx[j - 1];
               if (groups[prev_gi].ord < groups[key_gi].ord ||
                   (groups[prev_gi].ord == groups[key_gi].ord &&
                    groups[prev_gi].consumer < groups[key_gi].consumer))
                  break;
               valid_idx[j] = valid_idx[j - 1];
               j--;
            }
            valid_idx[j] = key_gi;
         }

         /* Save original block order and measure demand before reordering. */
         unsigned saved_len = 0;
         agx_foreach_instr_in_block(block, I)
            saved[saved_len++] = I;
         const signed old_demand =
            ilp_block_ra_demand(ctx, block, ra_size16, memctx);

         /* Build the reordered run. */
         agx_instr *reordered[128];
         unsigned out_n = 0;
         for (unsigned k = 0; k < first_group_pos; ++k)
            reordered[out_n++] = run[k];
         for (unsigned i = 0; i < nr_valid; ++i) {
            struct consumer_group *g = &groups[valid_idx[i]];
            /* Sort helpers in ascending original order. */
            for (unsigned a = 1; a < g->nr_helpers; ++a) {
               unsigned kh = g->helpers[a];
               unsigned b = a;
               while (b > 0 && g->helpers[b - 1] > kh) {
                  g->helpers[b] = g->helpers[b - 1];
                  b--;
               }
               g->helpers[b] = kh;
            }
            for (unsigned h = 0; h < g->nr_helpers; ++h)
               reordered[out_n++] = run[g->helpers[h]];
            reordered[out_n++] = run[g->consumer];
         }
         for (unsigned k = first_group_pos; k < run_len; ++k) {
            if (member_group[k] < 0)
               reordered[out_n++] = run[k];
         }
         assert(out_n == run_len);

         /* Splice reordered run into block->instructions right before the
          * instruction that followed run[run_len - 1]. */
         struct list_head *insert_before = run[run_len - 1]->link.next;
         for (unsigned k = 0; k < run_len; ++k)
            list_del(&run[k]->link);
         for (unsigned k = 0; k < run_len; ++k)
            list_addtail(&reordered[k]->link, insert_before);

         const signed new_demand =
            ilp_block_ra_demand(ctx, block, ra_size16, memctx);
         if (new_demand > old_demand) {
            restore_block_order(block, saved, saved_len);
         } else {
            block_changed = true;
         }
      }

      for (unsigned k = 0; k < run_len; ++k) {
         agx_foreach_ssa_dest(run[k], d)
            def_in_run[run[k]->dest[d].value] = -1;
      }
   }

   return block_changed;
}

bool
agx_order_sample_consumers(agx_context *ctx)
{
   bool any_candidate = false;
   agx_foreach_block(ctx, block) {
      unsigned samples = 0;
      agx_foreach_instr_in_block(block, I) {
         if (is_fifo_sample_op(I)) {
            samples++;
            if (samples >= 2) {
               any_candidate = true;
               break;
            }
         }
      }
      if (any_candidate)
         break;
   }
   if (!any_candidate)
      return false;

   void *memctx = ralloc_context(ctx);
   uint8_t *ra_size16 = rzalloc_array(memctx, uint8_t, MAX2(ctx->alloc, 1u));
   if (!ra_size16) {
      ralloc_free(memctx);
      return false;
   }

   agx_compute_liveness(ctx);

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_dest(I, d) {
         const uint8_t sz = agx_index_size_16(I->dest[d]);
         ra_size16[I->dest[d].value] = util_next_power_of_two(sz);
      }
   }

   bool progress = false;
   agx_foreach_block(ctx, block) {
      progress |= order_fifo_sample_consumers_block(ctx, block, ra_size16, memctx);
   }

   agx_foreach_instr_global(ctx, I) {
      agx_foreach_ssa_src(I, s)
         I->src[s].kill = false;
   }

   ralloc_free(memctx);
   return progress;
}

/* Issue ready operations first. The priority weight trades the critical
 * path against source order, which keeps independent chains compact.
 */
static void
schedule_chains(agx_instr **ops, unsigned n, unsigned *latency,
                unsigned priority, struct list_head *next)
{
   unsigned rank[256] = {0}, ready[256] = {0};
   unsigned degree[256] = {0}, deps[256][4], order[256];
   bool issued[256] = {false};
   assert(n <= ARRAY_SIZE(order));
   for (unsigned i = 0; i < n; ++i) {
      agx_foreach_ssa_src(ops[i], k) {
         for (unsigned j = 0; j < i; ++j)
            if (ops[j]->dest[0].value == ops[i]->src[k].value)
               deps[i][degree[i]++] = j;
      }
   }
   for (int i = (int)n - 1; i >= 0; --i) {
      rank[i] += latency[i];
      for (unsigned j = 0; j < degree[i]; ++j) {
         unsigned p = deps[i][j];
         rank[p] = MAX2(rank[p], rank[i]);
      }
   }
   unsigned now = 0;
   for (unsigned k = 0; k < n; ++k) {
      unsigned best = n, soonest = ~0u;
      int score = INT_MIN;
      for (unsigned i = 0; i < n; ++i) {
         if (issued[i])
            continue;
         unsigned t = now;
         for (unsigned j = 0; j < degree[i]; ++j) {
            unsigned p = deps[i][j];
            if (!issued[p]) {
               t = ~0u;
               break;
            }
            t = MAX2(t, ready[p]);
         }
         if (t == ~0u || t > soonest)
            continue;
         int s = (int)(rank[i] * priority) - (int)i;
         if (t < soonest || s > score) {
            soonest = t;
            score = s;
            best = i;
         }
      }
      assert(best < n);
      issued[best] = true;
      order[k] = best;
      ready[best] = soonest + latency[best];
      now = soonest + 1;
   }

   for (unsigned i = 0; i < n; ++i) {
      agx_instr *I = ops[order[i]];
      list_del(&I->link);
      list_addtail(&I->link, next);
   }
}

/* The geometry shaders issue three adjacent samples with the same
 * coordinates. Move independent arithmetic ahead of the first real
 * consumer within the same straight-line run. */
static void
fill_geometry_samples(agx_context *ctx, unsigned limit)
{
   agx_foreach_block(ctx, block) {
      agx_instr *samples[3];
      unsigned n = 0;
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && n < 3 &&
             I->nr_dests == 1 && I->dest[0].type == AGX_INDEX_NORMAL) {
            samples[n++] = I;
            if (n == 3)
               break;
         } else {
            n = 0;
         }
      }
      if (n != 3)
         continue;

      BITSET_WORD *late =
         rzalloc_array(ctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
      if (!late)
         continue;
      for (unsigned i = 0; i < n; ++i)
         BITSET_SET(late, samples[i]->dest[0].value);

      struct list_head *p = samples[2]->link.next;
      agx_instr *first = NULL;
      unsigned moved = 0;
      while (p != &block->instructions && moved < limit) {
         agx_instr *I = list_entry(p, agx_instr, link);
         p = p->next;
         if (I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
             I->agx3_tex_coord_start)
            break;
         switch (I->op) {
         case AGX_OPCODE_MOV_IMM:
         case AGX_OPCODE_INTERP_AGX3:
         case AGX_OPCODE_PERSP_MUL_AGX3:
         case AGX_OPCODE_FMUL:
         case AGX_OPCODE_FCMPSEL:
         case AGX_OPCODE_FFMA:
         case AGX_OPCODE_FADD:
         case AGX_OPCODE_RSQRT:
         case AGX_OPCODE_SPLIT:
         case AGX_OPCODE_COLLECT:
         case AGX_OPCODE_MOV:
            break;
         default:
            goto done;
         }
         bool depends = false;
         agx_foreach_dest(I, d) {
            if (I->dest[d].type != AGX_INDEX_NULL &&
                (I->dest[d].type != AGX_INDEX_NORMAL || I->dest[d].memory))
               goto done;
         }
         agx_foreach_src(I, s) {
            agx_index x = I->src[s];
            if (x.type == AGX_INDEX_NORMAL && !x.memory)
               depends |= BITSET_TEST(late, x.value);
            else if (x.type != AGX_INDEX_NULL && x.type != AGX_INDEX_IMMEDIATE &&
                     x.type != AGX_INDEX_UNIFORM)
               goto done;
         }
         if (depends) {
            agx_foreach_ssa_dest(I, d)
               BITSET_SET(late, I->dest[d].value);
            if (!first && I->op != AGX_OPCODE_SPLIT)
               first = I;
         } else if (first) {
            list_del(&I->link);
            list_addtail(&I->link, &first->link);
            moved++;
         }
      }
   done:
      ralloc_free(late);
   }
   agx_validate(ctx, "geometry sample distance");
}

/* Start independent descriptor reads before waiting on either result.
 * Only reorder a straight-line prefix of SSA math and noncoherent reads.
 * Retain order within each set, including all dependent address math. */
static void
start_shadow_reads(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      agx_instr *ops[64];
      uint64_t deps[64], loads = 0, early = 0, roots = 0;
      unsigned n = 0;
      agx_foreach_instr_in_block(block, I) {
         if (n == ARRAY_SIZE(ops))
            break;
         switch (I->op) {
         case AGX_OPCODE_DEVICE_LOAD:
            if (I->coherent)
               goto finish;
            break;
         case AGX_OPCODE_GET_SR:
            if (I->sr != AGX_SR_VERTEX_ID && I->sr != AGX_SR_INSTANCE_ID)
               goto finish;
            break;
         case AGX_OPCODE_IMAD:
         case AGX_OPCODE_IADD:
         case AGX_OPCODE_ICMPSEL:
         case AGX_OPCODE_SPLIT:
         case AGX_OPCODE_COLLECT:
         case AGX_OPCODE_MOV:
         case AGX_OPCODE_MOV_IMM:
            break;
         default:
            goto finish;
         }

         agx_foreach_dest(I, d) {
            agx_index x = I->dest[d];
            if (x.type != AGX_INDEX_NULL &&
                (x.type != AGX_INDEX_NORMAL || x.memory))
               goto finish;
         }
         uint64_t slice = BITFIELD64_BIT(n);
         agx_foreach_src(I, s) {
            agx_index x = I->src[s];
            if (x.type == AGX_INDEX_NORMAL && !x.memory) {
               for (unsigned i = 0; i < n; ++i) {
                  agx_foreach_ssa_dest(ops[i], d) {
                     if (ops[i]->dest[d].value == x.value)
                        slice |= deps[i];
                  }
               }
            } else if (x.type != AGX_INDEX_NULL && x.type != AGX_INDEX_UNIFORM &&
                       x.type != AGX_INDEX_IMMEDIATE) {
               goto finish;
            }
         }
         if (I->op == AGX_OPCODE_DEVICE_LOAD) {
            if (!(slice & loads))
               roots |= slice;
            else {
               for (unsigned i = 0; i < n; ++i) {
                  if (slice & loads & roots & BITFIELD64_BIT(i))
                     early |= deps[i];
               }
            }
            loads |= BITFIELD64_BIT(n);
         }
         ops[n] = I;
         deps[n++] = slice;
      }
   finish:
      if (!early)
         continue;
      struct list_head *head = ops[0]->link.prev;
      for (unsigned i = n; i-- > 0;) {
         if (early & BITFIELD64_BIT(i)) {
            list_del(&ops[i]->link);
            list_add(&ops[i]->link, head);
         }
      }
   }
   agx_validate(ctx, "early vertex reads");
}

/* Group the two independent mask reads before their conversions.
 * Preserve texture order, coordinate staging and the enclosing branch. */
static void
start_mask_samples(agx_context *ctx)
{
   agx_foreach_block(ctx, block) {
      agx_instr *ops[16];
      unsigned n = 0, samples = 0;
      agx_foreach_instr_in_block(block, I) {
         if (n == ARRAY_SIZE(ops))
            break;
         switch (I->op) {
         case AGX_OPCODE_TEXTURE_SAMPLE:
            samples++;
            break;
         case AGX_OPCODE_INTERP_AGX3:
         case AGX_OPCODE_PERSP_MUL_AGX3:
         case AGX_OPCODE_FADD:
         case AGX_OPCODE_FFMA:
         case AGX_OPCODE_FLOOR:
         case AGX_OPCODE_SPLIT:
         case AGX_OPCODE_CONVERT:
            if (I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
                I->agx3_tex_coord_start)
               goto skip;
            break;
         default:
            goto skip;
         }
         agx_foreach_dest(I, d) {
            agx_index x = I->dest[d];
            if (x.type != AGX_INDEX_NULL &&
                (x.type != AGX_INDEX_NORMAL || x.memory))
               goto skip;
         }
         agx_foreach_src(I, s) {
            agx_index x = I->src[s];
            if (x.type == AGX_INDEX_NORMAL && !x.memory) {
               if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
                  for (unsigned i = 0; i < n; ++i) {
                     agx_foreach_ssa_dest(ops[i], d) {
                        if (x.value == ops[i]->dest[d].value)
                           goto skip;
                     }
                  }
               }
            } else if (x.type != AGX_INDEX_NULL && x.type != AGX_INDEX_UNIFORM &&
                       x.type != AGX_INDEX_IMMEDIATE) {
               goto skip;
            }
         }
         ops[n++] = I;
         if (samples == 2)
            break;
      }
      if (samples == 2) {
         struct list_head *pos = ops[0]->link.prev;
         for (unsigned i = 0; i < n; ++i) {
            if (ops[i]->op == AGX_OPCODE_TEXTURE_SAMPLE) {
               list_del(&ops[i]->link);
               list_add(&ops[i]->link, pos);
               pos = &ops[i]->link;
            }
         }
      }
   skip:;
   }
   agx_validate(ctx, "shadow mask sample distance");
}

/* A second volume lookup in the taken arm uses independent coordinates.
 * Scale the first sample's RGB in each arm so the second read can issue
 * before the first wait. Keep both samples and the branch in place.
 */
static bool
sink_volume_scales(agx_context *ctx, agx_block *head)
{
   agx_block *take = head->successors[0], *skip = head->successors[1];
   if (!take || !skip || !agx_last_instr(head) ||
       agx_last_instr(head)->op != AGX_OPCODE_IF_FCMP ||
       agx_num_predecessors(take) != 1 || agx_num_predecessors(skip) != 1)
      return false;

   agx_block *join = take->successors[0];
   if (!join || skip->successors[0] != join || take->successors[1] ||
       skip->successors[1] || agx_num_predecessors(join) != 2 ||
       !agx_first_instr(skip) ||
       agx_first_instr(skip)->op != AGX_OPCODE_ELSE_FCMP ||
       agx_last_instr(skip)->op != AGX_OPCODE_POP_EXEC ||
       agx_next_op(agx_first_instr(skip)) != agx_last_instr(skip))
      return false;

   agx_instr *split = NULL, *scale[3], *after = NULL;
   unsigned n = 0, channels = 0;
   agx_foreach_instr_in_block(head, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_3D) {
         if (split)
            return false;
         split = agx_next_op(I);
         if (split->op != AGX_OPCODE_SPLIT || split->nr_dests != 4 ||
             !agx_is_equiv(split->src[0], I->dest[0]))
            return false;
      } else if (split && I->op == AGX_OPCODE_FMUL &&
                 I->src[1].type == AGX_INDEX_UNIFORM &&
                 remat_chain_is_pure_alu(I, false)) {
         for (unsigned c = 0; c < 3; ++c) {
            if (agx_is_equiv(I->src[0], split->dest[c])) {
               if (channels & BITFIELD_BIT(c))
                  return false;
               channels |= BITFIELD_BIT(c);
               scale[n++] = I;
            }
         }
      }
   }
   if (channels != BITFIELD_MASK(3))
      return false;

   agx_foreach_instr_in_block(take, I) {
      if (I->op == AGX_OPCODE_TEXTURE_SAMPLE && I->dim == AGX_DIM_3D &&
          I != agx_last_instr(take))
         after = agx_next_op(I);
   }
   if (!after || after->op != AGX_OPCODE_SPLIT)
      return false;

   /* The original definition must dominate every remaining use. Only
    * rewrite the phi edge coming from the empty arm. */
   unsigned edge = agx_predecessor_index(join, skip);
   agx_instr *phi[3] = {0};
   unsigned used = 0;
   agx_foreach_block(ctx, block) {
      bool ready = false;
      agx_foreach_instr_in_block(block, I) {
         if (native_uniform_write(I) || I->op == AGX_OPCODE_UNIFORM_STORE)
            return false;
         agx_foreach_ssa_src(I, s) {
            for (unsigned j = 0; j < 3; ++j) {
               if (!agx_is_equiv(I->src[s], scale[j]->dest[0]))
                  continue;
               if (ready)
                  used |= BITFIELD_BIT(j);
               else if (block == join && I->op == AGX_OPCODE_PHI &&
                        s == edge && !phi[j])
                  phi[j] = I;
               else
                  return false;
            }
         }
         ready |= I == after;
      }
   }
   if (used != channels || !phi[0] || !phi[1] || !phi[2])
      return false;

   agx_builder b = agx_init_builder(ctx, agx_before_instr(agx_last_instr(skip)));
   for (unsigned j = 0; j < 3; ++j) {
      agx_index dst = agx_temp_like(ctx, scale[j]->dest[0]);
      remat_clone_instr(&b, scale[j], dst, ~0u, agx_null());
      phi[j]->src[edge].value = dst.value;
      phi[j]->src[edge].kill = false;
      list_del(&scale[j]->link);
      list_add(&scale[j]->link, &after->link);
      after = scale[j];
   }
   return true;
}

void
agx_schedule_profile(agx_context *ctx, const struct agx_shader_profile *profile)
{
   if (profile->kind == AGX_PROFILE_SHADOW && !profile->keep_order) {
      if (ctx->stage == MESA_SHADER_VERTEX)
         start_shadow_reads(ctx);
      else if (ctx->stage == MESA_SHADER_FRAGMENT)
         start_mask_samples(ctx);
   }

   if (profile->sample_fill)
      fill_geometry_samples(ctx, profile->sample_fill);

   /* Fill the wait after adjacent texture samples with independent
    * interpolation. Leave all texture operations in issue order. */
   if (profile->kind == AGX_PROFILE_TRANSPARENT) {
      agx_foreach_block(ctx, block) {
         agx_instr *ops[160];
         unsigned n = 0, samples = 0, begin = 0, end = 0;
         agx_foreach_instr_in_block(block, I) {
            if (n == ARRAY_SIZE(ops)) {
               samples = 0;
               break;
            }
            if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
               if (samples++ == 1)
                  begin = n;
               end = n;
            }
            ops[n++] = I;
         }
         if (samples != 3 || end != begin + 2 ||
             ops[begin + 1]->op != AGX_OPCODE_SPLIT ||
             ops[begin + 1]->src[0].type != AGX_INDEX_NORMAL ||
             ops[begin]->dest[0].type != AGX_INDEX_NORMAL ||
             ops[begin + 1]->src[0].value != ops[begin]->dest[0].value ||
             end + 1 >= n)
            continue;

         /* Non-SSA source registers could be overwritten, so exclude
          * everything except SSA, constants and immutable uniforms. */
         bool valid = true;
         for (unsigned i = end + 1; i + 1 < n; i++) {
            agx_instr *I = ops[i];
            valid &= !I->agx3_tex_coord_stage && !I->agx3_tex_coord_component &&
                     !I->agx3_tex_coord_start;
            switch (I->op) {
            case AGX_OPCODE_GET_SR:
            case AGX_OPCODE_GET_SR_COVERAGE:
               valid &= I->sr == AGX_SR_INPUT_SAMPLE_MASK;
               break;
            /* Derivatives read the current quad. This straight-line region
             * cannot change coverage, and the same SSA dependency check
             * below keeps sample-dependent derivatives after their inputs.
             */
            case AGX_OPCODE_DFDX:
            case AGX_OPCODE_DFDY:
            case AGX_OPCODE_INTERP_AGX3:
            case AGX_OPCODE_PERSP_MUL_AGX3:
            case AGX_OPCODE_PERSP_RCP_AGX3:
            case AGX_OPCODE_RHW_INTERP_AGX3:
            case AGX_OPCODE_ITRCOORDS_AGX3:
            case AGX_OPCODE_FMUL:
            case AGX_OPCODE_FCMPSEL:
            case AGX_OPCODE_FFMA:
            case AGX_OPCODE_FADD:
            case AGX_OPCODE_FLOOR:
            case AGX_OPCODE_RSQRT:
            case AGX_OPCODE_SPLIT:
            case AGX_OPCODE_COLLECT:
            case AGX_OPCODE_MOV:
               break;
            default:
               valid = false;
               break;
            }
            agx_foreach_dest(I, d) {
               valid &= I->dest[d].type == AGX_INDEX_NORMAL ||
                        I->dest[d].type == AGX_INDEX_NULL;
            }
            agx_foreach_src(I, s) {
               agx_index x = I->src[s];
               valid &=
                  x.type == AGX_INDEX_NORMAL || x.type == AGX_INDEX_UNIFORM ||
                  x.type == AGX_INDEX_IMMEDIATE || x.type == AGX_INDEX_NULL;
            }
         }
         if (!valid)
            continue;

         /* Never move any consumer of a delayed value. The first
          * split is between the two texture instructions. */
         BITSET_WORD *late =
            rzalloc_array(ctx, BITSET_WORD, BITSET_WORDS(ctx->alloc));
         if (!late)
            continue;
         for (unsigned i = begin; i <= end; i++) {
            agx_instr *I = ops[i];
            agx_foreach_ssa_dest(I, d)
               BITSET_SET(late, I->dest[d].value);
         }
         agx_instr *first = NULL;
         unsigned moved = 0;
         const unsigned fill = 52;
         for (unsigned i = end + 1; i + 1 < n; i++) {
            agx_instr *I = ops[i];
            bool depends = false;
            agx_foreach_src(I, s) {
               agx_index x = I->src[s];
               depends |=
                  x.type == AGX_INDEX_NORMAL && BITSET_TEST(late, x.value);
            }
            if (depends) {
               agx_foreach_ssa_dest(I, d)
                  BITSET_SET(late, I->dest[d].value);
               if (!first && I->op != AGX_OPCODE_SPLIT)
                  first = I;
            } else if (first && moved < fill) {
               list_del(&I->link);
               list_addtail(&I->link, &first->link);
               moved++;
            }
         }
         ralloc_free(late);
         agx_validate(ctx, "independent fragment interpolation");
      }
   }

   /* Only the arithmetic between the mask write and final uniform
    * branch. Interleave independent reciprocal chains without changing
    * the sources, modifiers or rounding of any instruction. */
   if (profile->kind == AGX_PROFILE_TRANSPARENT) {
      agx_foreach_block(ctx, block) {
         agx_instr *ops[160], *tail = agx_last_instr(block);
         if (!tail || tail->op != AGX_OPCODE_IF_ICMP)
            continue;
         unsigned n = 0, rcp = 0;
         bool valid = true;
         unsigned latency[160];
         const unsigned delay = 8, simple = 2, priority = 12;
         agx_foreach_instr_in_block(block, I) {
            if (I == tail)
               break;
            if (n >= ARRAY_SIZE(ops) || I->nr_dests != 1 ||
                I->dest[0].type != AGX_INDEX_NORMAL || I->dest[0].memory ||
                I->nr_srcs > 4 || I->agx3_tex_coord_stage ||
                I->agx3_tex_coord_component || I->agx3_tex_coord_start) {
               valid = false;
               break;
            }
            switch (I->op) {
            case AGX_OPCODE_LOG2:
            case AGX_OPCODE_EXP2:
            case AGX_OPCODE_RCP:
               latency[n] = delay;
               rcp += I->op == AGX_OPCODE_RCP;
               break;
            case AGX_OPCODE_FMUL:
            case AGX_OPCODE_FADD:
            case AGX_OPCODE_FFMA:
            case AGX_OPCODE_FCMPSEL:
            case AGX_OPCODE_MOV_IMM:
            case AGX_OPCODE_FLOOR:
               latency[n] = simple;
               break;
            default:
               valid = false;
               break;
            }
            if (!valid)
               break;
            agx_foreach_src(I, k) {
               agx_index x = I->src[k];
               if ((x.type != AGX_INDEX_NORMAL || x.memory) &&
                   x.type != AGX_INDEX_UNIFORM &&
                   x.type != AGX_INDEX_IMMEDIATE && x.type != AGX_INDEX_NULL)
                  valid = false;
            }
            ops[n++] = I;
         }
         if (!valid || rcp != 11)
            continue;
         schedule_chains(ops, n, latency, priority, &tail->link);
         agx_validate(ctx, "reciprocal chains");
      }
   }

   if (profile->special) {
      agx_foreach_block(ctx, block) {
         agx_instr *ops[256];
         unsigned n = 0, rcp = 0;
         unsigned latency[256];
         const unsigned delay = profile->special, simple = profile->simple;
         /* Flush every run at a hard boundary. No motion across loads,
          * control, uniform writes, staging, or non-SSA definitions. */
         struct list_head *next = block->instructions.next;
         while (true) {
            bool finish = next == &block->instructions;
            agx_instr *I = finish ? NULL : list_entry(next, agx_instr, link);
            bool keep =
               !finish && n < ARRAY_SIZE(ops) && I->nr_dests == 1 &&
               I->dest[0].type == AGX_INDEX_NORMAL && !I->dest[0].memory &&
               I->nr_srcs <= 4 && !I->agx3_tex_coord_stage &&
               !I->agx3_tex_coord_component && !I->agx3_tex_coord_start;
            if (keep) {
               switch (I->op) {
               case AGX_OPCODE_LOG2:
               case AGX_OPCODE_EXP2:
               case AGX_OPCODE_RCP:
               case AGX_OPCODE_RSQRT:
               case AGX_OPCODE_SRSQRT:
                  latency[n] = delay;
                  break;
               case AGX_OPCODE_MOV:
                  /* The transparency shader builds independent volume sample
                   * coordinates. A scalar read from an immutable uniform can
                   * travel with its consumers while the reciprocal runs.
                   */
                  keep = profile->kind == AGX_PROFILE_TRANSPARENT &&
                         I->nr_srcs == 1 &&
                         I->src[0].type == AGX_INDEX_UNIFORM &&
                         I->src[0].size == AGX_SIZE_32 &&
                         I->src[0].channels_m1 == 0;
                  latency[n] = simple;
                  break;
               case AGX_OPCODE_FMUL:
               case AGX_OPCODE_FADD:
               case AGX_OPCODE_FFMA:
               case AGX_OPCODE_FCMPSEL:
               case AGX_OPCODE_MOV_IMM:
               case AGX_OPCODE_FLOOR:
               case AGX_OPCODE_ICMPSEL:
               case AGX_OPCODE_IADD:
               case AGX_OPCODE_CONVERT:
               case AGX_OPCODE_BITOP:
               case AGX_OPCODE_BFEIL:
                  latency[n] = simple;
                  break;
               default:
                  keep = false;
                  break;
               }
            }
            if (keep) {
               agx_foreach_src(I, k) {
                  agx_index x = I->src[k];
                  keep &= (x.type == AGX_INDEX_NORMAL && !x.memory) ||
                          x.type == AGX_INDEX_UNIFORM ||
                          x.type == AGX_INDEX_IMMEDIATE ||
                          x.type == AGX_INDEX_NULL;
               }
            }
            if (keep) {
               rcp += latency[n] == delay;
               ops[n++] = I;
               next = next->next;
               continue;
            }
            /* Short regions and isolated special functions do not
             * provide enough independent work to hide the latency. */
            bool short_run = profile->kind == AGX_PROFILE_TRANSPARENT;
            bool shadow = profile->kind == AGX_PROFILE_SHADOW;
            if (shadow ? n >= 12
                       : n >= (short_run ? 12 : 28) && rcp >= (short_run ? 1 : 2))
               schedule_chains(ops, n, latency, profile->priority, next);
            if (finish)
               break;
            n = rcp = 0;
            next = next->next;
         }
      }
      agx_validate(ctx, "bounded special function groups");
   }

   if (profile->kind == AGX_PROFILE_TRANSPARENT) {
      agx_foreach_block(ctx, block) {
         if (sink_volume_scales(ctx, block))
            agx_validate(ctx, "volume scale placement");
      }
   }
}

enum { REMAT_OTHER = -1, REMAT_IMM = -2, REMAT_UNIFORM = -3 };

static int
remat_producer(agx_index src, agx_instr **defs)
{
   if (src.type == AGX_INDEX_NORMAL && defs[src.value])
      return defs[src.value]->op;
   if (src.type == AGX_INDEX_IMMEDIATE)
      return REMAT_IMM;
   if (src.type == AGX_INDEX_UNIFORM)
      return REMAT_UNIFORM;
   return REMAT_OTHER;
}

/* Selecting between two interpolation coefficients keeps both inputs
 * live. In that case split only the long-lived selected channels at their
 * immediate bias, leaving the coordinate and coverage chains shared.
 */
static bool
remat_selected_channels(unsigned count, agx_instr **defs, char *mode)
{
   bool dynamic = false;
   for (unsigned i = 0; i < count; ++i) {
      const agx_instr *I = defs[i];
      if (I && I->op == AGX_OPCODE_FCMPSEL &&
          I->src[0].type == AGX_INDEX_UNIFORM &&
          I->src[1].type == AGX_INDEX_IMMEDIATE &&
          remat_producer(I->src[2], defs) == AGX_OPCODE_SPLIT &&
          remat_producer(I->src[3], defs) == AGX_OPCODE_SPLIT) {
         dynamic = true;
         break;
      }
   }
   if (!dynamic)
      return false;

   for (unsigned i = 0; i < count; ++i) {
      const agx_instr *I = defs[i];
      if (!I || I->op != AGX_OPCODE_FADD ||
          I->src[1].type != AGX_INDEX_IMMEDIATE ||
          remat_producer(I->src[0], defs) != AGX_OPCODE_ICMPSEL)
         continue;
      const agx_instr *sel = defs[I->src[0].value];
      if (sel->src[2].type == AGX_INDEX_UNIFORM &&
          remat_producer(sel->src[0], defs) == AGX_OPCODE_BITOP &&
          remat_producer(sel->src[3], defs) == AGX_OPCODE_ICMPSEL)
         mode[I->src[0].value] = 1;
   }
   return true;
}

/* The coverage and clamp operations also appear in a later pass that
 * consumes the unpacked data. Only split them at the byte unpack. */
static bool
remat_unpack_block(agx_block *block, agx_instr **defs)
{
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_BITOP && I->src[1].type == AGX_INDEX_IMMEDIATE &&
          I->src[1].value == 0xff &&
          remat_producer(I->src[0], defs) == AGX_OPCODE_DEVICE_LOAD)
         return true;
   }
   return false;
}

/* Select chains by their producers before rewriting any source. In
 * particular a fresh SSA numbering must not change the live ranges we
 * choose to split. Purity and cross-block use are checked separately.
 */
static bool
profile_remat_chain(enum agx_profile_remat group, const agx_instr *I,
                    agx_block *block, agx_instr **defs)
{
   if (I->nr_srcs > 4)
      return false;

   int op[4] = {REMAT_OTHER, REMAT_OTHER, REMAT_OTHER, REMAT_OTHER};
   agx_foreach_src(I, s)
      op[s] = remat_producer(I->src[s], defs);

   const int a = op[0], b = op[1], c = op[2];
   switch (group) {
   case AGX_REMAT_OPAQUE:
      return I->op == AGX_OPCODE_BITOP &&
             ((a == AGX_OPCODE_ICMPSEL && b == AGX_OPCODE_ICMPSEL) ||
              (a == AGX_OPCODE_BITOP && b == AGX_OPCODE_MOV));
   case AGX_REMAT_LIGHTS_A:
      return I->op == AGX_OPCODE_BITOP && a == AGX_OPCODE_TEXTURE_LOAD &&
             b == REMAT_IMM;
   case AGX_REMAT_LIGHTS_B:
   case AGX_REMAT_LIGHTS_C:
      return I->op == AGX_OPCODE_FFMA && a == AGX_OPCODE_FADD &&
             b == AGX_OPCODE_SPLIT && c == REMAT_UNIFORM;
   case AGX_REMAT_COMPOSITE:
      return (I->op == AGX_OPCODE_FFMA && a == AGX_OPCODE_PHI &&
              I->src[0].neg && b == AGX_OPCODE_SPLIT && c == a) ||
             (I->op == AGX_OPCODE_FADD && b == REMAT_IMM &&
              (a == AGX_OPCODE_CONVERT || a == AGX_OPCODE_FCMPSEL ||
               (a == AGX_OPCODE_FMUL && I->saturate &&
                remat_unpack_block(block, defs)))) ||
             (I->op == AGX_OPCODE_FADD && a == REMAT_IMM &&
              b == AGX_OPCODE_FADD && I->src[1].neg) ||
             (I->op == AGX_OPCODE_BITOP && a == AGX_OPCODE_ICMP &&
              b == REMAT_IMM && I->src[1].value == 1 &&
              remat_unpack_block(block, defs)) ||
             (I->op == AGX_OPCODE_BITOP && a == AGX_OPCODE_DEVICE_LOAD &&
              b == REMAT_IMM && I->src[1].value == 0xff);
   case AGX_REMAT_RAY3:
   case AGX_REMAT_RAY4:
      break;
   default:
      return false;
   }

   /* Rebuild the normalization chain only on the four-ray path. */
   const bool four = group == AGX_REMAT_RAY4;
   switch (I->op) {
   case AGX_OPCODE_RCP:
      return a == AGX_OPCODE_FADD;
   case AGX_OPCODE_RSQRT:
      return four && a == AGX_OPCODE_FFMA;
   case AGX_OPCODE_FCMPSEL:
      return a == AGX_OPCODE_FMUL && b == REMAT_IMM && c == REMAT_UNIFORM &&
             op[3] == REMAT_UNIFORM;
   case AGX_OPCODE_FADD:
      return (a == AGX_OPCODE_FCMPSEL && b == AGX_OPCODE_FMUL) ||
             (a == AGX_OPCODE_FMUL && I->src[0].neg && b == REMAT_IMM) ||
             (a == REMAT_IMM && b == AGX_OPCODE_RCP && I->src[1].neg);
   case AGX_OPCODE_FFMA:
      return (a == AGX_OPCODE_FMUL && b == REMAT_IMM && c == REMAT_IMM) ||
             (a == AGX_OPCODE_RCP && I->src[0].neg &&
              b == AGX_OPCODE_FMUL && c == REMAT_IMM) ||
             (a == AGX_OPCODE_FMUL && I->src[0].neg &&
              b == AGX_OPCODE_FMUL && c == AGX_OPCODE_FCMPSEL) ||
             (four && a == AGX_OPCODE_FMUL && b == a &&
              (c == AGX_OPCODE_FFMA ||
               (c == AGX_OPCODE_FMUL && I->src[0].value == I->src[1].value &&
                remat_producer(defs[I->src[0].value]->src[0], defs) ==
                   AGX_OPCODE_RCP)));
   case AGX_OPCODE_FMUL:
      if (a == AGX_OPCODE_FMUL && b == a) {
         int src = remat_producer(defs[I->src[0].value]->src[0], defs);
         return src == AGX_OPCODE_RSQRT || (!four && src == AGX_OPCODE_FADD);
      }
      return (a == REMAT_UNIFORM && (b == AGX_OPCODE_RCP ||
                               (!four && b == AGX_OPCODE_FADD))) ||
             (a == AGX_OPCODE_FMUL &&
              (b == AGX_OPCODE_FCMPSEL || b == AGX_OPCODE_RCP)) ||
             ((a == AGX_OPCODE_FCMPSEL || a == AGX_OPCODE_RCP) &&
              b == AGX_OPCODE_FMUL) ||
             (a == AGX_OPCODE_RSQRT &&
              (b == AGX_OPCODE_RCP || b == AGX_OPCODE_FMUL)) ||
             (four && a == AGX_OPCODE_RCP && b == a) ||
             (!four && a == AGX_OPCODE_FADD && b == REMAT_IMM);
   default:
      return false;
   }
}

static unsigned
rematerialize_scalar(agx_builder *b, unsigned id, unsigned limit,
                     agx_instr **defs, agx_block **origin, agx_block *use,
                     unsigned *seen, const char *mode)
{
   if (id >= limit || !defs[id] || !origin[id] || origin[id] == use)
      return id;
   if (seen[id])
      return seen[id];
   agx_instr *I = defs[id];
   bool reciprocal = (I->op == AGX_OPCODE_RCP || I->op == AGX_OPCODE_RSQRT) &&
                     I->nr_dests == 1 && I->nr_srcs == 1 &&
                     I->dest[0].type == AGX_INDEX_NORMAL &&
                     !I->dest[0].memory && agx_channels(I->dest[0]) == 1 &&
                     !I->agx3_tex_coord_stage && !I->agx3_tex_coord_component &&
                     !I->agx3_tex_coord_start &&
                     I->src[0].type == AGX_INDEX_NORMAL && !I->src[0].memory;
   if (!reciprocal && !remat_chain_is_pure_alu(I, false))
      return id;
   if (!mode[id])
      return id;
   unsigned rewritten[4] = {0};
   if (I->nr_srcs > 4)
      return id;
   agx_foreach_ssa_src(I, k)
      rewritten[k] = rematerialize_scalar(b, I->src[k].value, limit, defs,
                                          origin, use, seen, mode);
   agx_index dst = agx_temp_like(b->shader, I->dest[0]);
   agx_instr *copy = remat_clone_instr(b, I, dst, ~0u, agx_null());
   agx_foreach_ssa_src(copy, k) {
      copy->src[k].value = rewritten[k];
      copy->src[k].kill = false;
   }
   return seen[id] = dst.value;
}

bool
agx_remat_profile(agx_context *ctx, enum agx_profile_remat group)
{
   if (group == AGX_REMAT_NONE || ctx->is_preamble)
      return false;

   /* The spill-free composite schedules peak at 232 halves. Splitting
    * these chains in a 192-half file instead raises spills from 14 to
    * 18. Leave that program's live ranges intact when it cannot fit.
    */
   if (group == AGX_REMAT_COMPOSITE &&
       agx_register_file_halves(&ctx->key->dev) < 232)
      return false;

   const unsigned count = ctx->alloc;
   char *mode = calloc(count, 1);
   if (!mode)
      return false;
   agx_instr **defs = calloc(count, sizeof(*defs));
   agx_block **origin = calloc(count, sizeof(*origin));
   unsigned *seen = calloc(count, sizeof(*seen));
   bool progress = false;
   if (!defs || !origin || !seen)
      goto done;
   agx_foreach_block(ctx, block) {
      agx_foreach_instr_in_block(block, I) {
         if (native_uniform_write(I) || I->op == AGX_OPCODE_UNIFORM_STORE)
            goto done;
         agx_foreach_ssa_dest(I, d) {
            origin[I->dest[d].value] = block;
            defs[I->dest[d].value] = I;
         }
      }
   }
   if (group != AGX_REMAT_COMPOSITE ||
       !remat_selected_channels(count, defs, mode)) {
      for (unsigned i = 0; i < count; ++i) {
         if (defs[i])
            mode[i] = profile_remat_chain(group, defs[i], origin[i], defs);
      }
   }

   agx_foreach_block(ctx, block) {
      memset(seen, 0, count * sizeof(*seen));
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_PHI)
            continue;
         agx_cursor cursor = instr_after_logical_end(I)
                                ? agx_after_block_logical(block)
                                : agx_before_instr(I);
         agx_builder b = agx_init_builder(ctx, cursor);
         agx_foreach_ssa_src(I, s) {
            unsigned v = I->src[s].value;
            unsigned u = rematerialize_scalar(&b, v, count, defs, origin, block,
                                              seen, mode);
            if (u != v) {
               I->src[s].value = u;
               I->src[s].kill = false;
               progress = true;
            }
         }
      }
   }
done:
   free(mode);
   free(defs);
   free(origin);
   free(seen);
   return progress;
}

/* A hit and a limit both leave through the same block. Keep the
 * materialized hit for the exit value. The other exit can only fire if
 * there wasn't a hit. Its condition must be side-effect free. */
static bool
join_ray_checks(agx_context *ctx, agx_block *block, agx_block *mid,
                agx_block *tail)
{
   agx_block *a = block->successors[0], *z = tail->successors[0];
   agx_block *other = tail->successors[1];
   if (!a || !z || !other || !a->successors[0] || !agx_first_instr(mid) ||
       !agx_first_instr(other) ||
       agx_first_instr(other)->op != AGX_OPCODE_ELSE_FCMP ||
       !agx_last_instr(tail) || a->successors[0] != z->successors[0] ||
       a->successors[1] || z->successors[1] || agx_num_predecessors(a) != 1 ||
       agx_num_predecessors(z) != 1 || agx_num_predecessors(other) != 1 ||
       agx_num_predecessors(a->successors[0]) != 2 ||
       !list_is_singular(&a->instructions) ||
       !list_is_singular(&z->instructions))
      return false;
   agx_block *exit = z->successors[0];
   agx_foreach_instr_in_block(exit, I)
      if (I->op == AGX_OPCODE_PHI)
         return false;

   agx_instr *br1 = agx_last_instr(a), *br2 = agx_last_instr(z);
   agx_instr *first = agx_last_instr(block), *last = agx_last_instr(tail);
   if (br1->op != AGX_OPCODE_BREAK || br2->op != AGX_OPCODE_BREAK ||
       br1->target != exit || br2->target != exit || br1->nest != br2->nest ||
       first->op != AGX_OPCODE_IF_FCMP || first->target != mid ||
       first->invert_cond || last->op != AGX_OPCODE_IF_ICMP ||
       last->target != other || last->icond != AGX_ICOND_UEQ ||
       last->invert_cond || !agx_is_equiv(last->src[1], agx_zero()) ||
       first->nest != 1 || last->nest != 1 ||
       last->src[0].type != AGX_INDEX_NORMAL ||
       last->src[0].size != AGX_SIZE_16)
      return false;
   if (agx_first_instr(mid)->op != AGX_OPCODE_ELSE_FCMP ||
       agx_last_instr(mid)->op != AGX_OPCODE_POP_EXEC ||
       agx_first_instr(mid)->link.next != &agx_last_instr(mid)->link ||
       last->src[0].abs || last->src[0].neg || last->src[1].abs ||
       last->src[1].neg)
      return false;
   agx_foreach_instr_in_block(tail, I) {
      if (I != last && I->op != AGX_OPCODE_SPLIT &&
          I->op != AGX_OPCODE_MOV_IMM && !remat_chain_is_pure_alu(I, false))
         return false;
   }
   agx_instr *hit = NULL;
   agx_foreach_instr_in_block(block, I) {
      if (I->op == AGX_OPCODE_FCMP && I->fcond == first->fcond &&
          I->invert_cond == first->invert_cond &&
          I->dest[0].size == AGX_SIZE_16 &&
          I->dest[0].type == AGX_INDEX_NORMAL &&
          !memcmp(I->src, first->src, 2 * sizeof(agx_index)))
         hit = I;
   }
   if (!hit)
      return false;

   agx_builder b = agx_init_builder(ctx, agx_before_instr(last));
   agx_index pass = agx_temp(ctx, AGX_SIZE_16);
   agx_icmpsel_to(&b, pass, hit->dest[0], agx_zero(), last->src[0], agx_zero(),
                  AGX_ICOND_UEQ);
   last->src[0] = pass;
   last->uniform_cond = false;
   last->likely_empty_exec = false;
   agx_first_instr(other)->uniform_cond = false;
   agx_first_instr(other)->likely_empty_exec = false;
   list_del(&first->link);
   agx_foreach_instr_in_block_safe(tail, I) {
      list_del(&I->link);
      list_addtail(&I->link, &block->instructions);
   }
   block->successors[0] = z;
   block->successors[1] = other;
   agx_foreach_predecessor(z, p)
      *p = block;
   agx_foreach_predecessor(other, p)
      *p = block;
   util_dynarray_clear(&exit->predecessors);
   util_dynarray_append(&exit->predecessors, z);
   list_del(&a->link);
   list_del(&mid->link);
   list_del(&tail->link);
   return true;
}

/* Four depth tests alternate with three ray depth calculations. Pull the
 * first and last independent depths ahead of the first test. Leaving the
 * middle one in place limits live ranges in the register-capped retry.
 */
static void
schedule_ray_depths(agx_block *block, agx_instr *first,
                    const agx_index result[4])
{
   agx_instr *ops[6];
   struct list_head *p = &first->link;
   for (unsigned i = 0; i < ARRAY_SIZE(ops); ++i, p = p->next) {
      if (p == &block->instructions)
         return;

      agx_instr *I = list_entry(p, agx_instr, link);
      if (I->op != (i == 1 ? AGX_OPCODE_FADD : AGX_OPCODE_FFMA) ||
          !remat_chain_is_pure_alu(I, false))
         return;

      ops[i] = I;
      if (i != 1 && i != 5)
         continue;

      /* Neither depth may consume a sample or cross its producer. */
      agx_foreach_ssa_src(I, s) {
         for (unsigned j = 0; j < 4; ++j) {
            if (I->src[s].value == result[j].value)
               return;
         }
         for (unsigned j = 0; j < i; ++j) {
            if (I->src[s].value == ops[j]->dest[0].value)
               return;
         }
      }
   }

   list_del(&ops[1]->link);
   list_addtail(&ops[1]->link, &first->link);
   list_del(&ops[5]->link);
   list_addtail(&ops[5]->link, &first->link);
}

/* Once the two exits are joined, the hit reduction and bounds checks
 * are independent scalar work in the same block. Interleave them on the
 * short interior steps. Start reducing earlier hits before consuming the
 * last sample, then fill the compare chain with bounds arithmetic.
 */
bool
agx_interleave_ray_checks(agx_block *block, agx_instr *first)
{
   static const enum agx_opcode shape[] = {
      /* Four hits, their absolute values and the minimum distance. */
      AGX_OPCODE_FFMA, AGX_OPCODE_FFMA, AGX_OPCODE_FFMA, AGX_OPCODE_FADD,
      AGX_OPCODE_FFMA, AGX_OPCODE_FADD, AGX_OPCODE_FADD, AGX_OPCODE_FFMA,
      AGX_OPCODE_FCMPSEL, AGX_OPCODE_FADD, AGX_OPCODE_FCMPSEL,
      AGX_OPCODE_FADD, AGX_OPCODE_FCMPSEL, AGX_OPCODE_FCMP,
      /* Bounds on the next point. */
      AGX_OPCODE_MOV_IMM, AGX_OPCODE_IADD, AGX_OPCODE_ICMP,
      AGX_OPCODE_ICMPSEL, AGX_OPCODE_FFMA,
   };
   static const uint8_t order[] = {
      0, 1, 5, 2, 3, 4, 6, 11, 8, 7, /* First minimum, then last hit */
      15, 9, 14, 16, 10, 17, 12, 18, 13, /* Alternate bounds and hits */
   };
   static_assert(ARRAY_SIZE(order) == ARRAY_SIZE(shape), "Incomplete step");

   agx_instr *ops[ARRAY_SIZE(shape)];
   struct list_head *pos = &first->link;
   for (unsigned i = 0; i < ARRAY_SIZE(shape); ++i, pos = pos->next) {
      if (pos == &block->instructions)
         return false;

      agx_instr *I = list_entry(pos, agx_instr, link);
      if (I->op != shape[i])
         return false;

      if (I->op == AGX_OPCODE_MOV_IMM) {
         if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
             I->dest[0].memory || agx_channels(I->dest[0]) != 1 ||
             I->agx3_tex_coord_stage || I->agx3_tex_coord_component ||
             I->agx3_tex_coord_start)
            return false;
      } else if (!remat_chain_is_pure_alu(I, false)) {
         return false;
      }
      ops[i] = I;
   }

   /* An opcode match alone does not guarantee independence. Check every
    * reversed pair against SSA before touching the list.
    */
   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      agx_instr *I = ops[order[i]];
      for (unsigned j = i + 1; j < ARRAY_SIZE(order); ++j) {
         if (order[j] > order[i])
            continue;
         agx_foreach_ssa_src(I, s) {
            if (I->src[s].value == ops[order[j]]->dest[0].value)
               return false;
         }
      }
   }

   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      agx_instr *I = ops[order[i]];
      list_del(&I->link);
      list_addtail(&I->link, pos);
   }
   return true;
}

/* The first sample of a ray step is immediately consumed even though the
 * next point and bounds depend only on loop inputs. Move pure scalar work
 * into that gap. Keep both exits and all texture operations in place. */
bool
agx_fill_ray_step(agx_context *ctx, unsigned rays)
{
   agx_foreach_instr_global(ctx, I) {
      if (native_uniform_write(I) || I->op == AGX_OPCODE_UNIFORM_STORE)
         return false;
   }

   unsigned alt_index = 0;
   bool progress = false;
   agx_foreach_block(ctx, block) {
      agx_instr *tex[4] = {0}, *first = NULL;
      agx_index result[4];
      unsigned n = 0;
      agx_foreach_instr_in_block(block, I) {
         if (I->op == AGX_OPCODE_TEXTURE_SAMPLE) {
            if (n >= 4 || I->nr_dests != 1 ||
                I->dest[0].type != AGX_INDEX_NORMAL) {
               n = 0;
               break;
            }
            tex[n] = I;
            result[n++] = I->dest[0];
         } else if (n == 4 && !first) {
            agx_foreach_ssa_src(I, j) {
               for (unsigned k = 0; k < 4; ++k) {
                  if (I->src[j].value == result[k].value)
                     first = I;
               }
            }
         }
      }
      if (n != 4 || !first || first->op != AGX_OPCODE_FFMA)
         continue;
      agx_block *mid = block->successors[1];
      if (!mid || agx_num_predecessors(mid) != 1 || mid->successors[1] ||
          !mid->successors[0])
         continue;
      agx_block *tail = mid->successors[0];
      if (tail == block || agx_num_predecessors(tail) != 1 ||
          tail->index <= block->index || !tail->successors[1])
         continue;
      bool legal = true;
      agx_foreach_instr_in_block(mid, I) {
         /* This is the ELSE marker. No phi or other definition may
          * intervene between the header and the selected prefix. */
         legal &= I->nr_dests == 0;
      }
      if (!legal)
         continue;

      agx_instr *prefix[8];
      unsigned count = 0;
      agx_foreach_instr_in_block(tail, I) {
         if (count == ARRAY_SIZE(prefix) ||
             (I->op != AGX_OPCODE_MOV_IMM &&
              !remat_chain_is_pure_alu(I, false)))
            break;
         /* Only values present by the fourth sample, or earlier ops
          * in the prefix, may be read in the new position. */
         bool safe = true;
         bool late = false;
         agx_foreach_instr_in_block(block, J) {
            if (late) {
               agx_foreach_ssa_dest(J, d) {
                  agx_foreach_ssa_src(I, s) {
                     if (J->dest[d].value == I->src[s].value)
                        safe = false;
                  }
               }
            }
            late |= J == tex[3];
         }
         if (!safe)
            break;
         prefix[count++] = I;
      }
      if (!count)
         continue;

      /* Keep the middle unrolled steps compact. At the ends of the
       * group there is room to pull the full independent prefix up. */
      unsigned amount = count;
      if (count >= 2 && prefix[1]->op == AGX_OPCODE_MOV_IMM) {
         if (alt_index != 0 && alt_index != rays - 1)
            amount = 1;
         alt_index++;
      }
      for (unsigned i = 0; i < amount; i++) {
         list_del(&prefix[i]->link);
         list_addtail(&prefix[i]->link, &first->link);
         progress = true;
      }
      /* Only the primary step advances both coordinates with FMAs. */
      if (amount >= 2 && prefix[0]->op == AGX_OPCODE_FFMA &&
          prefix[1]->op == AGX_OPCODE_FFMA)
         schedule_ray_depths(block, first, result);

      if (join_ray_checks(ctx, block, mid, tail)) {
         if (amount == 1 && count == ARRAY_SIZE(prefix))
            agx_interleave_ray_checks(block, first);
         progress = true;
      }
   }
   if (progress) {
      ctx->num_blocks = 0;
      agx_foreach_block(ctx, it)
         it->index = ctx->num_blocks++;
   }
   return progress;
}

static bool
agx3_pixel_lock_hoistable_alu(const agx_instr *I, bool seen_ld_tile)
{
   if (I->op == AGX_OPCODE_SPLIT) {
      if (I->nr_srcs != 1 || I->src[0].type != AGX_INDEX_NORMAL ||
          I->src[0].memory)
         return false;
      agx_foreach_dest(I, d) {
         if (I->dest[d].memory)
            return false;
         if (I->dest[d].type != AGX_INDEX_NORMAL &&
             I->dest[d].type != AGX_INDEX_NULL)
            return false;
      }
      return true;
   }

   if (I->nr_dests != 1 || I->dest[0].type != AGX_INDEX_NORMAL ||
       I->dest[0].memory)
      return false;

   switch (I->op) {
   case AGX_OPCODE_FADD:
   case AGX_OPCODE_FMUL:
   case AGX_OPCODE_FFMA:
   case AGX_OPCODE_HADD:
   case AGX_OPCODE_HMUL:
   case AGX_OPCODE_HFMA:
   case AGX_OPCODE_FCMPSEL:
   case AGX_OPCODE_ICMPSEL:
   case AGX_OPCODE_IADD:
   case AGX_OPCODE_IMAD:
   case AGX_OPCODE_BITOP:
   case AGX_OPCODE_BFI:
   case AGX_OPCODE_BFEIL:
   case AGX_OPCODE_EXTR:
   case AGX_OPCODE_ASR:
   case AGX_OPCODE_CONVERT:
   case AGX_OPCODE_MOV:
   case AGX_OPCODE_MOV_IMM:
   case AGX_OPCODE_FLTNORM_AGX3:
   case AGX_OPCODE_PACK_RGB10A2_AGX3:
   case AGX_OPCODE_FLOOR:
   case AGX_OPCODE_CEIL:
   case AGX_OPCODE_TRUNC:
   case AGX_OPCODE_ROUNDEVEN:
   case AGX_OPCODE_RCP:
   case AGX_OPCODE_RSQRT:
   case AGX_OPCODE_SRSQRT:
   case AGX_OPCODE_LOG2:
   case AGX_OPCODE_EXP2:
   case AGX_OPCODE_SIN_PT_1:
   case AGX_OPCODE_SIN_PT_2:
   case AGX_OPCODE_SINC_AGX3:
   case AGX_OPCODE_BITTEST_SELECT_AGX3:
      break;
   case AGX_OPCODE_COLLECT:
      /* Avoid lengthening contiguous multi-register tile-store payload vectors
       * across LD_TILE; collecting format-packed outputs ahead of WAIT_PIX(4/12)
       * keeps RA copies outside the write lock. */
      if (seen_ld_tile)
         return false;
      break;
   default:
      return false;
   }

   agx_foreach_src(I, s) {
      const agx_index src = I->src[s];
      if (src.memory)
         return false;
      if (src.type != AGX_INDEX_NORMAL &&
          src.type != AGX_INDEX_UNIFORM &&
          src.type != AGX_INDEX_IMMEDIATE &&
          src.type != AGX_INDEX_NULL)
         return false;
   }

   return true;
}

static bool
agx3_pixel_lock_mem_barrier(const agx_instr *I, bool allow_tile_ops)
{
   if (allow_tile_ops &&
       (I->op == AGX_OPCODE_LD_TILE || I->op == AGX_OPCODE_ST_TILE ||
        I->op == AGX_OPCODE_GET_SR_COVERAGE ||
        I->op == AGX_OPCODE_GET_COVERAGE_1X_AGX3))
      return false;

   if (agx_opcodes_info[I->op].schedule_class != AGX_SCHEDULE_CLASS_NONE ||
       !agx_opcodes_info[I->op].can_eliminate ||
       !agx_opcodes_info[I->op].can_reorder)
      return true;

   return I->op == AGX_OPCODE_TEXTURE_SAMPLE ||
          I->op == AGX_OPCODE_TEXTURE_LOAD;
}

/* Sink each WAIT_PIX down to immediately before its first DAG dependent (or
 * memory/texture barrier) within the block, leaving waits with no in-block
 * dependent in place. Register pressure is unchanged since WAIT_PIX has no
 * operands. */
static void
shrink_sink_pixel_waits(struct sched_node **order, unsigned n,
                        const struct util_dynarray *dependents)
{
   for (unsigned p = n; p-- > 0;) {
      if (order[p]->instr->op != AGX_OPCODE_WAIT_PIX)
         continue;

      const unsigned w = order[p]->index;
      if (dependents[w].size == 0)
         continue;

      unsigned q = p + 1;
      for (; q < n; ++q) {
         if (agx3_pixel_lock_mem_barrier(order[q]->instr, false))
            break;
         bool depends = false;
         util_dynarray_foreach(&dependents[w], unsigned, d)
            depends |= *d == order[q]->index;
         if (depends)
            break;
      }

      if (q == n || q == p + 1)
         continue;

      struct sched_node *wait = order[p];
      memmove(&order[p], &order[p + 1], (q - 1 - p) * sizeof(order[0]));
      order[q - 1] = wait;
   }
}

static bool
agx3_shrink_block_pixel_barriers(agx_context *ctx, agx_block *block,
                                 bool native_uniforms, void *memctx,
                                 struct sched_dag_state *dag_state)
{
   struct util_dynarray all_nodes = UTIL_DYNARRAY_INIT;
   struct dag *dag = create_dag(ctx, block, memctx, native_uniforms, &all_nodes,
                                dag_state, false, false);
   if (!dag)
      return false;

   const unsigned n =
      util_dynarray_num_elements(&all_nodes, struct sched_node *);
   if (n < 2)
      return false;

   struct sched_node **nodes = util_dynarray_begin(&all_nodes);
   struct sched_node **order = ralloc_array(dag, struct sched_node *, n);
   struct util_dynarray *dependents =
      rzalloc_array(dag, struct util_dynarray, n);
   if (!order || !dependents)
      return false;

   for (unsigned i = 0; i < n; ++i) {
      order[i] = nodes[i];
      util_dynarray_init(&dependents[i], dag);
   }
   for (unsigned i = 0; i < n; ++i) {
      util_dynarray_foreach(&nodes[i]->dag.edges, struct dag_edge, edge) {
         struct sched_node *child = (struct sched_node *)edge->child;
         util_dynarray_append(&dependents[child->index], i);
      }
   }

   ilp_hoist_pixel_releases(order, n, dependents);
   shrink_sink_pixel_waits(order, n, dependents);

   bool changed = false;
   for (unsigned i = 0; i < n; ++i)
      changed |= order[i]->index != i;
   if (!changed)
      return false;

   agx_instr *first_after = NULL;
   agx_foreach_instr_in_block(block, I) {
      if (instr_after_logical_end(I)) {
         first_after = I;
         break;
      }
   }

   for (unsigned i = 0; i < n; ++i)
      agx_remove_instruction(order[i]->instr);
   for (unsigned i = 0; i < n; ++i) {
      if (first_after)
         list_addtail(&order[i]->instr->link, &first_after->link);
      else
         list_addtail(&order[i]->instr->link, &block->instructions);
   }
   return true;
}

/*
 * Post-schedule fragment pixel-lock shrinking for AGX3.
 *
 * Even after pressure and ILP scheduling, blocks skipped by ILP (for example
 * depth-writing blocks, <4-sample blend blocks, or blocks where pressure
 * scheduling declined to reorder on a peak tie) can still hold pixel locks
 * across unrelated work:
 *  1. SIGNAL_PIX(1) sunk below independent samples/ALU after ZS_EMIT_AGX3;
 *  2. WAIT_PIX(4/12) placed ahead of pure format-packing ALU (fltnorm, etc.);
 *  3. Pure per-pixel pre-blend ALU (e.g. sat(src * uniform) or 1 - alpha)
 *     sunk between WAIT_PIX(8) + LD_TILE and its blend consumer.
 *
 * For each block with pixel waits/releases:
 *  - First tighten SIGNAL_PIX (hoist to its last DAG predecessor) and WAIT_PIX
 *    (sink to its first DAG dependent, never crossing memory/texture ops).
 *  - Then hoist pure, side-effect-free ALU whose operands are all available
 *    before a WAIT_PIX ahead of that WAIT_PIX, strictly rejecting any move
 *    that raises either block peak register pressure or modeled RA demand.
 */
bool
agx3_shrink_pixel_locks(agx_context *ctx)
{
   if (!agx_isa_is_agx3(ctx->key->dev.encoding) ||
       ctx->stage != MESA_SHADER_FRAGMENT || ctx->is_preamble ||
       ctx->key->fs.ignore_tib_dependencies || ctx->any_interlock)
      return false;

   bool any_pixel_op = false;
   bool native_uniforms = false;
   agx_foreach_instr_global(ctx, I) {
      any_pixel_op |= I->op == AGX_OPCODE_WAIT_PIX ||
                      I->op == AGX_OPCODE_SIGNAL_PIX;
      native_uniforms |= native_uniform_write(I) ||
                         I->op == AGX_OPCODE_UNIFORM_STORE;
   }
   if (!any_pixel_op)
      return false;

   void *memctx = ralloc_context(ctx);
   struct sched_dag_state dag_state = {0};
   bool progress = false;

   /* Pass 1: DAG-valid SIGNAL_PIX hoisting and WAIT_PIX sinking. */
   agx_foreach_block(ctx, block) {
      bool block_has_pixel_op = false;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         if (I->op == AGX_OPCODE_WAIT_PIX || I->op == AGX_OPCODE_SIGNAL_PIX) {
            block_has_pixel_op = true;
            break;
         }
      }
      if (!block_has_pixel_op)
         continue;

      progress |= agx3_shrink_block_pixel_barriers(
         ctx, block, native_uniforms, memctx, &dag_state);
   }

   ralloc_free(dag_state.dag);
   dag_state.dag = NULL;
   if (dag_state.last_write)
      util_dynarray_fini(&dag_state.touched_writes);
   free(dag_state.last_write);

   /* Pass 2: Pressure-checked hoisting of independent pure ALU ahead of each
    * WAIT_PIX in the block. */
   if (ctx->alloc == 0) {
      ralloc_free(memctx);
      return progress;
   }

   bool liveness_ready = false;
   uint8_t *size16 = NULL;
   uint8_t *ra_size16 = NULL;
   BITSET_WORD *defined_after = NULL;
   const unsigned defined_words = BITSET_WORDS(ctx->alloc);

   agx_foreach_block(ctx, block) {
      bool has_wait = false;
      agx_foreach_instr_in_block(block, I) {
         if (instr_after_logical_end(I))
            break;
         if (I->op == AGX_OPCODE_WAIT_PIX) {
            has_wait = true;
            break;
         }
      }
      if (!has_wait)
         continue;

      if (!liveness_ready) {
         agx_compute_liveness(ctx);
         size16 = rzalloc_array(memctx, uint8_t, ctx->alloc);
         ra_size16 = rzalloc_array(memctx, uint8_t, ctx->alloc);
         defined_after = rzalloc_array(memctx, BITSET_WORD, defined_words);
         if (!size16 || !ra_size16 || !defined_after) {
            ralloc_free(memctx);
            return progress;
         }
         agx_foreach_instr_global(ctx, I) {
            agx_foreach_ssa_dest(I, d) {
               const unsigned v = I->dest[d].value;
               const uint8_t sz = agx_index_size_16(I->dest[d]);
               size16[v] = sz;
               ra_size16[v] = util_next_power_of_two(sz);
            }
         }
         liveness_ready = true;
      }

      const signed orig_peak = ilp_block_peak(ctx, block, size16, memctx);
      const signed orig_ra_peak =
         ilp_block_ra_demand(ctx, block, ra_size16, memctx);

      /* Non-safe iteration is intentional: `wait` stays stationary while
       * instructions strictly after `wait` move immediately before `wait`. */
      agx_foreach_instr_in_block(block, wait) {
         if (instr_after_logical_end(wait))
            break;
         if (wait->op != AGX_OPCODE_WAIT_PIX)
            continue;

         memset(defined_after, 0, defined_words * sizeof(BITSET_WORD));
         bool seen_ld_tile = false;

         struct list_head *cur = wait->link.next;
         while (cur != &block->instructions) {
            agx_instr *I = list_entry(cur, agx_instr, link);
            cur = cur->next;

            if (instr_after_logical_end(I) ||
                agx3_pixel_lock_mem_barrier(I, true))
               break;

            seen_ld_tile |= I->op == AGX_OPCODE_LD_TILE;

            bool hoistable = agx3_pixel_lock_hoistable_alu(I, seen_ld_tile);
            if (hoistable) {
               agx_foreach_ssa_src(I, s) {
                  if (BITSET_TEST(defined_after, I->src[s].value)) {
                     hoistable = false;
                     break;
                  }
               }
            }

            if (hoistable) {
               struct list_head *was_after = I->link.prev;
               list_del(&I->link);
               list_addtail(&I->link, &wait->link);

               if (ilp_block_peak(ctx, block, size16, memctx) > orig_peak ||
                   ilp_block_ra_demand(ctx, block, ra_size16, memctx) >
                      orig_ra_peak) {
                  list_del(&I->link);
                  list_add(&I->link, was_after);
                  hoistable = false;
               } else {
                  progress = true;
               }
            }

            if (!hoistable) {
               agx_foreach_ssa_dest(I, d)
                  BITSET_SET(defined_after, I->dest[d].value);
            }
         }
      }
   }

   ralloc_free(memctx);
   return progress;
}
