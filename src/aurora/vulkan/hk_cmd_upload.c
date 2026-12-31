/* SPDX-License-Identifier: MIT */
#include <inttypes.h>
#include "agx_chip.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "util/u_cpu_detect.h"
#include "util/u_debug.h"

static inline bool
hk_upload_caches_enabled(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip) ||
          agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2;
}

/* Root BOs are CPU write-back on M3 and later so recording can compare
 * uploaded roots directly from CPU L1/L2 for deduplication, then cleaned and
 * invalidated (dc civac) at command-buffer publication so GPU loads do not
 * snoop CPU L2. */
static struct agx_ptr
hk_pool_root_alloc(struct hk_cmd_buffer *cmd, uint32_t size,
                   uint32_t alignment, bool *cpu_cached_out)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   if (!agx_chip_agx3_path(dev->dev.chip))
      return hk_pool_alloc_from_cached(cmd, &cmd->uploader.main, size,
                                       alignment, HK_CMD_BO_MAIN,
                                       cpu_cached_out);

   return hk_pool_alloc_from_cached(cmd, &cmd->uploader.root, size, alignment,
                                    HK_CMD_BO_ROOT, cpu_cached_out);
}

static inline uint64_t
hk_root_hash_span(uint64_t h, const uint8_t *p, size_t len)
{
   const uint64_t k0 = UINT64_C(0x9e3779b97f4a7c15);
   const uint64_t k1 = UINT64_C(0xbf58476d1ce4e5b9);
   const uint64_t k2 = UINT64_C(0x94d049bb133111eb);
   const uint64_t k3 = UINT64_C(0x2545f4914f6cdd1d);
   size_t off = 0;

   if (len >= 32) {
      uint64_t h0 = h;
      uint64_t h1 = h ^ k1;
      uint64_t h2 = h ^ k2;
      uint64_t h3 = h ^ k3;
      do {
         uint64_t v0, v1, v2, v3;
         memcpy(&v0, p + off, 8);
         memcpy(&v1, p + off + 8, 8);
         memcpy(&v2, p + off + 16, 8);
         memcpy(&v3, p + off + 24, 8);
         h0 = (h0 ^ v0) * k0;
         h1 = (h1 ^ v1) * k1;
         h2 = (h2 ^ v2) * k2;
         h3 = (h3 ^ v3) * k3;
         off += 32;
      } while (off + 32 <= len);
      h = ((h0 ^ (h1 >> 17)) * k0) ^ ((h2 ^ (h3 >> 19)) * k1);
   }

   while (off + 8 <= len) {
      uint64_t v;
      memcpy(&v, p + off, 8);
      h = (h ^ v) * k0;
      off += 8;
   }
   if (off < len) {
      uint64_t v = 0;
      memcpy(&v, p + off, len - off);
      h = (h ^ v) * k0;
   }
   return h;
}

/* Hash the active uploaded spans of a root table starting past root_desc_addr
 * (bytes [0..8)), matching hk_root_bytes_equal() exactly. */
static inline uint32_t
hk_root_compute_hash(const void *data, VkPipelineBindPoint bind_point,
                     size_t root_size, uint8_t dynamic_buffer_end)
{
   static_assert(hk_root_descriptor_offset(root_desc_addr) == 0 &&
                    sizeof(((struct hk_root_descriptor_table *)0)
                              ->root_desc_addr) == 8,
                 "root_desc_addr must occupy bytes [0..8) of root table");
   const uint8_t *p = data;
   const size_t head_B = MIN2(
      root_size,
      hk_root_descriptor_offset(dynamic_buffers) +
         dynamic_buffer_end *
            sizeof(((struct hk_root_descriptor_table *)0)->dynamic_buffers[0]));
   const size_t tail_B = hk_root_descriptor_offset(set_dynamic_buffer_start);
   const size_t dyn_sizes_off_B =
      hk_root_descriptor_offset(dynamic_buffer_sizes);
   const size_t g16_off_B = hk_root_descriptor_offset(host_unif);
   const size_t tail_head_end_B = MIN2(
      root_size,
      dyn_sizes_off_B +
         dynamic_buffer_end *
            sizeof(((struct hk_root_descriptor_table *)0)
                      ->dynamic_buffer_sizes[0]));
   const size_t cs_end_B =
      hk_root_descriptor_offset(cs) +
      sizeof(((struct hk_root_descriptor_table *)0)->cs);
   const size_t push_off_B = hk_root_descriptor_offset(push);
   const bool skip_draw_gap =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && head_B > push_off_B;
   const size_t head_copy_B =
      (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && !skip_draw_gap &&
       head_B > cs_end_B && head_B <= push_off_B)
         ? cs_end_B
         : head_B;

   uint64_t h = (uint64_t)root_size * UINT64_C(0x9e3779b97f4a7c15);
   if (skip_draw_gap) {
      if (cs_end_B > 8)
         h = hk_root_hash_span(h, p + 8, cs_end_B - 8);
      h = hk_root_hash_span(h, p + push_off_B, head_B - push_off_B);
   } else if (head_copy_B > 8) {
      h = hk_root_hash_span(h, p + 8, head_copy_B - 8);
   }
   if (tail_B < root_size) {
      h = hk_root_hash_span(h, p + tail_B, tail_head_end_B - tail_B);
      if (g16_off_B < root_size)
         h = hk_root_hash_span(h, p + g16_off_B, root_size - g16_off_B);
   }
   return (uint32_t)(h ^ (h >> 32));
}

static inline bool
hk_root_bytes_equal(const void *uploaded_cpu,
                    const struct hk_root_descriptor_table *root,
                    bool skip_draw_gap, size_t cs_end_B, size_t push_off_B,
                    size_t head_B, size_t head_copy_B, size_t tail_B,
                    size_t tail_head_end_B, size_t g16_off_B, size_t root_size)
{
   const uint8_t *a = uploaded_cpu;
   const uint8_t *b = (const uint8_t *)root;
   const bool head_eq = skip_draw_gap
      ? ((cs_end_B <= 8 || memcmp(a + 8, b + 8, cs_end_B - 8) == 0) &&
         memcmp(a + push_off_B, b + push_off_B, head_B - push_off_B) == 0)
      : (head_copy_B <= 8 || memcmp(a + 8, b + 8, head_copy_B - 8) == 0);
   if (!head_eq)
      return false;
   if (tail_B >= root_size)
      return true;
   if (memcmp(a + tail_B, b + tail_B, tail_head_end_B - tail_B) != 0)
      return false;
   return g16_off_B >= root_size ||
          memcmp(a + g16_off_B, b + g16_off_B, root_size - g16_off_B) == 0;
}

static inline bool
hk_root_bytes_equal_for_size(const void *uploaded_cpu,
                             const struct hk_root_descriptor_table *root,
                             VkPipelineBindPoint bind_point, size_t size,
                             uint8_t dynamic_buffer_end)
{
   const size_t head_B = MIN2(
      size,
      hk_root_descriptor_offset(dynamic_buffers) +
         dynamic_buffer_end * sizeof(root->dynamic_buffers[0]));
   const size_t tail_B = hk_root_descriptor_offset(set_dynamic_buffer_start);
   const size_t dyn_sizes_off_B =
      hk_root_descriptor_offset(dynamic_buffer_sizes);
   const size_t g16_off_B = hk_root_descriptor_offset(host_unif);
   const size_t tail_head_end_B = MIN2(
      size,
      dyn_sizes_off_B +
         dynamic_buffer_end * sizeof(root->dynamic_buffer_sizes[0]));
   const size_t cs_end_B = hk_root_descriptor_offset(cs) + sizeof(root->cs);
   const size_t push_off_B = hk_root_descriptor_offset(push);
   const bool skip_draw_gap =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && head_B > push_off_B;
   const size_t head_copy_B =
      (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && !skip_draw_gap &&
       head_B > cs_end_B && head_B <= push_off_B)
         ? cs_end_B
         : head_B;
   return hk_root_bytes_equal(uploaded_cpu, root, skip_draw_gap, cs_end_B,
                              push_off_B, head_B, head_copy_B, tail_B,
                              tail_head_end_B, g16_off_B, size);
}

static inline bool
hk_root_history_should_probe(uint16_t miss_streak)
{
   /* Probe every draw until the 8-entry LRU (MRU + 7 history) has had a full
    * window to capture cyclic root sets. Once streaming is detected, probe in
    * 2-draw bursts (so the first draw demotes prev MRU and the second draw
    * demotes the first draw's root while checking history) at exponential
    * backoff points 24..25 and 72..73, then every 168 draws. Because 168 is
    * lcm(2,3,4,6,7,8) and 169 = -1 (mod 5), any switch from streaming back to
    * a repeating cycle of length 2..8 recovers within <= 338 draws (2 strides)
    * from any burst phase while running only 2 probes (3 hashes including the
    * lazy demoted MRU hash) per 168 draws in steady-state streaming (56x fewer
    * hashes vs per-draw hashing). */
   if (likely(miss_streak < 8u))
      return true;
   if (miss_streak < 72u)
      return (uint32_t)(miss_streak - 24u) <= 1u;
   return ((uint32_t)(miss_streak - 72u) % 168u) <= 1u;
}

/* Cheap O(1) early-reject before scanning unchanged head bytes in
 * hk_root_bytes_equal(): probe one word/slot from the dirty category most
 * likely to differ. Returns true only when an in-span byte actually differs;
 * returns false on equality or unknown dirty state so exact comparison runs. */
static inline bool
hk_root_mru_dirty_hint_differs(const struct hk_descriptor_state *desc,
                               const void *uploaded_cpu,
                               VkPipelineBindPoint bind_point, size_t root_size)
{
   const uint8_t dm = desc->root_change.dirty_mask;
   if (!dm)
      return false;

   const uint8_t *a = uploaded_cpu;
   const uint8_t *b = (const uint8_t *)&desc->root;
   if ((dm & HK_ROOT_DIRTY_PUSH) && desc->root_change.push_dirty_dwords) {
      const unsigned dw = (unsigned)ffsll(desc->root_change.push_dirty_dwords) - 1u;
      const size_t off =
         hk_root_descriptor_offset(push) + (size_t)dw * sizeof(uint32_t);
      if (off + sizeof(uint32_t) <= root_size &&
          memcmp(a + off, b + off, sizeof(uint32_t)) != 0)
         return true;
   }
   if ((dm & HK_ROOT_DIRTY_DYNBUF) && desc->root_change.dynbuf_dirty_mask) {
      const unsigned slot =
         (unsigned)ffsll(desc->root_change.dynbuf_dirty_mask) - 1u;
      if (slot < desc->dynamic_buffer_end) {
         const size_t off =
            hk_root_descriptor_offset(dynamic_buffers) +
            (size_t)slot * sizeof(desc->root.dynamic_buffers[0]);
         if (off + sizeof(desc->root.dynamic_buffers[0]) <= root_size &&
             memcmp(a + off, b + off, sizeof(desc->root.dynamic_buffers[0])) != 0)
            return true;
      }
   }
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
       (dm & HK_ROOT_DIRTY_BLEND_CONST)) {
      const size_t off = hk_root_descriptor_offset(draw.blend_constant);
      if (off + sizeof(desc->root.draw.blend_constant) <= root_size &&
          memcmp(a + off, b + off, sizeof(desc->root.draw.blend_constant)) != 0)
         return true;
   }
   return false;
}

static inline void
hk_root_history_demote_mru(struct hk_descriptor_state *desc)
{
   if (!desc->root_history_count) {
      for (unsigned i = 0; i < HK_ROOT_UPLOAD_HISTORY_SLOTS; ++i)
         desc->root_history_order[i] = (uint8_t)i;
   }
   const unsigned keep = MIN2((unsigned)desc->root_history_count,
                              HK_ROOT_UPLOAD_HISTORY_SLOTS - 1u);
   const uint8_t slot = desc->root_history_order[keep];
   for (unsigned i = keep; i > 0; --i)
      desc->root_history_order[i] = desc->root_history_order[i - 1];
   desc->root_history_order[0] = slot;

   desc->root_history[slot] = (struct hk_root_upload_history_entry){
      .ptr = desc->uploaded_root,
      .size = desc->uploaded_root_size,
      .hash = desc->uploaded_root_hash,
      .dynamic_buffer_end = desc->uploaded_dynamic_buffer_end,
      .cpu_cached = desc->uploaded_root_cpu_cached,
      .hash_valid = desc->uploaded_root_hash_valid,
   };
   desc->root_history_count = (uint8_t)(keep + 1u);
}

static inline void
hk_root_propagate_fs_proof(struct hk_graphics_state *gfx, uint64_t new_gpu,
                           const struct hk_root_descriptor_table *new_cpu,
                           size_t root_size, uint64_t new_push_clean,
                           uint64_t new_dynbuf_clean, bool verify)
{
   if (new_gpu == gfx->fs_root) {
      gfx->fs_root_checked_root = 0;
      gfx->fs_root_checked_push_mask = 0;
      gfx->fs_root_checked_dynbuf_mask = 0;
      return;
   }

   if (unlikely(verify)) {
      const uint32_t fs_size =
         gfx->fs_root_size ? MIN2(gfx->fs_root_size, (uint32_t)sizeof(*new_cpu))
                           : (uint32_t)sizeof(*new_cpu);
      if (!gfx->fs_root_cpu ||
          !hk_root_matches_for_fragment(gfx->fs_root_cpu, fs_size, new_cpu,
                                        root_size) ||
          !hk_root_matches_push_mask(gfx->fs_root_cpu, fs_size, new_cpu,
                                     root_size, new_push_clean) ||
          !hk_root_matches_dynbuf_mask(gfx->fs_root_cpu, fs_size, new_cpu,
                                       root_size, new_dynbuf_clean)) {
         mesa_loge("AGX3 propagated fs_root proof mismatch");
         abort();
      }
   }

   gfx->fs_root_checked_root = new_gpu;
   gfx->fs_root_checked_push_mask = new_push_clean;
   gfx->fs_root_checked_dynbuf_mask = new_dynbuf_clean;
}

static inline void
hk_root_finish_reuse(struct hk_cmd_buffer *cmd, struct hk_device *dev,
                     struct hk_descriptor_state *desc,
                     VkPipelineBindPoint bind_point, bool verify)
{
   desc->root.root_desc_addr = desc->uploaded_root.gpu;
   desc->uploaded_root_generation = desc->generation;
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      const bool size_changed =
         cmd->state.gfx.root_size != desc->uploaded_root_size;
      const bool cpu_changed =
         cmd->state.gfx.root_cpu != desc->uploaded_root.cpu;
      if (desc->root_change.blend_const_launched || size_changed ||
          (cmd->state.gfx.root &&
           desc->uploaded_root.gpu != cmd->state.gfx.root)) {
         cmd->state.gfx.g17p_bind_tail.valid = false;
         cmd->state.gfx.g17p_bind_tail.fs_record_in_tail_valid = false;
      }
      if (unlikely(size_changed || cpu_changed)) {
         cmd->state.gfx.fs_root_checked_root = 0;
         cmd->state.gfx.fs_root_checked_push_mask = 0;
         cmd->state.gfx.fs_root_checked_dynbuf_mask = 0;
      }
      cmd->state.gfx.root_cpu = desc->uploaded_root.cpu;
      cmd->state.gfx.root_size = desc->uploaded_root_size;
      cmd->state.gfx.root_cpu_cached = true;
      if (verify && agx_chip_agx3bc_path(dev->dev.chip) &&
          (cmd->state.gfx.root_fragment_snapshot_cpu !=
              desc->uploaded_root.cpu ||
           size_changed)) {
         hk_root_fragment_snapshot_publish(&cmd->state.gfx,
                                           desc->uploaded_root.cpu,
                                           desc->uploaded_root.cpu,
                                           desc->uploaded_root_size);
      }
   }
   hk_upload_stat(cmd, root_reuses, 1);
}

static uint64_t
hk_cmd_buffer_upload_root_for_shader(struct hk_cmd_buffer *cmd,
                                     VkPipelineBindPoint bind_point,
                                     const struct hk_shader *cs_shader)
{
   struct hk_device *dev = hk_cmd_buffer_device(cmd);
   struct hk_descriptor_state *desc = hk_get_descriptors_state(cmd, bind_point);
   struct hk_root_descriptor_table *root = &desc->root;
   const bool verify = unlikely(dev->dev.debug & AGX_DBG_VERIFY);
   const bool generated = hk_cmd_generates_roots(cmd, bind_point);
   const bool generated_cpu = generated && !cmd->state.generated.gpu_build;

   /* A compute shader's measured root prefix (hk_compile_nir()), or an
    * AGX2/AGX3 graphics pipeline's measured prefix; zero for an unmeasured
    * shader, which takes the whole table. */
   size_t root_size = sizeof(*root);
   if (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE) {
      if (cs_shader)
         root_size = hk_shader_root_size(cs_shader);
   } else if (hk_upload_caches_enabled(dev->dev.chip) &&
              bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      root_size = MIN2(root_size, hk_gfx_root_descriptor_size(cmd));
   }

   static_assert(
      hk_root_descriptor_offset(sampler_heap_address) >=
            hk_root_descriptor_offset(printf_buffer_address) &&
         hk_root_descriptor_offset(physical_sparse_map) >=
            hk_root_descriptor_offset(printf_buffer_address) &&
         hk_root_descriptor_offset(physical_sparse_base) >=
            hk_root_descriptor_offset(printf_buffer_address) &&
         hk_root_descriptor_offset(physical_sparse_size) >=
            hk_root_descriptor_offset(printf_buffer_address) &&
         hk_root_descriptor_offset(shared_atomic64_locks) >=
            hk_root_descriptor_offset(printf_buffer_address),
      "cold device-constant root fields must sit at or past printf_buffer_address");
   bool dev_consts_changed = false;
   if (unlikely(root_size > hk_root_descriptor_offset(printf_buffer_address))) {
      const uint64_t old_printf = root->printf_buffer_address;
      const uint64_t old_sampler = root->sampler_heap_address;
      const uint64_t old_sparse_map = root->physical_sparse_map;
      const uint64_t old_sparse_base = root->physical_sparse_base;
      const uint64_t old_sparse_size = root->physical_sparse_size;
      const uint64_t old_atomic64 = root->shared_atomic64_locks;
      hk_root_set_device_constants(root, dev);
      dev_consts_changed =
         old_printf != root->printf_buffer_address ||
         old_sampler != root->sampler_heap_address ||
         old_sparse_map != root->physical_sparse_map ||
         old_sparse_base != root->physical_sparse_base ||
         old_sparse_size != root->physical_sparse_size ||
         old_atomic64 != root->shared_atomic64_locks;
   }

   /* Dynamic buffers past the highest one ever bound are read by no bound
    * layout. Never read the uninitialized hole in an earlier upload.
    * Likewise, compute roots that reach push constants do not read the
    * larger graphics-only union.draw padding between cs and push, and
    * dynamic_buffer_sizes[] past dynamic_buffer_end is unread too. */
   const size_t head_B = MIN2(root_size,
      hk_root_descriptor_offset(dynamic_buffers) +
      desc->dynamic_buffer_end * sizeof(root->dynamic_buffers[0]));
   const size_t tail_B = hk_root_descriptor_offset(set_dynamic_buffer_start);
   const size_t dyn_sizes_off_B =
      hk_root_descriptor_offset(dynamic_buffer_sizes);
   const size_t g16_off_B = hk_root_descriptor_offset(host_unif);
   static_assert(hk_root_descriptor_offset(set_dynamic_buffer_start) <=
                    hk_root_descriptor_offset(dynamic_buffer_sizes),
                 "set_dynamic_buffer_start must precede dynamic_buffer_sizes");
   const size_t tail_head_end_B = MIN2(
      root_size,
      dyn_sizes_off_B +
         desc->dynamic_buffer_end * sizeof(root->dynamic_buffer_sizes[0]));
   const size_t cs_end_B = hk_root_descriptor_offset(cs) + sizeof(root->cs);
   const size_t push_off_B = hk_root_descriptor_offset(push);
   static_assert(
      hk_root_descriptor_offset(cs) + sizeof(root->cs) <=
         hk_root_descriptor_offset(push),
      "compute root arm precedes push constants");
   const bool skip_draw_gap =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && head_B > push_off_B;
   const size_t head_copy_B =
      (bind_point == VK_PIPELINE_BIND_POINT_COMPUTE && !skip_draw_gap &&
       head_B > cs_end_B && head_B <= push_off_B)
         ? cs_end_B
         : head_B;

   /* CPU-decoded descriptor programs use a new root identity to invalidate
    * their native program caches, even when only set memory changed.
    * hk_descriptor_root_inval_gen() advances on every non-value descriptor
    * state change (set binds, set_updated, meta restores, manual generation
    * bumps), while staying constant across push-constant, pure dynbuf, VB,
    * and draw-state alternations so an 8-entry LRU (MRU + 7 history) can
    * reuse immutable CPU write-back roots without re-uploading or flushing.
    * Generated commands need a table per sequence: the GPU makes equal ones
    * differ. */
   const uint64_t inval_gen = hk_descriptor_root_inval_gen(desc);
   const bool can_reuse =
      !generated_cpu && desc->uploaded_root_cpu_cached &&
      desc->uploaded_root.gpu != 0 &&
      inval_gen == desc->uploaded_root_inval_gen &&
      desc->dynamic_buffer_end == desc->uploaded_dynamic_buffer_end;

   /* If the prior uploaded graphics root was already proven fragment-equivalent
    * to gfx->fs_root and only hidden bypassable spans (push, dynbuf, VB
    * base/clamp) changed since then, propagate the positive fs_root proof in
    * O(1) to the new root so hk_agx3_fragment_root_select() skips all 7
    * visible-span memcmps. */
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const uint8_t dm = desc->root_change.dirty_mask;
   const bool can_prove_fs_root =
      bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && !generated &&
      !dev_consts_changed && gfx->fs_root != 0 && gfx->fs_root_cpu != NULL &&
      gfx->root != 0 && gfx->root_cpu != NULL &&
      desc->uploaded_root.gpu == gfx->root &&
      desc->uploaded_root.cpu == gfx->root_cpu &&
      desc->uploaded_root_size == gfx->root_size &&
      gfx->fs_root_size == gfx->root_size &&
      root_size == desc->uploaded_root_size &&
      inval_gen == desc->uploaded_root_inval_gen &&
      desc->dynamic_buffer_end == desc->uploaded_dynamic_buffer_end &&
      dm != 0 && !(dm & (HK_ROOT_DIRTY_OTHER | HK_ROOT_DIRTY_BLEND_CONST)) &&
      (gfx->root == gfx->fs_root || gfx->fs_root_checked_root == gfx->root);
   uint64_t fs_new_push_clean = 0;
   uint64_t fs_new_dynbuf_clean = 0;
   if (can_prove_fs_root) {
      const uint64_t valid_dynbuf_mask =
         desc->dynamic_buffer_end >= 64u
            ? UINT64_MAX
            : BITFIELD64_MASK(desc->dynamic_buffer_end);
      const bool same_as_fs = gfx->root == gfx->fs_root;
      const uint64_t prev_push_clean =
         same_as_fs ? UINT64_MAX : gfx->fs_root_checked_push_mask;
      const uint64_t prev_dynbuf_clean =
         same_as_fs ? valid_dynbuf_mask
                    : (gfx->fs_root_checked_dynbuf_mask & valid_dynbuf_mask);
      const uint64_t dirty_push =
         (dm & HK_ROOT_DIRTY_PUSH)
            ? (desc->root_change.push_dirty_dwords
                  ? desc->root_change.push_dirty_dwords
                  : UINT64_MAX)
            : 0;
      const uint64_t dirty_dynbuf =
         (dm & HK_ROOT_DIRTY_DYNBUF)
            ? (desc->root_change.dynbuf_dirty_mask
                  ? desc->root_change.dynbuf_dirty_mask
                  : UINT64_MAX)
            : 0;
      fs_new_push_clean = prev_push_clean & ~dirty_push;
      fs_new_dynbuf_clean = prev_dynbuf_clean & ~dirty_dynbuf;
   }

   uint32_t root_hash = 0;
   bool root_hash_valid = false;
   bool skip_history = false;
   if (can_reuse) {
      /* Fast path: check MRU without computing a hash, using a 1-word dirty
       * hint to reject streaming push/dynbuf/blend misses before memcmp scans
       * ~500 unchanged head bytes. */
      if (desc->uploaded_root_size >= root_size &&
          !hk_root_mru_dirty_hint_differs(desc, desc->uploaded_root.cpu,
                                          bind_point, root_size) &&
          hk_root_bytes_equal(desc->uploaded_root.cpu, root, skip_draw_gap,
                              cs_end_B, push_off_B, head_B, head_copy_B, tail_B,
                              tail_head_end_B, g16_off_B, root_size)) {
         /* When reusing a wider uploaded root for a narrower pipeline, keep
          * uploaded_root_size wide only if the unverified tail bytes still
          * match desc->root. Otherwise clamp uploaded_root_size to root_size
          * so a later wider pipeline sees hk_root_upload_needs_growth() and
          * uploads fresh bytes instead of reading stale tail data. */
         if (unlikely(desc->uploaded_root_size > root_size) &&
             !hk_root_bytes_equal_for_size(desc->uploaded_root.cpu, root,
                                           bind_point, desc->uploaded_root_size,
                                           desc->dynamic_buffer_end)) {
            desc->uploaded_root_size = root_size;
            desc->uploaded_root_hash_valid = false;
         }
         desc->root_history_miss_streak = 0;
         hk_root_finish_reuse(cmd, dev, desc, bind_point, verify);
         return desc->uploaded_root.gpu;
      }

      /* Streaming per-draw unique roots miss the 7-slot LRU on every draw.
       * Use adaptive 2-draw backoff bursts (hk_root_history_should_probe())
       * so streaming skips hashing while any switch back to a 2..8-root cycle
       * recovers reliably without power-of-2 aliasing. */
      skip_history = !hk_root_history_should_probe(desc->root_history_miss_streak);

      if (desc->root_history_count && !skip_history) {
         root_hash = hk_root_compute_hash(root, bind_point, root_size,
                                          desc->dynamic_buffer_end);
         root_hash_valid = true;
         for (unsigned h = 0; h < desc->root_history_count; ++h) {
            const uint8_t slot = desc->root_history_order[h];
            struct hk_root_upload_history_entry *e =
               &desc->root_history[slot];
            if (e->size < root_size)
               continue;
            if (e->size == root_size) {
               if (unlikely(!e->hash_valid)) {
                  e->hash = hk_root_compute_hash(e->ptr.cpu, bind_point, e->size,
                                                 e->dynamic_buffer_end);
                  e->hash_valid = true;
               }
               if (likely(e->hash != root_hash))
                  continue;
            }
            if (!hk_root_bytes_equal(e->ptr.cpu, root, skip_draw_gap, cs_end_B,
                                     push_off_B, head_B, head_copy_B, tail_B,
                                     tail_head_end_B, g16_off_B, root_size))
               continue;

            const struct hk_root_upload_history_entry hit = *e;
            for (unsigned i = h; i > 0; --i)
               desc->root_history_order[i] = desc->root_history_order[i - 1];
            desc->root_history_order[0] = slot;

            desc->root_history[slot] = (struct hk_root_upload_history_entry){
               .ptr = desc->uploaded_root,
               .size = desc->uploaded_root_size,
               .hash = desc->uploaded_root_hash,
               .dynamic_buffer_end = desc->uploaded_dynamic_buffer_end,
               .cpu_cached = desc->uploaded_root_cpu_cached,
               .hash_valid = desc->uploaded_root_hash_valid,
            };

            const bool full_match =
               hit.size == root_size ||
               hk_root_bytes_equal_for_size(hit.ptr.cpu, root, bind_point,
                                            hit.size, desc->dynamic_buffer_end);
            desc->uploaded_root = hit.ptr;
            desc->uploaded_root_size = full_match ? hit.size : root_size;
            desc->uploaded_dynamic_buffer_end = hit.dynamic_buffer_end;
            desc->uploaded_root_cpu_cached = hit.cpu_cached;
            desc->uploaded_root_inval_gen = inval_gen;
            if (full_match) {
               desc->uploaded_root_hash = hit.hash;
               desc->uploaded_root_hash_valid = hit.hash_valid;
            } else {
               desc->uploaded_root_hash = root_hash;
               desc->uploaded_root_hash_valid = true;
            }
            desc->root_history_miss_streak = 0;
            hk_root_finish_reuse(cmd, dev, desc, bind_point, verify);
            if (can_prove_fs_root && desc->uploaded_root_size == root_size) {
               hk_root_propagate_fs_proof(gfx, desc->uploaded_root.gpu,
                                          desc->uploaded_root.cpu, root_size,
                                          fs_new_push_clean,
                                          fs_new_dynbuf_clean, verify);
            }
            return desc->uploaded_root.gpu;
         }
      }
   }

   static_assert(sizeof(*root) <= HK_CMD_BO_SIZE,
                 "root descriptor table must fit in root uploader BOs");
   bool root_cached = false;
   struct agx_ptr root_ptr =
      hk_pool_root_alloc(cmd, root_size, 8, &root_cached);
   if (!root_ptr.gpu)
      return 0;

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      cmd->state.gfx.root_cpu = root_ptr.cpu;
      cmd->state.gfx.root_size = root_size;
      cmd->state.gfx.root_cpu_cached = root_cached;
   }

   /* A HAL200 tail built for the old root names it and must be rebuilt
    * before publication. Byte-identical roots keep that identity. */
   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
       cmd->state.gfx.root && root_ptr.gpu != cmd->state.gfx.root)
      cmd->state.gfx.g17p_bind_tail.valid = false;
   root->root_desc_addr = root_ptr.gpu;
   if (generated_cpu && !hk_cmd_note_generated_root(cmd, root_ptr.gpu, root_size))
      return 0;
   /* Capture a shadow snapshot only when the GPU-mapped root is uncached (or
    * AGX_DBG_VERIFY validates shadow parity). CPU write-back roots compare
    * directly from L1-cached root_cpu in hk_agx3_fragment_root_select(). */
   if ((!root_cached || verify) &&
       bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS &&
       agx_chip_agx3bc_path(dev->dev.chip)) {
      hk_root_fragment_snapshot_publish(gfx, root_ptr.cpu, root, root_size);
   }

   if (skip_draw_gap) {
      memcpy(root_ptr.cpu, root, cs_end_B);
      memcpy((uint8_t *)root_ptr.cpu + push_off_B,
             (const uint8_t *)root + push_off_B, head_B - push_off_B);
   } else {
      memcpy(root_ptr.cpu, root, head_copy_B);
   }
   if (tail_B < root_size) {
      memcpy((uint8_t *)root_ptr.cpu + tail_B, (const uint8_t *)root + tail_B,
             tail_head_end_B - tail_B);
      if (g16_off_B < root_size) {
         memcpy((uint8_t *)root_ptr.cpu + g16_off_B,
                (const uint8_t *)root + g16_off_B, root_size - g16_off_B);
      }
   }

   if (bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS) {
      if (can_prove_fs_root) {
         hk_root_propagate_fs_proof(gfx, root_ptr.gpu, root_ptr.cpu, root_size,
                                    fs_new_push_clean, fs_new_dynbuf_clean,
                                    verify);
      } else {
         gfx->fs_root_checked_root = 0;
         gfx->fs_root_checked_push_mask = 0;
         gfx->fs_root_checked_dynbuf_mask = 0;
      }
   }

   if (can_reuse && root_cached) {
      if (!skip_history)
         hk_root_history_demote_mru(desc);
      if (desc->root_history_miss_streak < 72u + 168u * 380u - 1u)
         desc->root_history_miss_streak++;
      else
         desc->root_history_miss_streak = 72u;
   } else {
      desc->root_history_count = 0;
      desc->root_history_miss_streak = 0;
   }

   desc->uploaded_root = root_ptr;
   desc->uploaded_root_size = root_size;
   desc->uploaded_root_generation = desc->generation;
   desc->uploaded_dynamic_buffer_end = desc->dynamic_buffer_end;
   desc->uploaded_root_cpu_cached = root_cached;
   desc->uploaded_root_inval_gen = inval_gen;
   desc->uploaded_root_hash = root_hash;
   desc->uploaded_root_hash_valid = root_hash_valid;
   hk_upload_stat(cmd, root_uploads, 1);
   const size_t tail_bytes =
      tail_B < root_size
         ? (tail_head_end_B - tail_B) +
              (g16_off_B < root_size ? root_size - g16_off_B : 0)
         : 0;
   hk_upload_stat(cmd, root_bytes,
                  (skip_draw_gap ? cs_end_B + (head_B - push_off_B)
                                 : head_copy_B) +
                     tail_bytes);
   return root_ptr.gpu;
}

__attribute__((hot)) uint64_t
hk_cmd_buffer_upload_compute_root(struct hk_cmd_buffer *cmd,
                                  const struct hk_shader *s)
{
   return hk_cmd_buffer_upload_root_for_shader(
      cmd, VK_PIPELINE_BIND_POINT_COMPUTE, s);
}

__attribute__((hot)) uint64_t
hk_cmd_buffer_upload_root(struct hk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   const struct hk_shader *cs_shader =
      bind_point == VK_PIPELINE_BIND_POINT_COMPUTE
         ? hk_only_variant(cmd->state.cs.shader)
         : NULL;
   return hk_cmd_buffer_upload_root_for_shader(cmd, bind_point, cs_shader);
}

uint64_t
hk_cmd_upload_constants(struct hk_cmd_buffer *cmd, const struct hk_shader *s,
                        mesa_shader_stage stage)
{
   if (!s || !s->data_size)
      return 0;

   assert(stage < MESA_SHADER_STAGES);
   if (s->constant_data_id &&
       cmd->state.constant_data[stage].id == s->constant_data_id &&
       hk_upload_caches_enabled(hk_cmd_buffer_device(cmd)->dev.chip)) {
      hk_upload_stat(cmd, constant_reuses, 1);
      return cmd->state.constant_data[stage].addr;
   }

   uint64_t addr = hk_pool_upload(cmd, s->data_ptr, s->data_size,
                                  HK_MIN_UBO_ALIGNMENT);
   if (!addr)
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   else {
      cmd->state.constant_data[stage].id = s->constant_data_id;
      cmd->state.constant_data[stage].addr = addr;
      hk_upload_stat(cmd, constant_uploads, 1);
      hk_upload_stat(cmd, constant_bytes, s->data_size);
   }
   return addr;
}

void
hk_cmd_upload_draw_params(struct hk_cmd_buffer *cmd, uint32_t first,
                          uint32_t first_instance)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool reuse_enabled =
      hk_upload_caches_enabled(hk_cmd_buffer_device(cmd)->dev.chip);
   uint32_t params[] = {first, first_instance};
   const uint32_t hash =
      ((first * 2654435761u) ^ (first_instance * 2246822519u)) >> 28;
   struct hk_draw_params_cache_entry *entry = &cmd->draw_params_cache[hash];

   /* Host validity describes the current binding, which may point at
    * indirect arguments. Only direct uploads enter the recording's cache,
    * and their pool storage stays immutable until command buffer reset.
    */
   if (reuse_enabled) {
      if (gfx->g17p_draw_params_host_valid && gfx->draw_params &&
          gfx->g17p_draw_params_value[0] == first &&
          gfx->g17p_draw_params_value[1] == first_instance) {
         hk_upload_stat(cmd, draw_param_reuses, 1);
         return;
      }

      if (likely(cmd->used_draw_params_cache && entry->valid &&
                 entry->first == first &&
                 entry->first_instance == first_instance)) {
         gfx->draw_params = entry->addr;
         memcpy(gfx->g17p_draw_params_value, params, sizeof(params));
         gfx->g17p_draw_params_host_valid = true;
         hk_upload_stat(cmd, draw_param_reuses, 1);
         return;
      }
   }

   const uint64_t addr = hk_pool_upload(cmd, params, sizeof(params), 4);
   gfx->g17p_draw_params_host_valid = addr != 0;
   gfx->draw_params = addr;
   if (!addr)
      return;
   memcpy(gfx->g17p_draw_params_value, params, sizeof(params));
   if (reuse_enabled) {
      entry->first = first;
      entry->first_instance = first_instance;
      entry->valid = 1;
      entry->addr = addr;
      cmd->used_draw_params_cache = true;
   }
   hk_upload_stat(cmd, draw_param_uploads, 1);
   hk_upload_stat(cmd, draw_param_bytes, sizeof(params));
}

void
hk_cmd_upload_draw_id(struct hk_cmd_buffer *cmd, uint32_t draw_id)
{
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const bool reuse_enabled =
      hk_upload_caches_enabled(hk_cmd_buffer_device(cmd)->dev.chip);
   struct hk_draw_id_cache_entry *entry =
      &cmd->draw_id_cache[draw_id & (ARRAY_SIZE(cmd->draw_id_cache) - 1u)];

   /* As for draw parameters, losing the binding preserves cached uploads. */
   if (reuse_enabled) {
      if (gfx->g17p_draw_id_host_valid && gfx->g17p_draw_id_value == draw_id &&
          gfx->draw_id_ptr) {
         hk_upload_stat(cmd, draw_id_reuses, 1);
         return;
      }

      if (likely(cmd->used_draw_id_cache && entry->valid &&
                 entry->draw_id == draw_id)) {
         gfx->draw_id_ptr = entry->addr;
         gfx->g17p_draw_id_value = draw_id;
         gfx->g17p_draw_id_host_valid = true;
         hk_upload_stat(cmd, draw_id_reuses, 1);
         return;
      }
   }

   gfx->g17p_draw_id_value = draw_id;
   /* Native uniform DMA reads a whole dword, including the high half. */
   gfx->draw_id_ptr = hk_pool_upload(cmd, &draw_id, sizeof(draw_id), 4);
   gfx->g17p_draw_id_host_valid = gfx->draw_id_ptr != 0;
   if (!gfx->draw_id_ptr)
      return;
   if (reuse_enabled) {
      entry->draw_id = draw_id;
      entry->valid = 1;
      entry->addr = gfx->draw_id_ptr;
      cmd->used_draw_id_cache = true;
   }
   hk_upload_stat(cmd, draw_id_uploads, 1);
   hk_upload_stat(cmd, draw_id_bytes, sizeof(draw_id));
}

uint64_t
hk_cmd_upload_group_count(struct hk_cmd_buffer *cmd,
                          VkDispatchIndirectCommand group_count)
{
   const uint32_t hash =
      ((group_count.x * 2654435761u) ^ (group_count.y * 2246822519u) ^
       (group_count.z * 3266489917u)) >>
      28;
   struct hk_group_count_cache_entry *entry = &cmd->group_count_cache[hash];
   if (likely(cmd->used_group_count_cache && entry->valid &&
              entry->x == group_count.x && entry->y == group_count.y &&
              entry->z == group_count.z))
      return entry->addr;

   const uint64_t addr =
      hk_pool_upload(cmd, &group_count, sizeof(group_count), 8);
   if (!addr) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return 0;
   }

   entry->x = group_count.x;
   entry->y = group_count.y;
   entry->z = group_count.z;
   entry->valid = 1;
   entry->addr = addr;
   cmd->used_group_count_cache = true;
   return addr;
}

void
hk_cmd_print_upload_stats(struct hk_cmd_buffer *cmd)
{
   const struct hk_upload_stats *s = &cmd->state.upload_stats;
   perf_debug(cmd, "CPU uploads: draws=%" PRIu64
              " descriptor_binds=%" PRIu64 " descriptor_noops=%" PRIu64
              " root=%" PRIu64 "/%" PRIu64 "B root_reuse=%" PRIu64
              " draw_params=%" PRIu64 "/%" PRIu64 "B draw_param_reuse=%" PRIu64
              " draw_id=%" PRIu64 "/%" PRIu64 "B draw_id_reuse=%" PRIu64
              " constants=%" PRIu64 "/%" PRIu64 "B constant_reuse=%" PRIu64,
              s->draws, s->descriptor_binds, s->descriptor_noops,
              s->root_uploads, s->root_bytes, s->root_reuses,
              s->draw_param_uploads, s->draw_param_bytes, s->draw_param_reuses,
              s->draw_id_uploads, s->draw_id_bytes, s->draw_id_reuses,
              s->constant_uploads, s->constant_bytes, s->constant_reuses);
}
