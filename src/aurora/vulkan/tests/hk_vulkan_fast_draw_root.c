/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * What the programs of consecutive draws load from the root.
 *
 * A draw that changes only push constants, dynamic offsets or vertex buffers
 * does not upload the root again: each stage that reads the changed bytes gets
 * a program over a copy of just those (hk_agx3_fast_direct_draw_bypass()).
 * Nothing in the command stream says that a program is stale, so this test
 * works it out. It records draws with random state changes between them and
 * after each one finds the vertex and fragment programs the stream now runs,
 * follows every uniform range they load to the bytes behind it, and compares
 * those with what the application last set: push constants, dynamic offsets,
 * descriptor sets, the descriptor that a push constant selects and vertex
 * buffers. Every push constant a program loads is
 * compared again at the end of the command buffer, so memory that a later draw
 * writes over shows as well.
 *
 * The draws are recorded into primary and secondary command buffers, across
 * render pass boundaries, dispatches and vkCmdExecuteCommands().
 *
 * The other half checks that the cached path is taken: a command buffer that
 * does nothing but draw with new push constants must not go through
 * hk_draw_impl() for each of them, nor upload the root for each unless the
 * fragment shader reads push constants by index.
 *
 * usage: hk-vulkan-fast-draw-root [first seed] [seeds]
 */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>
#include "aurora/lib/agx3c_va.h"
#include "hk_cmd_buffer.h"
#include "hk_cmd_pool.h"
#include "hk_descriptor_set.h"
#include "hk_device.h"
#include "hk_shader.h"
#include "hk_vulkan_fast_draw_root_shaders.h"

#define REQUIRE(x)                                                             \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)
#define VK_CHECK(x) REQUIRE((x) == VK_SUCCESS)

#define PUSH_DWORDS 32
#define SIZE        64
#define UBO_STRIDE  256
#define UBO_SLOTS   16
#define NUM_SETS1   2
/* The first slot after the buffers of both dynamic descriptors and set 1. */
#define UBO_TABLES  (2 * UBO_SLOTS + 2 + NUM_SETS1)

/* The uniform buffers in set 1 that push constant TABLE_PUSH selects from. The
 * second set has fewer than its layout: an application may leave the push
 * constant of a draw that does not use the buffer undefined. */
#define TABLE_SIZE 8
#define TABLE_PUSH 3
static const uint32_t table_sizes[NUM_SETS1] = {TABLE_SIZE, 3};

enum fs_mode {
   FS_NONE,
   FS_PUSH,
   FS_PUSH_SPREAD,
   FS_PUSH_INDEXED,
   FS_DYNAMIC_UBO,
   FS_SET1_UBO,
   FS_SET1_UBO_DISCARD,
};

/* The push constants each mode of the shaders reads. */
static const uint32_t vs_push_reads[] = {0xf, 0xf, 0, 0xf,
                                         0xf, BITFIELD_BIT(TABLE_PUSH)};
static const uint32_t fs_push_reads[] = {
   [FS_NONE] = 0,
   [FS_PUSH] = BITFIELD_RANGE(4, 6),
   [FS_PUSH_SPREAD] = BITFIELD_BIT(2) | BITFIELD_BIT(30),
   [FS_PUSH_INDEXED] = UINT32_MAX,
   [FS_DYNAMIC_UBO] = BITFIELD_BIT(5),
   [FS_SET1_UBO] = BITFIELD_BIT(6),
   [FS_SET1_UBO_DISCARD] = BITFIELD_BIT(6),
};

static const struct {
   int vs, fs;
   bool blend_constant;
   bool second_layout;
} pipeline_modes[] = {
   {0, FS_PUSH},         {0, FS_PUSH_SPREAD},      {0, FS_NONE},
   {1, FS_PUSH},         {0, FS_PUSH_INDEXED},     {0, FS_DYNAMIC_UBO},
   {2, FS_PUSH},         {0, FS_PUSH, .blend_constant = true},
   {0, FS_SET1_UBO},     {0, FS_PUSH, .second_layout = true},
   {0, FS_SET1_UBO_DISCARD},
   /* A vertex shader that reads a dynamic buffer does so through the root on
    * HAL200, and then every change of it takes a whole root. This one does
    * not. */
   {3, FS_NONE},         {3, FS_PUSH},             {3, FS_PUSH_SPREAD},
   {3, FS_PUSH_INDEXED}, {3, FS_DYNAMIC_UBO},      {3, FS_SET1_UBO},
   {3, FS_SET1_UBO_DISCARD},
   {4, FS_NONE},         {4, FS_PUSH},             {4, FS_SET1_UBO},
   {5, FS_NONE},         {5, FS_PUSH},             {5, FS_DYNAMIC_UBO},
};
#define NUM_PIPELINES ARRAY_SIZE(pipeline_modes)

static VkDevice dev;
static VkPhysicalDeviceMemoryProperties memory_props;
static VkPipelineLayout layouts[2];
static VkPipeline pipelines[NUM_PIPELINES], compute_pipeline;
static VkDescriptorSet set0, sets1[NUM_SETS1];
static VkBuffer ubo, vbo, ibo, indirect;
static uint64_t ubo_va, vbo_va;
static VkImageView color_view, depth_view;
static VkCommandPool pool;
static VkQueue queue;

static uint32_t rng;
static uint32_t
rnd(uint32_t n)
{
   rng ^= rng << 13;
   rng ^= rng >> 17;
   rng ^= rng << 5;
   return rng % n;
}

/* A draw of a secondary command buffer, and what is bound for it. The driver
 * keeps the commands of a secondary and records them when the primary executes
 * it, so that is when to look at them. */
struct deferred_draw {
   uint32_t push[PUSH_DWORDS];
   uint32_t dynamic[2];
   unsigned set1, pipeline;
   uint32_t vb_offset;
   bool indexed, is_indirect, little_room;
   uint32_t first_instance;
};

/* A push constant a program loaded, to compare again at the end. */
struct loaded {
   const uint8_t *cpu;
   uint16_t value;
};

struct state {
   VkCommandBuffer handle;
   struct hk_cmd_buffer *cmd;

   /* What the application set. */
   uint32_t push[PUSH_DWORDS];
   uint32_t dynamic[2];
   unsigned set1, pipeline;
   uint32_t vb_offset;

   /* Push constants when the root was last uploaded. */
   uint32_t uploaded_push[PUSH_DWORDS];
   uint64_t root_uploads;

   uint64_t vs_program, fs_program;
   const struct hk_cs *cs;
   uint64_t chunk;

   struct util_dynarray loaded;
   unsigned draws, fast_draws, table_reads;

   /* For a secondary command buffer. */
   bool defer, little_room;
   struct util_dynarray deferred;
};

static void
fail(const struct state *s, const char *stage, const char *what, unsigned at,
     uint64_t got, uint64_t want)
{
   fprintf(stderr,
           "FAIL: draw %u (pipeline %u, %s path), %s program: %s at %u is "
           "0x%" PRIx64 ", not 0x%" PRIx64 "\n",
           s->draws, s->pipeline,
           s->cmd->state.gfx.direct_draw_fast.arm_state == HK_AGX3_ARM_USED
              ? "cached"
              : "full",
           stage, what, at, got, want);
   exit(1);
}

/* The host mapping of command buffer memory. */
static const uint8_t *
host(const struct hk_cmd_buffer *cmd, uint64_t va)
{
   const struct list_head *lists[] = {&cmd->uploader.main.bos,
                                      &cmd->uploader.root.bos};
   for (unsigned i = 0; i < ARRAY_SIZE(lists); ++i) {
      list_for_each_entry(struct hk_cmd_bo, bo, lists[i], link) {
         if (va >= bo->addr && va < bo->addr + bo->size)
            return (const uint8_t *)bo->map + (va - bo->addr);
      }
   }
   return NULL;
}

struct ranges {
   const struct agx3_ioto_uniform_range *ranges;
   unsigned count;
   const struct hk_g17p_inline_push_loader *inline_loader;
   const uint32_t *inline_push;
};

/* The ranges that a program was composed from. */
static bool
find_ranges(const struct hk_g17p_graphics_ioto_cache_entry *c, uint64_t program,
            struct ranges *out)
{
   if (c->loader_program == program) {
      *out = (struct ranges){c->loader_ranges, c->loader_range_count,
                             c->inline_push_loader, c->inline_push_values};
      return true;
   }
   for (unsigned i = 0; i < c->history_count; ++i) {
      const struct hk_g17p_ioto_history_entry *h = &c->history[i];
      if (h->loader_program == program) {
         *out = (struct ranges){h->loader_ranges, h->range_count,
                                h->inline_push_loader, h->inline_push_values};
         return true;
      }
   }
   return false;
}

/* A program with the push constants in its instructions: they follow each other
 * in the order of the push ranges of the launch it was recorded from. */
static void
check_inline_push(struct state *s, const char *stage, unsigned index,
                  const struct hk_shader *shader, const struct ranges *r)
{
   const struct hk_graphics_state *gfx = &s->cmd->state.gfx;
   const struct hk_g17p_launch *launch = NULL;
   for (unsigned slot = 0; slot < HK_G17P_LAUNCH_SLOTS; ++slot) {
      if (hk_g17p_launch_slot_valid(gfx, index, slot) &&
          gfx->g17p_launch[index][slot].inline_push_loader == r->inline_loader)
         launch = &gfx->g17p_launch[index][slot];
   }
   if (!launch)
      fail(s, stage, "inline push constant launch", 0, 0, 0);

   const uint32_t *value = r->inline_push;
   unsigned spans = 0;
   for (unsigned i = 0; i < launch->count; ++i) {
      if (launch->source[i] != HK_G17P_RANGE_SOURCE_PUSH)
         continue;
      const struct agx3_uniform_dma_span *span = NULL;
      for (unsigned j = 0; j < shader->b.info.agx3_uniform_dma_count; ++j) {
         if (shader->b.info.agx3_uniform_dma[j].dest == launch->start_halfs[i])
            span = &shader->b.info.agx3_uniform_dma[j];
      }
      REQUIRE(span && span->source == AGX3_UNIFORM_DMA_POINTER &&
              span->pointer == shader->info.agx3_root_uniform);
      const unsigned first =
         (span->offset_B - hk_root_descriptor_offset(push)) / 4;
      for (unsigned d = 0; d < span->halfs / 2; ++d, ++value) {
         if (*value != s->push[first + d])
            fail(s, stage, "inline push constant", first + d, *value,
                 s->push[first + d]);
      }
      spans++;
   }
   REQUIRE(spans == shader->b.info.agx3_uniform_dma_count);
}

/* The buffer that a descriptor of the table in set 1 names. */
static uint64_t
table_va(unsigned set1, unsigned element)
{
   return ubo_va + (UBO_TABLES + set1 * TABLE_SIZE + element) * UBO_STRIDE;
}

/* A half word of the root that a program reads from va. */
static void
check_root_bytes(struct state *s, const char *stage, unsigned at, uint64_t va)
{
   const unsigned push_B = hk_root_descriptor_offset(push);
   const bool push = at >= push_B && at < push_B + sizeof(s->push);
   const uint8_t *cpu = host(s->cmd, va);
   if (!cpu)
      fail(s, stage, "root address", at, va, 0);
   uint16_t got, want;
   memcpy(&got, cpu, 2);
   memcpy(&want, (const uint8_t *)&s->cmd->state.gfx.descriptors.root + at, 2);
   if (got != want)
      fail(s, stage, push ? "push constant byte" : "root byte",
           push ? at - push_B : at, got, want);
   if (push) {
      const struct loaded l = {.cpu = cpu, .value = got};
      util_dynarray_append(&s->loaded, l);
   }
}

/* push_reads: the push constants the source of the shader reads. */
static void
check_program(struct state *s, const char *stage, unsigned index,
              const struct hk_shader *shader, uint32_t push_reads,
              uint64_t program)
{
   struct hk_cmd_buffer *cmd = s->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   const struct hk_descriptor_state *desc = &gfx->descriptors;

   struct ranges r;
   if (!find_ranges(&gfx->g17p_ioto[index], program, &r))
      fail(s, stage, "program", 0, program, 0);

   /* The root as a draw that uploads all of it would leave it. */
   const struct hk_root_descriptor_table *truth = &desc->root;
   if (memcmp(truth->push, s->push, sizeof(s->push)) != 0)
      fail(s, stage, "recorded push constants", 0, 0, 0);
   const unsigned push_B = hk_root_descriptor_offset(push);

   const uint64_t set1 = hk_descriptor_set_addr(
      hk_descriptor_set_from_handle(sets1[s->set1]));
   if (truth->sets[1] != set1)
      fail(s, stage, "recorded set 1", 0, truth->sets[1], set1);

   if (r.inline_loader) {
      check_inline_push(s, stage, index, shader, &r);
      return;
   }

   uint64_t from[512] = {0};
   for (unsigned i = 0; i < r.count; ++i) {
      for (unsigned h = 0; h < r.ranges[i].size_halfs; ++h) {
         REQUIRE(r.ranges[i].start_halfs + h < ARRAY_SIZE(from));
         from[r.ranges[i].start_halfs + h] = r.ranges[i].address + 2 * h;
      }
   }

   const unsigned root = shader->info.agx3_root_uniform;
   uint32_t push_checked = 0;
   unsigned table_reads = 0;
   for (unsigned i = 0; i < shader->b.info.agx3_uniform_dma_count; ++i) {
      const struct agx3_uniform_dma_span *span =
         &shader->b.info.agx3_uniform_dma[i];
      const bool in_root = span->pointer == root;
      const unsigned set = in_root ? 0 : (span->pointer - root - 4) / 4;

      if (span->source == AGX3_UNIFORM_DMA_INDEXED) {
         REQUIRE(!in_root && set == 1 &&
                 span->descriptor_B == push_B + 4 * TABLE_PUSH);
         push_checked |= BITFIELD_BIT(TABLE_PUSH);
         table_reads++;

         /* Nothing past the end of the set may be read. */
         const uint32_t element = MIN2(s->push[TABLE_PUSH], TABLE_SIZE - 1);
         const uint64_t va = from[span->dest];
         const struct hk_descriptor_set *bound =
            hk_descriptor_set_from_handle(sets1[s->set1]);
         if (element >= table_sizes[s->set1] &&
             (va == AGX_ZERO_PAGE_ADDRESS ||
              (va >= set1 && va + 2 * span->halfs <= set1 + bound->size)))
            continue;

         const uint64_t want =
            set1 + span->offset_B + ((uint64_t)element << span->index.shift);
         if (va != want)
            fail(s, stage, "selected descriptor", element, va, want);

         struct hk_buffer_address got;
         REQUIRE(2 * span->halfs <= sizeof(got));
         memset(&got, 0, sizeof(got));
         memcpy(&got, (const uint8_t *)bound->mapped_ptr + (va - set1),
                2 * span->halfs);
         if (got.base_addr != table_va(s->set1, element))
            fail(s, stage, "selected buffer", element, got.base_addr,
                 table_va(s->set1, element));
         continue;
      }

      if (span->source == AGX3_UNIFORM_DMA_BUFFER) {
         struct hk_buffer_address buffer;
         uint64_t want;
         if (in_root) {
            const unsigned slot =
               (span->descriptor_B -
                hk_root_descriptor_offset(dynamic_buffers)) /
               sizeof(buffer);
            REQUIRE(slot < 2);
            want = ubo_va + slot * UBO_SLOTS * UBO_STRIDE + s->dynamic[slot];
         } else {
            REQUIRE(set == 1);
            memcpy(&buffer,
                   (const uint8_t *)hk_descriptor_set_from_handle(
                      sets1[s->set1])
                         ->mapped_ptr +
                      span->descriptor_B,
                   sizeof(buffer));
            want = buffer.base_addr;
         }
         if (from[span->dest] != want + span->offset_B)
            fail(s, stage, "uniform buffer", i, from[span->dest],
                 want + span->offset_B);
         continue;
      }

      for (unsigned h = 0; h < span->halfs; ++h) {
         const uint64_t va = from[span->dest + h];
         const unsigned at = span->offset_B + 2 * h;
         if (!in_root) {
            if (va != truth->sets[set] + at)
               fail(s, stage, "set address", set, va, truth->sets[set] + at);
            continue;
         }
         /* A span may cover push constants between those the shader reads. */
         if (at >= push_B && at < push_B + sizeof(s->push)) {
            const uint32_t bit = BITFIELD_BIT((at - push_B) / 4);
            if (!(push_reads & bit))
               continue;
            push_checked |= bit;
         }
         check_root_bytes(s, stage, at, va);
      }
   }

   /* The launch copies the descriptor that a push constant selects, but leaves
    * the loads of a constant program that computes to that. */
   if (index == 0 && pipeline_modes[s->pipeline].vs >= 4 &&
       !shader->b.info.has_preamble && table_reads != 1)
      fail(s, stage, "copies of the selected descriptor", 0, table_reads, 1);
   s->table_reads += table_reads;

   /* The root's address and the set addresses, for shaders that use them. */
   for (unsigned i = 0; i < shader->info.set_count; ++i) {
      const uint64_t va = from[root + 4 + 4 * i];
      if (!va)
         continue;
      const uint8_t *cpu = host(cmd, va);
      uint64_t got = 0;
      if (cpu)
         memcpy(&got, cpu, 8);
      if (got != truth->sets[i])
         fail(s, stage, "loaded set address", i, got, truth->sets[i]);
   }
   if (from[root] && (!shader->b.info.agx3_root_uniform_usage_valid ||
                      shader->b.info.agx3_main_uses_root_uniform ||
                      (shader->b.info.has_preamble &&
                       shader->b.info.agx3_preamble_uses_root_uniform))) {
      const uint8_t *cpu = host(cmd, from[root]);
      if (!cpu)
         fail(s, stage, "root", 0, from[root], 0);
      uint64_t va;
      memcpy(&va, cpu, 8);
      u_foreach_bit(d, push_reads & ~push_checked) {
         check_root_bytes(s, stage, push_B + 4 * d, va + push_B + 4 * d);
         check_root_bytes(s, stage, push_B + 4 * d + 2, va + push_B + 4 * d + 2);
      }
      push_checked = push_reads;
      const struct hk_root_spans *spans = &shader->info.agx3_root_spans;
      for (unsigned at = spans->start_B[0]; at < spans->end_B[0]; at += 2)
         check_root_bytes(s, stage, at, va + at);
   }
   if (push_checked != push_reads)
      fail(s, stage, "push constants that nothing loads", 0, push_checked,
           push_reads);
}

static uint64_t
stream_vs_program(const struct hk_cs *cs)
{
   uint32_t w[4];
   memcpy(w, cs->agx3_vdm_vs_emitted, sizeof(w));
   return ((uint64_t)((w[2] >> 22) & 0x3ff) << 38) | ((uint64_t)w[3] << 6);
}

/* Whether the record of a PPP state update at `at` holds the program. */
static bool
record_sets_fs(const struct hk_cmd_buffer *cmd, const uint8_t *at,
               uint64_t program)
{
   uint32_t w[2];
   memcpy(w, at, sizeof(w));
   const uint64_t pointer = ((uint64_t)(w[0] & 0xff) << 32) | w[1];
   const unsigned words =
      (w[0] >> 8) & AGX_VDM_PPP_STATE_CORE_MAX_SIZE_WORDS;

   /* A HAL200 record is in the draw-state pool, seen through a low window or
    * not; one of the others is in the ordinary pool, relative to a base. */
   const struct hk_uploader *up = &cmd->uploader.vdm;
   const uint8_t *record = NULL;
   uint32_t compact;
   if (up->map && pointer >= up->base && pointer - up->base < up->offset)
      record = up->map + (pointer - up->base);
   else if (up->map &&
            agx_g17p_vdm_alias_compact_inline(up->vdm_alias, &compact) &&
            pointer >= compact && pointer - compact < up->offset)
      record = up->map + (pointer - compact);
   if (!record)
      record = host(cmd, pointer);
   if (!record)
      record = host(cmd, pointer + AGX_M5_DRIVER_BASE);
   if (!record || !words || words > 128)
      return false;

   /* The address is in 64-byte units. */
   const uint32_t want = (uint32_t)(program >> 6);
   for (unsigned i = 0; i < words; ++i) {
      uint32_t got;
      memcpy(&got, record + 4 * i, 4);
      if (got == want)
         return true;
   }
   return false;
}

/* Whether the words recorded since `from` point the fragment stage at the
 * program. */
static bool
stream_sets_fs(const struct hk_cmd_buffer *cmd, const uint8_t *from,
               const uint8_t *to, uint64_t program)
{
   for (const uint8_t *p = from; p + 8 <= to; p += 4) {
      if (record_sets_fs(cmd, p, program))
         return true;
   }
   return false;
}

static void
record_draw(const struct state *s, bool indexed, bool is_indirect,
            uint32_t first_instance)
{
   if (is_indirect)
      vkCmdDrawIndirect(s->handle, indirect, 0, 1, 16);
   else if (indexed)
      vkCmdDrawIndexed(s->handle, 3, 1, 0, 0, first_instance);
   else
      vkCmdDraw(s->handle, 3, 1, 0, first_instance);
}

static void
draw(struct state *s, bool indexed, bool is_indirect, uint32_t first_instance)
{
   if (s->defer) {
      struct deferred_draw d = {
         .set1 = s->set1,
         .pipeline = s->pipeline,
         .vb_offset = s->vb_offset,
         .indexed = indexed,
         .is_indirect = is_indirect,
         .little_room = s->little_room,
         .first_instance = first_instance,
      };
      memcpy(d.push, s->push, sizeof(d.push));
      memcpy(d.dynamic, s->dynamic, sizeof(d.dynamic));
      util_dynarray_append(&s->deferred, d);
      s->little_room = false;
      record_draw(s, indexed, is_indirect, first_instance);
      return;
   }

   struct hk_cmd_buffer *cmd = s->cmd;
   struct hk_graphics_state *gfx = &cmd->state.gfx;
   struct hk_agx3_direct_draw_fast *fast = &gfx->direct_draw_fast;
   const struct hk_cs *before_cs = cmd->current_cs.gfx;
   const uint8_t *before = before_cs ? before_cs->current : NULL;
   const uint64_t chunk = before_cs ? before_cs->chunk.gpu : 0;
   const uint8_t *vdm_map = cmd->uploader.vdm.map;

   /* Only a draw through the cached path marks it used. */
   const uint8_t arm_state = fast->arm_state;
   fast->arm_state = HK_AGX3_ARM_NONE;
   record_draw(s, indexed, is_indirect, first_instance);
   const bool was_fast = fast->arm_state == HK_AGX3_ARM_USED;
   if (fast->arm_state == HK_AGX3_ARM_NONE && fast->valid)
      fast->arm_state = arm_state;
   REQUIRE(!vk_command_buffer_has_error(&cmd->vk));

   struct hk_cs *cs = cmd->current_cs.gfx;
   REQUIRE(cs);
   const bool native = agx_chip_native_agx3(hk_cmd_buffer_device(cmd)->dev.chip);
   /* Some draws leave cs without a record of the vertex state they wrote. */
   const bool vs_known = cs->agx3_vdm_vs_emitted_valid;
   const uint64_t vs_program = vs_known ? stream_vs_program(cs)
                                        : gfx->g17p_ioto[0].loader_program;
   const uint64_t fs_program = native ? cs->g17p_bind_tail.fs_program
                                      : cs->m5_ppp_emitted.fragment_program;

   struct hk_linked_shader *linked_vs = gfx->linked[MESA_SHADER_VERTEX];
   struct hk_linked_shader *linked_fs = gfx->linked[MESA_SHADER_FRAGMENT];
   struct hk_shader *fs = hk_bound_fs(cmd);
   if (linked_fs->g17p_layout)
      fs = linked_fs->g17p_layout;
   check_program(s, "vertex", 0,
                 hk_linked_shader_source(hk_bound_hw_vs(gfx), linked_vs),
                 vs_push_reads[pipeline_modes[s->pipeline].vs], vs_program);
   check_program(s, "fragment", 1, hk_linked_shader_source(fs, linked_fs),
                 fs_push_reads[pipeline_modes[s->pipeline].fs], fs_program);

   const uint64_t vb = vbo_va + s->vb_offset;
   if (gfx->descriptors.root.draw.attrib_base[0] != vb)
      fail(s, "vertex", "vertex buffer", 0,
           gfx->descriptors.root.draw.attrib_base[0], vb);

   /* cs only remembers what the stream should hold. See that the draw wrote
    * it there, unless it may be in an earlier chunk or record buffer. */
   if (cs == s->cs && cs == before_cs && cs->chunk.gpu == chunk &&
       cmd->uploader.vdm.map == vdm_map &&
       list_length(&cmd->vdm_allocations) <= 1) {
      const uint8_t *after = cs->current;
      if (vs_known && vs_program != s->vs_program &&
          !memmem(before, after - before, cs->agx3_vdm_vs_emitted,
                  cs->agx3_vdm_vs_emitted_len))
         fail(s, "vertex", "program not in the stream", 0, 0, vs_program);
      if (fs_program != s->fs_program &&
          !stream_sets_fs(cmd, before, after, fs_program))
         fail(s, "fragment", "program not in the stream", 0, 0, fs_program);
   }
   s->cs = cs;
   s->vs_program = vs_program;
   s->fs_program = fs_program;

   if (cmd->state.upload_stats.root_uploads != s->root_uploads) {
      s->root_uploads = cmd->state.upload_stats.root_uploads;
      memcpy(s->uploaded_push, s->push, sizeof(s->push));
   }
   s->draws++;
   s->fast_draws += was_fast;
}

static void
push_range(struct state *s, unsigned first, unsigned count,
           const uint32_t *values)
{
   memcpy(&s->push[first], values, 4 * count);
   vkCmdPushConstants(s->handle,
                      layouts[pipeline_modes[s->pipeline].second_layout],
                      VK_SHADER_STAGE_ALL, 4 * first, 4 * count, values);
}

/* Few different values, so that they often come back to what they were. */
static void
push_random(struct state *s, unsigned first, unsigned count)
{
   uint32_t values[PUSH_DWORDS];
   for (unsigned i = 0; i < count; ++i) {
      values[i] = first + i == TABLE_PUSH
                     ? rnd(TABLE_SIZE + 2)
                     : 0x01010101u * (1 + rnd(3)) + ((first + i) << 8);
   }
   push_range(s, first, count, values);
}

static void
bind_sets(struct state *s, bool only_set1)
{
   const VkPipelineLayout layout =
      layouts[pipeline_modes[s->pipeline].second_layout];
   const VkDescriptorSet sets[] = {set0, sets1[s->set1]};
   if (only_set1)
      vkCmdBindDescriptorSets(s->handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              layout, 1, 1, &sets[1], 0, NULL);
   else
      vkCmdBindDescriptorSets(s->handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              layout, 0, 2, sets, 2, s->dynamic);
}

static void
bind_vertex_buffer(struct state *s)
{
   const VkDeviceSize offset = s->vb_offset;
   vkCmdBindVertexBuffers(s->handle, 0, 1, &vbo, &offset);
}

static void
set_viewport(struct state *s, unsigned size)
{
   const VkViewport vp = {0, 0, size, size, 0, 1};
   vkCmdSetViewport(s->handle, 0, 1, &vp);
}

/* Bind everything a draw needs, as after vkCmdExecuteCommands(). */
static void
bind_all(struct state *s)
{
   vkCmdBindPipeline(s->handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                     pipelines[s->pipeline]);
   bind_sets(s, false);
   push_random(s, 0, PUSH_DWORDS);
   bind_vertex_buffer(s);
   vkCmdBindIndexBuffer(s->handle, ibo, 0, VK_INDEX_TYPE_UINT16);
   set_viewport(s, SIZE);
   const VkRect2D scissor = {{0, 0}, {SIZE, SIZE}};
   vkCmdSetScissor(s->handle, 0, 1, &scissor);
   vkCmdSetCullMode(s->handle, VK_CULL_MODE_NONE);
   vkCmdSetStencilReference(s->handle, VK_STENCIL_FACE_FRONT_AND_BACK, 0);
   vkCmdSetBlendConstants(s->handle, (const float[4]){0, 0, 0, 0});
}

static void
begin_rendering(VkCommandBuffer cb, VkRenderingFlags flags)
{
   const VkRenderingAttachmentInfo color = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = color_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingAttachmentInfo depth = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = depth_view,
      .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
      .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
   };
   const VkRenderingInfo info = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .flags = flags,
      .renderArea = {{0, 0}, {SIZE, SIZE}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &color,
      .pDepthAttachment = &depth,
   };
   vkCmdBeginRendering(cb, &info);
}

static void
state_init(struct state *s, VkCommandBuffer cb)
{
   *s = (struct state){
      .handle = cb,
      .cmd = hk_cmd_buffer_from_handle(cb),
   };
   util_dynarray_init(&s->loaded, NULL);
   util_dynarray_init(&s->deferred, NULL);
}

/* The push constants every draw's programs load are still there. */
static void
state_finish(struct state *s)
{
   util_dynarray_foreach(&s->loaded, struct loaded, l) {
      uint16_t now;
      memcpy(&now, l->cpu, sizeof(now));
      if (now != l->value) {
         fprintf(stderr, "FAIL: a push constant that a draw loads was "
                         "overwritten: 0x%x, was 0x%x\n",
                 now, l->value);
         exit(1);
      }
   }
   util_dynarray_fini(&s->loaded);
   util_dynarray_fini(&s->deferred);
}

/* Have the next uploads run out part of the way through a draw: the copy for
 * the fragment program may fit and the one for the vertex program not. */
static void
leave_little_room(struct hk_cmd_buffer *cmd)
{
   struct hk_uploader *main = &cmd->uploader.main;
   const uint32_t main_left = 4 * rnd(24);
   if (main->map && main->offset + main_left < main->capacity)
      main->offset = main->capacity - main_left;
   const uint32_t ioto_left = HK_IOTO_PROGRAM_ALIGNMENT * rnd(8);
   if (rnd(2) && cmd->ioto.map &&
       cmd->ioto.cursor + ioto_left < cmd->ioto.capacity)
      cmd->ioto.cursor = cmd->ioto.capacity - ioto_left;
}

static void
random_draws(struct state *s, unsigned draws)
{
   for (unsigned i = 0; i < draws; ++i) {
      for (unsigned changes = rnd(3); changes; --changes) {
         switch (rnd(24)) {
         case 0 ... 3:
            /* Vertex stage only, for most of the pipelines. */
            push_random(s, rnd(4), 1);
            break;
         case 4 ... 8:
            push_random(s, 4 + rnd(6), 1 + rnd(3));
            break;
         case 9: {
            const unsigned first = rnd(PUSH_DWORDS);
            push_random(s, first, 1 + rnd(PUSH_DWORDS - first));
            break;
         }
         case 10 ... 11:
            /* What the uploaded root holds. */
            push_range(s, 0, PUSH_DWORDS, s->uploaded_push);
            break;
         case 12 ... 13:
            s->dynamic[rnd(2)] = rnd(UBO_SLOTS) * UBO_STRIDE;
            bind_sets(s, false);
            break;
         case 14:
            s->set1 = rnd(NUM_SETS1);
            bind_sets(s, true);
            break;
         case 15 ... 16:
            s->vb_offset = 16 * rnd(8);
            bind_vertex_buffer(s);
            break;
         case 17: {
            const bool second = pipeline_modes[s->pipeline].second_layout;
            s->pipeline = rnd(NUM_PIPELINES);
            vkCmdBindPipeline(s->handle, VK_PIPELINE_BIND_POINT_GRAPHICS,
                              pipelines[s->pipeline]);
            /* The layouts are not compatible for push constants. */
            if (second != pipeline_modes[s->pipeline].second_layout) {
               bind_sets(s, false);
               push_random(s, 0, PUSH_DWORDS);
            }
            break;
         }
         case 18:
            set_viewport(s, SIZE - rnd(3));
            break;
         case 19:
            vkCmdSetCullMode(s->handle, rnd(3));
            break;
         case 20:
            vkCmdSetStencilReference(s->handle, VK_STENCIL_FACE_FRONT_AND_BACK,
                                     rnd(4));
            break;
         case 21: {
            const float c = rnd(3) / 2.0f;
            vkCmdSetBlendConstants(s->handle, (const float[4]){c, 0, c, 1});
            break;
         }
         case 22:
            bind_sets(s, false);
            break;
         case 23:
            /* Draws whose changes only another draw picks up. */
            push_random(s, 0, PUSH_DWORDS);
            break;
         }
      }
      if (rnd(24) == 0) {
         if (s->defer)
            s->little_room = true;
         else
            leave_little_room(s->cmd);
      }
      const uint32_t kind = rnd(64);
      draw(s, kind & 1, kind == 2, kind < 8 ? rnd(3) : 0);
   }
}

static VkCommandBuffer
alloc_cb(VkCommandBufferLevel level)
{
   const VkCommandBufferAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool,
      .level = level,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cb;
   VK_CHECK(vkAllocateCommandBuffers(dev, &info, &cb));
   return cb;
}

static void
begin_primary(VkCommandBuffer cb)
{
   const VkCommandBufferBeginInfo info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cb, &info));
}

static void
submit_and_free(VkCommandBuffer *cbs, unsigned count)
{
   const VkSubmitInfo submit = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = cbs,
   };
   VK_CHECK(vkQueueSubmit(queue, 1, &submit, VK_NULL_HANDLE));
   VK_CHECK(vkQueueWaitIdle(queue));
   vkFreeCommandBuffers(dev, pool, count, cbs);
   VK_CHECK(vkResetCommandPool(dev, pool, 0));
}

static void
record_secondary(struct state *s, unsigned draws)
{
   const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
   const VkCommandBufferInheritanceRenderingInfo rendering = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &format,
      .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   const VkCommandBufferInheritanceInfo inherit = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO,
      .pNext = &rendering,
   };
   const VkCommandBufferBeginInfo begin = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
               VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT,
      .pInheritanceInfo = &inherit,
   };
   state_init(s, alloc_cb(VK_COMMAND_BUFFER_LEVEL_SECONDARY));
   s->defer = true;
   VK_CHECK(vkBeginCommandBuffer(s->handle, &begin));
   s->pipeline = rnd(NUM_PIPELINES);
   bind_all(s);
   random_draws(s, draws);
   VK_CHECK(vkEndCommandBuffer(s->handle));
}

/* The primary whose vkCmdExecuteCommands() is running, and the draw of the
 * secondary that it comes to next. */
static struct state *executing;
static const struct deferred_draw *next_draw;
static const struct vk_device_dispatch_table *driver_commands;
static struct vk_device_dispatch_table hooked_commands;

static void
execute_draw(VkCommandBuffer cb)
{
   const struct deferred_draw *d = next_draw++;
   struct state *s = executing;
   REQUIRE(s && s->handle == cb);
   memcpy(s->push, d->push, sizeof(s->push));
   memcpy(s->dynamic, d->dynamic, sizeof(s->dynamic));
   s->set1 = d->set1;
   s->pipeline = d->pipeline;
   s->vb_offset = d->vb_offset;
   if (d->little_room)
      leave_little_room(s->cmd);
   struct vk_device *device = s->cmd->vk.base.device;
   device->command_dispatch_table = driver_commands;
   draw(s, d->indexed, d->is_indirect, d->first_instance);
   device->command_dispatch_table = &hooked_commands;
}

static VKAPI_ATTR void VKAPI_CALL
execute_CmdDraw(VkCommandBuffer cb, uint32_t vertices, uint32_t instances,
                uint32_t first_vertex, uint32_t first_instance)
{
   execute_draw(cb);
}

static VKAPI_ATTR void VKAPI_CALL
execute_CmdDrawIndexed(VkCommandBuffer cb, uint32_t indices,
                       uint32_t instances, uint32_t first_index,
                       int32_t vertex_offset, uint32_t first_instance)
{
   execute_draw(cb);
}

static VKAPI_ATTR void VKAPI_CALL
execute_CmdDrawIndirect(VkCommandBuffer cb, VkBuffer buffer,
                        VkDeviceSize offset, uint32_t draws, uint32_t stride)
{
   execute_draw(cb);
}

/* Execute the secondary, with a look at each of its draws. */
static void
execute(struct state *s, struct state *secondary)
{
   struct vk_device *device = s->cmd->vk.base.device;
   driver_commands = device->command_dispatch_table;
   hooked_commands = *driver_commands;
   hooked_commands.CmdDraw = execute_CmdDraw;
   hooked_commands.CmdDrawIndexed = execute_CmdDrawIndexed;
   hooked_commands.CmdDrawIndirect = execute_CmdDrawIndirect;

   const unsigned draws = s->draws;
   executing = s;
   next_draw = util_dynarray_begin(&secondary->deferred);
   device->command_dispatch_table = &hooked_commands;
   vkCmdExecuteCommands(s->handle, 1, &secondary->handle);
   device->command_dispatch_table = driver_commands;
   executing = NULL;
   REQUIRE(s->draws - draws ==
           util_dynarray_num_elements(&secondary->deferred,
                                      struct deferred_draw));
   state_finish(secondary);
}

static void
test_random(unsigned seed)
{
   rng = 0x9e3779b9u * (seed + 1);
   VkCommandBuffer cbs[2] = {alloc_cb(VK_COMMAND_BUFFER_LEVEL_PRIMARY)};
   begin_primary(cbs[0]);
   struct state s;
   state_init(&s, cbs[0]);
   s.pipeline = rnd(NUM_PIPELINES);

   begin_rendering(cbs[0], 0);
   bind_all(&s);
   random_draws(&s, 300);
   vkCmdEndRendering(cbs[0]);

   /* All state stays bound across the pass boundary. */
   if (seed & 1) {
      vkCmdBindPipeline(cbs[0], VK_PIPELINE_BIND_POINT_COMPUTE,
                        compute_pipeline);
      vkCmdDispatch(cbs[0], 1, 1, 1);
   }
   begin_rendering(cbs[0], 0);
   random_draws(&s, 200);
   vkCmdEndRendering(cbs[0]);

   /* None does after vkCmdExecuteCommands(). */
   struct state secondary;
   record_secondary(&secondary, 200);
   cbs[1] = secondary.handle;
   begin_rendering(cbs[0],
                   VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT);
   execute(&s, &secondary);
   vkCmdEndRendering(cbs[0]);
   begin_rendering(cbs[0], 0);
   bind_all(&s);
   random_draws(&s, 200);
   vkCmdEndRendering(cbs[0]);

   printf("seed %u: %u draws, %u cached, %u selected descriptors copied\n",
          seed, s.draws, s.fast_draws, s.table_reads);
   state_finish(&s);
   VK_CHECK(vkEndCommandBuffer(cbs[0]));
   submit_and_free(cbs, 2);
}

struct counts {
   /* The constant program of the vertex shader loads from the root. */
   bool cprog_root;
   unsigned full_draws;
   uint64_t root_uploads, root_bytes;
};

/* A command buffer of draws that differ in push constants only, from
 * push constant `first` on. */
static struct counts
count_push_draws(unsigned pipeline, unsigned first, unsigned draws)
{
   VkCommandBuffer cb = alloc_cb(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   begin_primary(cb);
   struct state s;
   state_init(&s, cb);
   s.pipeline = pipeline;
   begin_rendering(cb, 0);
   bind_all(&s);
   for (unsigned i = 0; i < draws; ++i) {
      uint32_t value[2] = {i, ~i};
      if (first <= TABLE_PUSH && TABLE_PUSH < first + 2)
         value[TABLE_PUSH - first] = i % TABLE_SIZE;
      push_range(&s, first, 2, value);
      draw(&s, true, false, 0);
   }
   vkCmdEndRendering(cb);
   const struct agx_shader_info *vs =
      &hk_bound_hw_vs(&s.cmd->state.gfx)->b.info;
   const struct counts c = {
      .cprog_root = vs->has_preamble && vs->agx3_preamble_uses_root_uniform,
      .full_draws = s.draws - s.fast_draws,
      .root_uploads = s.cmd->state.upload_stats.root_uploads,
      .root_bytes = s.cmd->state.upload_stats.root_bytes,
   };
   state_finish(&s);
   VK_CHECK(vkEndCommandBuffer(cb));
   submit_and_free(&cb, 1);
   return c;
}

/* An indirect draw with nothing changed may be the first draw of a chunk of the
 * control stream. The driver then emits a bind tail without the vertex state,
 * and the vertex state alone for the next draw that changes it. */
static void
test_indirect_between(void)
{
   VkCommandBuffer cb = alloc_cb(VK_COMMAND_BUFFER_LEVEL_PRIMARY);
   begin_primary(cb);
   struct state s;
   state_init(&s, cb);
   s.pipeline = 12;
   begin_rendering(cb, 0);
   bind_all(&s);
   for (unsigned i = 0; i < 2048; ++i) {
      const bool is_indirect = i % 2 != 0;
      if (!is_indirect) {
         const uint32_t value[2] = {i, ~i};
         push_range(&s, 6, 2, value);
      }
      draw(&s, true, is_indirect, 0);
   }
   vkCmdEndRendering(cb);
   state_finish(&s);
   VK_CHECK(vkEndCommandBuffer(cb));
   submit_and_free(&cb, 1);
}

static unsigned
test_counts(void)
{
   /* A full draw now and then is fine: the first ones, and one for each
    * upload or program buffer that fills up. */
   const unsigned draws = 1024, few = draws / 16;
   static const struct {
      const char *name;
      unsigned pipeline, first;
      bool uploads_root, cprog_may;
   } cases[] = {
      {"push constants of the vertex shader", 11, 0, false},
      {"push constants of both shaders, vertex shader's change", 12, 0, false},
      {"push constants of both shaders, fragment shader's change", 12, 6, false},
      {"push constants of a fragment shader with a dynamic buffer", 15, 5},
      {"push constants of a fragment shader with descriptors", 16, 6},
      {"push constants of a fragment shader with a discard", 17, 6},
      {"push constants the fragment shader indexes", 14, 6, true},
      {"push constants of a vertex shader with a dynamic buffer", 2, 0, true},
      {"push constants of a vertex shader that one selects a buffer for", 18, 2,
       .cprog_may = true},
      {"push constant that selects a buffer of the vertex shader", 21, 3,
       .cprog_may = true},
   };
   unsigned failures = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const struct counts c =
         count_push_draws(cases[i].pipeline, cases[i].first, draws);
      const bool uploads_root = cases[i].uploads_root ||
                                (cases[i].cprog_may && c.cprog_root);
      const bool ok = c.full_draws <= few &&
                      (uploads_root || c.root_uploads <= few);
      printf("%s: %s: %u draws, %u not cached, %" PRIu64
             " root uploads, %" PRIu64 " bytes\n",
             ok ? "PASS" : "FAIL", cases[i].name, draws, c.full_draws,
             c.root_uploads, c.root_bytes);
      failures += !ok;
   }
   return failures;
}

static VkDeviceMemory
alloc_memory(VkMemoryRequirements reqs, bool map, bool address, void **out)
{
   uint32_t type = UINT32_MAX;
   const VkMemoryPropertyFlags want =
      map ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
          : 0;
   for (uint32_t i = 0; i < memory_props.memoryTypeCount; ++i) {
      if ((reqs.memoryTypeBits & (1u << i)) &&
          (memory_props.memoryTypes[i].propertyFlags & want) == want) {
         type = i;
         break;
      }
   }
   REQUIRE(type != UINT32_MAX);
   const VkMemoryAllocateFlagsInfo flags = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   const VkMemoryAllocateInfo info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = address ? &flags : NULL,
      .allocationSize = reqs.size,
      .memoryTypeIndex = type,
   };
   VkDeviceMemory memory;
   VK_CHECK(vkAllocateMemory(dev, &info, NULL, &memory));
   if (map)
      VK_CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, out));
   return memory;
}

static VkBuffer
create_buffer(VkDeviceSize size, VkBufferUsageFlags usage, uint64_t *va,
              void **map)
{
   const VkBufferCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
   };
   VkBuffer buffer;
   VK_CHECK(vkCreateBuffer(dev, &info, NULL, &buffer));
   VkMemoryRequirements reqs;
   vkGetBufferMemoryRequirements(dev, buffer, &reqs);
   void *cpu;
   VkDeviceMemory memory = alloc_memory(reqs, true, true, &cpu);
   VK_CHECK(vkBindBufferMemory(dev, buffer, memory, 0));
   memset(cpu, 0, size);
   if (map)
      *map = cpu;
   const VkBufferDeviceAddressInfo address = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
      .buffer = buffer,
   };
   if (va)
      *va = vkGetBufferDeviceAddress(dev, &address);
   return buffer;
}

static VkImageView
create_attachment(VkFormat format, VkImageUsageFlags usage,
                  VkImageAspectFlags aspect)
{
   const VkImageCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {SIZE, SIZE, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .usage = usage,
   };
   VkImage image;
   VK_CHECK(vkCreateImage(dev, &info, NULL, &image));
   VkMemoryRequirements reqs;
   vkGetImageMemoryRequirements(dev, image, &reqs);
   VK_CHECK(vkBindImageMemory(dev, image,
                              alloc_memory(reqs, false, false, NULL), 0));
   const VkImageViewCreateInfo view_info = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = image,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = format,
      .subresourceRange = {aspect, 0, 1, 0, 1},
   };
   VkImageView view;
   VK_CHECK(vkCreateImageView(dev, &view_info, NULL, &view));
   return view;
}

static VkShaderModule
create_module(const uint32_t *code, size_t size)
{
   const VkShaderModuleCreateInfo info = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = size,
      .pCode = code,
   };
   VkShaderModule module;
   VK_CHECK(vkCreateShaderModule(dev, &info, NULL, &module));
   return module;
}

static void
create_pipelines(void)
{
   const VkShaderModule vert = create_module(hk_fast_draw_root_vert,
                                             sizeof(hk_fast_draw_root_vert));
   const VkShaderModule frag = create_module(hk_fast_draw_root_frag,
                                             sizeof(hk_fast_draw_root_frag));
   for (unsigned i = 0; i < NUM_PIPELINES; ++i) {
      const VkSpecializationMapEntry entry = {0, 0, sizeof(int)};
      const VkSpecializationInfo spec[2] = {
         {1, &entry, sizeof(int), &pipeline_modes[i].vs},
         {1, &entry, sizeof(int), &pipeline_modes[i].fs},
      };
      /* The driver only copies a descriptor whose index it clamps to the
       * binding, as robust buffer access asks for. */
      const VkPipelineRobustnessCreateInfoEXT robust = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_ROBUSTNESS_CREATE_INFO_EXT,
         .uniformBuffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT,
      };
      const VkPipelineShaderStageCreateInfo stages[2] = {
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .pNext = pipeline_modes[i].vs >= 4 ? &robust : NULL,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = vert,
            .pName = "main",
            .pSpecializationInfo = &spec[0],
         },
         {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
            .module = frag,
            .pName = "main",
            .pSpecializationInfo = &spec[1],
         },
      };
      const VkVertexInputBindingDescription binding = {
         0, 16, VK_VERTEX_INPUT_RATE_VERTEX};
      const VkVertexInputAttributeDescription attribute = {
         0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
      const VkPipelineVertexInputStateCreateInfo vi = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
         .vertexBindingDescriptionCount = 1,
         .pVertexBindingDescriptions = &binding,
         .vertexAttributeDescriptionCount = 1,
         .pVertexAttributeDescriptions = &attribute,
      };
      const VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      const VkPipelineViewportStateCreateInfo vp = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1,
         .scissorCount = 1,
      };
      const VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL,
         .lineWidth = 1.0f,
      };
      const VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      const VkStencilOpState stencil = {
         .passOp = VK_STENCIL_OP_REPLACE,
         .compareOp = VK_COMPARE_OP_ALWAYS,
         .compareMask = 0xff,
         .writeMask = 0xff,
      };
      const VkPipelineDepthStencilStateCreateInfo ds = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
         .depthTestEnable = true,
         .depthWriteEnable = true,
         .depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL,
         .stencilTestEnable = true,
         .front = stencil,
         .back = stencil,
      };
      const VkPipelineColorBlendAttachmentState attachment = {
         .blendEnable = pipeline_modes[i].blend_constant,
         .srcColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_COLOR,
         .dstColorBlendFactor = VK_BLEND_FACTOR_ONE,
         .srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE,
         .dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO,
         .colorWriteMask = 0xf,
      };
      const VkPipelineColorBlendStateCreateInfo cb = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1,
         .pAttachments = &attachment,
      };
      const VkDynamicState dynamic[] = {
         VK_DYNAMIC_STATE_VIEWPORT,          VK_DYNAMIC_STATE_SCISSOR,
         VK_DYNAMIC_STATE_CULL_MODE,         VK_DYNAMIC_STATE_STENCIL_REFERENCE,
         VK_DYNAMIC_STATE_BLEND_CONSTANTS,
      };
      const VkPipelineDynamicStateCreateInfo dyn = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
         .dynamicStateCount = ARRAY_SIZE(dynamic),
         .pDynamicStates = dynamic,
      };
      const VkFormat format = VK_FORMAT_R8G8B8A8_UNORM;
      const VkPipelineRenderingCreateInfo rendering = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1,
         .pColorAttachmentFormats = &format,
         .depthAttachmentFormat = VK_FORMAT_D32_SFLOAT_S8_UINT,
      };
      const VkGraphicsPipelineCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &rendering,
         .stageCount = 2,
         .pStages = stages,
         .pVertexInputState = &vi,
         .pInputAssemblyState = &ia,
         .pViewportState = &vp,
         .pRasterizationState = &rs,
         .pMultisampleState = &ms,
         .pDepthStencilState = &ds,
         .pColorBlendState = &cb,
         .pDynamicState = &dyn,
         .layout = layouts[pipeline_modes[i].second_layout],
      };
      VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &info, NULL,
                                         &pipelines[i]));
   }

   /* void main() {} with a local size of 1. */
   static const uint32_t empty_comp[] = {
      0x07230203, 0x00010000, 0, 5, 0,
      0x00020011, 1,                         /* Capability Shader */
      0x0003000e, 0, 1,                      /* Logical GLSL450 */
      0x0005000f, 5, 3, 0x6e69616d, 0,       /* GLCompute %3 "main" */
      0x00060010, 3, 17, 1, 1, 1,            /* LocalSize 1 1 1 */
      0x00020013, 1, 0x00030021, 2, 1,       /* void, void() */
      0x00050036, 1, 3, 0, 2, 0x000200f8, 4, /* function, label */
      0x000100fd, 0x00010038,                /* return, end */
   };
   const VkComputePipelineCreateInfo compute = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = create_module(empty_comp, sizeof(empty_comp)),
         .pName = "main",
      },
      .layout = layouts[0],
   };
   VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &compute, NULL,
                                     &compute_pipeline));
}

static void
create_descriptors(void)
{
   const VkDescriptorSetLayoutBinding bindings0[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL},
   };
   const VkDescriptorSetLayoutBinding bindings1[] = {
      {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_ALL},
      {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, TABLE_SIZE, VK_SHADER_STAGE_ALL},
   };
   const VkDescriptorBindingFlags flags1[] = {
      0, VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT};
   const VkDescriptorSetLayoutBindingFlagsCreateInfo flags1_info = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
      .bindingCount = 2,
      .pBindingFlags = flags1,
   };
   const VkDescriptorSetLayoutCreateInfo infos[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings0,
      },
      {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = &flags1_info,
         .bindingCount = 2,
         .pBindings = bindings1,
      },
   };
   VkDescriptorSetLayout set_layouts[2];
   for (unsigned i = 0; i < 2; ++i)
      VK_CHECK(vkCreateDescriptorSetLayout(dev, &infos[i], NULL,
                                           &set_layouts[i]));

   for (unsigned i = 0; i < 2; ++i) {
      const VkPushConstantRange range = {
         VK_SHADER_STAGE_ALL, 0,
         sizeof(uint32_t) * PUSH_DWORDS + (i ? 64 : 0)};
      const VkPipelineLayoutCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 2,
         .pSetLayouts = set_layouts,
         .pushConstantRangeCount = 1,
         .pPushConstantRanges = &range,
      };
      VK_CHECK(vkCreatePipelineLayout(dev, &info, NULL, &layouts[i]));
   }

   const VkDescriptorPoolSize sizes[] = {
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 2},
      {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, NUM_SETS1 * (1 + TABLE_SIZE)},
   };
   const VkDescriptorPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1 + NUM_SETS1,
      .poolSizeCount = ARRAY_SIZE(sizes),
      .pPoolSizes = sizes,
   };
   VkDescriptorPool descriptor_pool;
   VK_CHECK(vkCreateDescriptorPool(dev, &pool_info, NULL, &descriptor_pool));
   const VkDescriptorSetLayout all[] = {set_layouts[0], set_layouts[1],
                                        set_layouts[1]};
   const uint32_t counts[1 + NUM_SETS1] = {0, table_sizes[0], table_sizes[1]};
   const VkDescriptorSetVariableDescriptorCountAllocateInfo variable = {
      .sType =
         VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
      .descriptorSetCount = 1 + NUM_SETS1,
      .pDescriptorCounts = counts,
   };
   const VkDescriptorSetAllocateInfo alloc = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .pNext = &variable,
      .descriptorPool = descriptor_pool,
      .descriptorSetCount = 1 + NUM_SETS1,
      .pSetLayouts = all,
   };
   VkDescriptorSet sets[1 + NUM_SETS1];
   VK_CHECK(vkAllocateDescriptorSets(dev, &alloc, sets));
   set0 = sets[0];
   for (unsigned i = 0; i < NUM_SETS1; ++i)
      sets1[i] = sets[1 + i];

   for (unsigned i = 0; i < 2 + NUM_SETS1; ++i) {
      const bool dynamic = i < 2;
      const VkDescriptorBufferInfo buffer = {
         ubo,
         dynamic ? i * UBO_SLOTS * UBO_STRIDE
                 : (2 * UBO_SLOTS + i) * UBO_STRIDE,
         64,
      };
      const VkWriteDescriptorSet write = {
         .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
         .dstSet = dynamic ? set0 : sets1[i - 2],
         .dstBinding = dynamic ? i : 0,
         .descriptorCount = 1,
         .descriptorType = dynamic ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
                                   : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
         .pBufferInfo = &buffer,
      };
      vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
   }
   for (unsigned i = 0; i < NUM_SETS1; ++i) {
      for (unsigned j = 0; j < table_sizes[i]; ++j) {
         const VkDescriptorBufferInfo buffer = {ubo, table_va(i, j) - ubo_va,
                                                16};
         const VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = sets1[i],
            .dstBinding = 1,
            .dstArrayElement = j,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .pBufferInfo = &buffer,
         };
         vkUpdateDescriptorSets(dev, 1, &write, 0, NULL);
      }
   }
}

int
main(int argc, char **argv)
{
   const unsigned first_seed = argc > 1 ? atoi(argv[1]) : 0;
   const unsigned seeds = argc > 2 ? atoi(argv[2]) : 40;

   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));
   uint32_t count = 1;
   VkPhysicalDevice physical;
   const VkResult result =
      vkEnumeratePhysicalDevices(instance, &count, &physical);
   REQUIRE((result == VK_SUCCESS || result == VK_INCOMPLETE) && count == 1);
   vkGetPhysicalDeviceMemoryProperties(physical, &memory_props);
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(physical, &props);
   printf("%s\n", props.deviceName);

   VkPhysicalDevicePipelineRobustnessFeaturesEXT robustness = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT,
      .pipelineRobustness = true,
   };
   VkPhysicalDeviceVulkan13Features features13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &robustness,
      .dynamicRendering = true,
      .synchronization2 = true,
   };
   const VkPhysicalDeviceVulkan12Features features12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &features13,
      .bufferDeviceAddress = true,
      .descriptorBindingVariableDescriptorCount = true,
   };
   const VkPhysicalDeviceFeatures features = {
      .shaderUniformBufferArrayDynamicIndexing = true,
   };
   const float priority = 1;
   const VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };
   const char *extensions[] = {VK_EXT_PIPELINE_ROBUSTNESS_EXTENSION_NAME};
   const VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &features12,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ARRAY_SIZE(extensions),
      .ppEnabledExtensionNames = extensions,
      .pEnabledFeatures = &features,
   };
   VK_CHECK(vkCreateDevice(physical, &dci, NULL, &dev));
   vkGetDeviceQueue(dev, 0, 0, &queue);
   /* Count uploads (hk_upload_stat()). */
   hk_device_from_handle(dev)->dev.debug |= AGX_DBG_PERF;

   ubo = create_buffer((UBO_TABLES + NUM_SETS1 * TABLE_SIZE) * UBO_STRIDE,
                       VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &ubo_va, NULL);
   vbo = create_buffer(4096, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &vbo_va, NULL);
   ibo = create_buffer(4096, VK_BUFFER_USAGE_INDEX_BUFFER_BIT, NULL, NULL);
   void *map;
   indirect =
      create_buffer(64, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, NULL, &map);
   memcpy(map, (const uint32_t[4]){3, 1, 0, 0}, 16);
   color_view = create_attachment(VK_FORMAT_R8G8B8A8_UNORM,
                                  VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
                                  VK_IMAGE_ASPECT_COLOR_BIT);
   depth_view = create_attachment(VK_FORMAT_D32_SFLOAT_S8_UINT,
                                  VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                                  VK_IMAGE_ASPECT_DEPTH_BIT);
   create_descriptors();
   create_pipelines();

   const VkCommandPoolCreateInfo pool_info = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
   };
   VK_CHECK(vkCreateCommandPool(dev, &pool_info, NULL, &pool));

   for (unsigned i = 0; i < seeds; ++i)
      test_random(first_seed + i);
   test_indirect_between();
   return test_counts() ? 1 : 0;
}
