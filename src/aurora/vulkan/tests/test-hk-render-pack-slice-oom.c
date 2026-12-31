/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify that hk_render_pack_runs() falls back to the original command buffers
 * without modifying stream links when building a prefix, middle, inter-run
 * suffix, or trailing suffix slice fails to grow slice->sync_pass_records,
 * and where the members' timestamps land: a stamp that overflows the
 * packet's stamp slots is carried only on chips that complete a barrier-only
 * compute command, and a lone stamp always takes the packet's slot. A barrier
 * that chains to one of an earlier member ends a run only if the packed render
 * could lose a wait.
 */

#undef NDEBUG
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "aurora/lib/agx_vdm_barrier_core.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "aurora/lib/agx_vdm_stream_terminate_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_draw_coverage.h"
#include "hk_queue.h"
#include "hk_render_pack.h"
#include "util/ralloc.h"

void *__real_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                           unsigned growbytes);
void *__wrap_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                           unsigned growbytes);
void __wrap_util_flush_inval_range_no_fence(const void *start, size_t size);
void __wrap_util_post_flush_fence(void);

static struct hk_queue *active_queue;
static bool fail_slice_record_grow;
static unsigned slice_grow_failures;
static const void *last_flush_ptr;
static size_t last_flush_size;
static unsigned flush_bar_hits;
static const void *watch_flush_ptr;

void *
__wrap_util_dynarray_grow_bytes_slow(struct util_dynarray *buf,
                                     unsigned growbytes)
{
   if (fail_slice_record_grow && active_queue && active_queue->rpack.slices) {
      for (unsigned i = 0; i < active_queue->rpack.slices_cap; ++i) {
         if (buf == &active_queue->rpack.slices[i].sync_pass_records) {
            slice_grow_failures++;
            return NULL;
         }
      }
   }
   return __real_util_dynarray_grow_bytes_slow(buf, growbytes);
}

void
__wrap_util_flush_inval_range_no_fence(const void *start, size_t size)
{
   last_flush_ptr = start;
   last_flush_size = size;
   if (watch_flush_ptr && start == watch_flush_ptr && size == sizeof(uint32_t))
      flush_bar_hits++;
}

void
__wrap_util_post_flush_fence(void)
{
}

static void *test_ctx;
static uint64_t next_addr = UINT64_C(0x1001000000);
static struct hk_image_view *fake_views[4];
static uint8_t fake_images[4][64];
static const uint64_t bg_usc = UINT64_C(0x1000040);
static const uint64_t eot_usc = UINT64_C(0x1000080);

static void *
talloc(size_t size)
{
   void *p = rzalloc_size(test_ctx, size);
   assert(p);
   return p;
}

static void
set_att(struct hk_render_pack_att *a, unsigned idx)
{
   a->iview = fake_views[idx];
   a->image = (const struct vk_image *)fake_images[idx];
   a->load_op = VK_ATTACHMENT_LOAD_OP_LOAD;
   a->store_op = VK_ATTACHMENT_STORE_OP_STORE;
   a->layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
   a->resolve_mode = VK_RESOLVE_MODE_NONE;
   a->samples = 1;
}

static void
init_pass(struct hk_render_pack_pass *p)
{
   memset(p, 0, sizeof(*p));
   for (unsigned i = 0; i < 3; ++i)
      set_att(&p->att[i], i);
   set_att(&p->att[HK_RENDER_PACK_DEPTH], 3);
   p->att[HK_RENDER_PACK_DEPTH].layout =
      VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
   p->area = (VkRect2D){.extent = {3024, 1964}};
   p->layer_count = 1;
   p->color_count = 3;
   p->layout_proof = true;
}

static struct hk_cs *
add_vdm(struct hk_cmd_buffer *cb, enum agx_chip chip, unsigned draws,
        uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH], bool set_term)
{
   struct hk_cs *cs = talloc(sizeof(*cs));
   cs->cmd = cb;
   cs->type = HK_CS_VDM;
   cs->stats.cmds = draws;
   cs->stats.calls = draws;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 24;
   cs->tib.tile_size = 32 * 32;
   cs->cr.width = 3024;
   cs->cr.height = 1964;
   cs->cr.layers = 1;
   cs->cr.depth.buffer = UINT64_C(0x3000000);
   cs->cr.bg.main.usc = cs->cr.bg.partial.usc = bg_usc;
   cs->cr.eot.main.usc = cs->cr.eot.partial.usc = eot_usc;
   cs->area_x1 = 3024;
   cs->area_y1 = 1964;
   cs->tile_resources.stage = 1;

   uint8_t *bytes = talloc(64 + HK_CS_SPACE_PADDING);
   size_t t_len = 0;
   if (agx_chip_is_agx2(chip)) {
      uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
      agx_vdm_terminate(term);
      memcpy(bytes + 60, term, sizeof(term));
      t_len = sizeof(term);
   } else {
      struct agx_vdm_stream_terminate_core t;
      assert(agx_vdm_stream_terminate_core_pack(chip, &t));
      memcpy(bytes + 60, t.bytes, t.length);
      t_len = t.length;
   }
   cs->start = bytes;
   cs->current = bytes + 60 + t_len;
   cs->end = bytes + 64 + HK_CS_SPACE_PADDING;
   cs->addr = next_addr;
   next_addr += 0x10000;

   cs->sync.kind = HK_SYNC_GFX;
   cs->sync.seq = list_length(&cb->control_streams) + 1;
   list_addtail(&cs->node, &cb->control_streams);
   cb->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = cs;
   cb->sync.last_any[HK_SYNC_VDM] = cs;

   if (set_term) {
      cb->render_pack.terminate = bytes + 60;
      cb->render_pack.linked = 0;
      if (saved_term)
         memcpy(saved_term, bytes + 60, AGX_VDM_STREAM_LINK_CORE_LENGTH);
   }
   return cs;
}

static struct hk_cmd_buffer *
new_cb(struct hk_device *dev)
{
   struct hk_cmd_buffer *cb = talloc(sizeof(*cb));
   cb->vk.base.device = &dev->vk;
   cb->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cb->control_streams);
   list_inithead(&cb->vdm_allocations);
   list_inithead(&cb->uploader.main.bos);
   util_dynarray_init(&cb->sync_pass_records, test_ctx);
   return cb;
}

static struct hk_cmd_buffer *
make_single_split(struct hk_device *dev, unsigned draws,
                  uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH])
{
   struct hk_cmd_buffer *cb = new_cb(dev);
   add_vdm(cb, dev->dev.chip, draws, saved_term, true);
   cb->render_pack.head = true;
   cb->render_pack.tail = true;
   cb->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   cb->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb->render_pack.head_pass);
   init_pass(&cb->render_pack.tail_pass);
   return cb;
}

static void
add_pass_record(struct hk_cmd_buffer *cb, struct hk_cs *cs)
{
   struct hk_sync_pass_record rec = {
      .first = cs,
      .last = cs,
   };
   util_dynarray_append(&cb->sync_pass_records, rec);
}

static void
cleanup_queue_rpack_dev(struct hk_device *dev, struct hk_queue *q)
{
   if (dev && q->rpack.table_bo) {
      agx_bo_unreference(&dev->dev, q->rpack.table_bo);
      q->rpack.table_bo = NULL;
   }
   hk_queue_rpack_free_packets(q);
   util_dynarray_fini(&q->rpack.commands);
   util_dynarray_fini(&q->rpack.runs);
   util_dynarray_fini(&q->rpack.targets);
   util_dynarray_fini(&q->rpack.slice_cs);
   util_dynarray_fini(&q->rpack.aux_cs);
   util_dynarray_fini(&q->rpack.table_rebases);
   memset(&q->rpack, 0, sizeof(q->rpack));
}

static void
cleanup_queue_rpack(struct hk_queue *q)
{
   cleanup_queue_rpack_dev(NULL, q);
}

static void
init_dev(struct hk_device *dev, enum agx_chip chip)
{
   memset(dev, 0, sizeof(*dev));
   dev->dev.chip = chip;
}

static void
test_prefix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = new_cb(dev);
   struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 3, NULL, false);
   add_vdm(cb0, dev->dev.chip, 4, term0, true);
   add_pass_record(cb0, v_pref);
   cb0->render_pack.tail = true;
   cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb0->render_pack.tail_pass);

   struct hk_cmd_buffer *cb1 = make_single_split(dev, 5, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   /* OOM on fresh prefix slice -> fallback with zero stream links modified. */
   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);

   /* Positive control: packing succeeds when slice growth succeeds. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);
   assert(cb0->render_pack.linked != 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) != 0);
   cleanup_queue_rpack(&q);

   /* Fallback when cb0 was previously linked restores terminate cleanly. */
   struct hk_queue q2 = {0};
   active_queue = &q2;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q2, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   struct agx_vdm_stream_terminate_core term_check;
   assert(agx_vdm_stream_terminate_core_pack(dev->dev.chip, &term_check));
   assert(memcmp(cb0->render_pack.terminate, term_check.bytes,
                 term_check.length) == 0);
   cleanup_queue_rpack(&q2);
   active_queue = NULL;
}

static void
test_middle_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   uint8_t term_mid[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb_mid = new_cb(dev);
   add_vdm(cb_mid, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_mid = add_vdm(cb_mid, dev->dev.chip, 2, NULL, false);
   add_vdm(cb_mid, dev->dev.chip, 5, term_mid, true); /* tail */
   add_pass_record(cb_mid, v_mid);
   cb_mid->render_pack.head = true;
   cb_mid->render_pack.tail = true;
   cb_mid->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   cb_mid->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb_mid->render_pack.head_pass);
   init_pass(&cb_mid->render_pack.tail_pass);

   struct hk_cmd_buffer *cb2 = make_single_split(dev, 6, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb_mid->vk, &cb2->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 3,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(cb_mid->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);
   assert(memcmp(cb_mid->render_pack.terminate, term_mid, sizeof(term_mid)) == 0);

   /* Positive control: packs into [pktA, mid_slice, pktB]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 3);
   assert(cb0->render_pack.linked != 0);
   assert(cb_mid->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

static void
test_inter_run_suffix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   uint8_t term2[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb1 = new_cb(dev);
   add_vdm(cb1, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_suf = add_vdm(cb1, dev->dev.chip, 2, NULL, false);
   add_pass_record(cb1, v_suf);
   cb1->render_pack.head = true;
   cb1->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb1->render_pack.head_pass);

   struct hk_cmd_buffer *cb2 = make_single_split(dev, 5, term2);
   struct hk_cmd_buffer *cb3 = make_single_split(dev, 6, NULL);
   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk, &cb2->vk, &cb3->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 4,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(cb2->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);
   assert(memcmp(cb2->render_pack.terminate, term2, sizeof(term2)) == 0);

   /* Positive control: packs into [pktA, suffix_slice, pktB]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 3);
   assert(cb0->render_pack.linked != 0);
   assert(cb2->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

static void
test_trailing_suffix_slice_oom(struct hk_device *dev)
{
   uint8_t term0[AGX_VDM_STREAM_LINK_CORE_LENGTH];
   struct hk_cmd_buffer *cb0 = make_single_split(dev, 3, term0);

   struct hk_cmd_buffer *cb1 = new_cb(dev);
   add_vdm(cb1, dev->dev.chip, 4, NULL, false); /* head */
   struct hk_cs *v_suf = add_vdm(cb1, dev->dev.chip, 2, NULL, false);
   add_pass_record(cb1, v_suf);
   cb1->render_pack.head = true;
   cb1->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb1->render_pack.head_pass);

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   struct hk_queue q = {0};
   active_queue = &q;
   slice_grow_failures = 0;
   fail_slice_record_grow = true;
   assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
   fail_slice_record_grow = false;
   assert(slice_grow_failures == 1);
   assert(cb0->render_pack.linked == 0);
   assert(memcmp(cb0->render_pack.terminate, term0, sizeof(term0)) == 0);

   /* Positive control: packs into [pkt, suffix_slice]. */
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);
   assert(cb0->render_pack.linked != 0);
   cleanup_queue_rpack(&q);
   active_queue = NULL;
}

/* Where two packable command buffers' fragment-end stamps land when they are
 * submitted together: bit 0 is cb0's stamp (offset 0), bit 1 cb1's
 * (offset 8). */
struct stamp_landing {
   bool packed;
   unsigned packets;
   unsigned carriers;    /* compute commands on queue->ts_carrier_bo */
   unsigned carried;     /* their stamps */
   unsigned on_render;   /* the packet render's stamps */
   bool cb0_linked;
};

static struct stamp_landing
pack_stamped_pair(struct hk_device *dev, bool stamp0, bool stamp1,
                  bool have_carrier)
{
   struct hk_cmd_buffer *cb[2] = {
      make_single_split(dev, 3, NULL),
      make_single_split(dev, 4, NULL),
   };
   const bool stamp[2] = {stamp0, stamp1};
   for (unsigned i = 0; i < 2; ++i) {
      struct hk_cs *v =
         list_last_entry(&cb[i]->control_streams, struct hk_cs, node);
      if (stamp[i])
         v->timestamp.end = (struct agx_timestamp_req){
            .addr = UINT64_C(0x5000000) + 8 * i, .handle = 7,
            .offset_B = 8 * i};
   }

   struct vk_command_buffer *cbs[] = {&cb[0]->vk, &cb[1]->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   /* A carrier that is already set up, so the queue maps nothing. Without
    * one, a carrier the planner did not count would dereference NULL. */
   static uint8_t carrier_map[4096];
   static struct agx_va carrier_va = {.addr = UINT64_C(0x6000000),
                                      .size_B = sizeof(carrier_map)};
   static struct agx_bo carrier = {
      .size = sizeof(carrier_map),
      .va = &carrier_va,
      ._map = carrier_map,
   };
   struct hk_queue q = {0};
   q.ts_carrier_bo = have_carrier ? &carrier : NULL;
   active_queue = &q;

   const uint64_t features = dev->dev.params.features;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
   struct stamp_landing l = {
      .packed = hk_render_pack_runs(dev, &q, &submit, &eff),
   };
   dev->dev.params.features = features;

   if (l.packed) {
      for (unsigned i = 0; i < eff.command_buffer_count; ++i) {
         struct hk_cmd_buffer *cmd =
            container_of(eff.command_buffers[i], struct hk_cmd_buffer, vk);
         if (cmd != cb[0] && cmd != cb[1])
            l.packets++;
         list_for_each_entry(struct hk_cs, cs, &cmd->control_streams, node) {
            if (cs->type == HK_CS_CDM && cs->addr == carrier_va.addr) {
               assert((size_t)((uint8_t *)cs->current - (uint8_t *)cs->start) ==
                      hk_ts_carrier_stream_len(dev->dev.chip));
               l.carriers++;
            }
            if (!cs->timestamp.end.handle)
               continue;
            const unsigned bit = 1u << (cs->timestamp.end.offset_B / 8);
            if (cs->type == HK_CS_CDM && cs->addr == carrier_va.addr) {
               assert(!(l.carried & bit));
               l.carried |= bit;
            } else if (cs->type == HK_CS_VDM) {
               assert(!(l.on_render & bit));
               l.on_render |= bit;
            }
         }
      }
   }
   l.cb0_linked = cb[0]->render_pack.linked != 0;
   cleanup_queue_rpack(&q);
   active_queue = NULL;
   return l;
}

/* Both command buffers end their render with a fragment-end stamp. The
 * packet has one fragment-end slot, so the second stamp overflows onto
 * queue->ts_carrier_bo (barrier-only on AGX_RECORD_CDM_BARRIER_ONLY_COMMAND
 * chips, 1-thread dummy launch on G16G). Elsewhere (G15S) the run stops
 * at the second command buffer, which keeps its own render and stamp. */
static void
test_overflow_stamp_carrier(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, true, true, true);
   if (hk_ts_carrier_supported(dev->dev.chip)) {
      assert(l.packed && l.packets == 1 && l.cb0_linked);
      assert(l.on_render == 1u && l.carried == 2u && l.carriers == 1);
   } else {
      assert(!l.cb0_linked && l.carriers == 0 && l.carried == 0);
   }
}

/* Only the first command buffer has a stamp: it takes the packet's slot on
 * every chip, with no carrier. The packet render starts as a copy of the
 * first member's stream (hk_render_pack_init()); had it kept that member's
 * stamp, adding the member would find the slot taken and also emit the stamp
 * as an overflow carrier the planner never counted: the barrier-only command
 * on G15S/G16G, and a NULL queue->ts_carrier_bo where nothing set one up. */
static void
test_first_member_stamp_has_slot(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, true, false, false);
   assert(l.packed && l.packets == 1 && l.cb0_linked);
   assert(l.on_render == 1u && l.carried == 0 && l.carriers == 0);
}

/* Only the second one has a stamp: it takes the slot, with no carrier. */
static void
test_last_member_stamp_has_slot(struct hk_device *dev)
{
   const struct stamp_landing l = pack_stamped_pair(dev, false, true, false);
   assert(l.packed && l.packets == 1 && l.cb0_linked);
   assert(l.on_render == 2u && l.carried == 0 && l.carriers == 0);
}

static void
check_cond(bool cond, const char *expr, int line)
{
   if (!cond) {
      fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
      exit(EXIT_FAILURE);
   }
}

#define CHECK(cond) check_cond((cond), #cond, __LINE__)

/* End-to-end submit-time lead_ts detachment across hk_render_pack_runs() and
 * hk_lead_ts_detach_submit(), including preserve_pack_load, pre_gfx ordering,
 * SIMULTANEOUS_USE immutability, and kernels without
 * DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS. */
static void
test_lead_ts_detach_submit_and_render_pack(struct hk_device *dev)
{
   if (!agx_chip_agx3bc_path(dev->dev.chip) ||
       !hk_ts_carrier_supported(dev->dev.chip))
      return;

   static uint8_t carrier_map[4096];
   static struct agx_va carrier_va = {.addr = UINT64_C(0x6100000),
                                      .size_B = sizeof(carrier_map)};
   static struct agx_bo carrier = {
      .size = sizeof(carrier_map),
      .va = &carrier_va,
      ._map = carrier_map,
   };

   const uint64_t saved_features = dev->dev.params.features;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

   const uint16_t lead_mask = HK_SYNC_ALL | HK_SYNC_STAMP | HK_SYNC_QRESET;
   const struct agx_timestamp_req lead_req = {
      .handle = 17,
      .addr = UINT64_C(0x80000),
      .offset_B = 16,
   };
   const struct agx_timestamp_req end_req = {
      .handle = 17,
      .addr = UINT64_C(0x80000),
      .offset_B = 24,
   };

   /* 1. Two compatible heavy LOAD render CBs packed by hk_render_pack_runs():
    *    packing is preserved AND cb0's deferred lead_ts detaches onto
    *    lead_stamp_cs so TA(packed) overlaps prior 3D(A). */
   {
      struct hk_cmd_buffer *prior = new_cb(dev);
      uint8_t dummy_t[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *pr = add_vdm(prior, dev->dev.chip, 10, dummy_t, false);
      pr->sync.kind = HK_SYNC_GFX;
      pr->sync.seq = 1;
      prior->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = pr;
      prior->sync.last_any[HK_SYNC_VDM] = pr;

      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cmd_buffer *cb1 = new_cb(dev);
      uint8_t t0[AGX_VDM_STREAM_LINK_CORE_LENGTH], t1[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *v0 = add_vdm(cb0, dev->dev.chip, 40, t0, true);
      struct hk_cs *v1 = add_vdm(cb1, dev->dev.chip, 40, t1, true);
      v0->sync.kind = HK_SYNC_GFX;
      v0->sync.seq = 3;
      v0->timestamp.vtx_end = lead_req;
      v0->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.lead_ts_defer = true;
      v0->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      v0->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v0;
      cb0->sync.last_any[HK_SYNC_VDM] = v0;
      cb0->render_pack.head = cb0->render_pack.tail = true;
      cb0->render_pack.head_dep = cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.head_pass);
      init_pass(&cb0->render_pack.tail_pass);

      v1->sync.kind = HK_SYNC_GFX;
      v1->sync.seq = 2;
      v1->timestamp.end = end_req;
      cb1->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v1;
      cb1->sync.last_any[HK_SYNC_VDM] = v1;
      cb1->render_pack.head = cb1->render_pack.tail = true;
      cb1->render_pack.head_dep = cb1->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb1->render_pack.head_pass);
      init_pass(&cb1->render_pack.tail_pass);

      struct vk_command_buffer *arr[3] = {&prior->vk, &cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.ts_carrier_bo = &carrier;
      active_queue = &q;

      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_cmd =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(pkt_cmd != cb0 && pkt_cmd != cb1);
      CHECK(list_length(&pkt_cmd->control_streams) == 2);

      struct hk_cs *lcs =
         list_first_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      struct hk_cs *pcs =
         list_last_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      CHECK(lcs->type == HK_CS_CDM && lcs->addr == carrier_va.addr);
      CHECK(lcs->timestamp.end.handle == lead_req.handle &&
            lcs->timestamp.end.offset_B == lead_req.offset_B);
      CHECK(pcs->type == HK_CS_VDM && !pcs->timestamp.vtx_end.handle);
      CHECK(pcs->timestamp.end.handle == end_req.handle &&
            pcs->timestamp.end.offset_B == end_req.offset_B);

      struct hk_cmd_buffer *rlist[2] = {prior, pkt_cmd};
      struct hk_sync_resolved resolved[3] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved, NULL));
      /* Carrier waits on prior VDM #1; packed render TA overlaps prior VDM #1
       * while FRAG waits on prior VDM #1 and carrier CDM #1. */
      CHECK(resolved[1].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].ta_split);
      CHECK(resolved[2].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[2].barrier[HK_SYNC_CDM] == 1);

      /* Original CBs untouched. */
      CHECK(v0->timestamp.vtx_end.handle == lead_req.handle &&
            v0->sync.lead_ts_defer);

      /* Without COMPUTE_NO_QUERY_ACCESS: packs without detaching lead_ts. */
      dev->dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      struct vk_queue_submit eff_off = {0};
      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff_off));
      CHECK(eff_off.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_off =
         container_of(eff_off.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(list_is_singular(&pkt_off->control_streams));
      struct hk_cs *pcs_off =
         list_first_entry(&pkt_off->control_streams, struct hk_cs, node);
      CHECK(pcs_off->timestamp.vtx_end.handle == lead_req.handle &&
            (pcs_off->sync.dep_ta[HK_SYNC_VDM].prior & HK_SYNC_GFX) != 0);
      dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

      cleanup_queue_rpack(&q);
      hk_queue_lead_ts_detach_free(&q);
      active_queue = NULL;
   }

   /* 1b. Two compatible LOAD CBs where cb0 also has a pre_gfx CDM stream:
    *     packed stream order is [pre_cs, lead_stamp_cs, p->cs] so pre_cs and
    *     TA(p->cs) overlap prior 3D while lead_stamp_cs and FRAG(p->cs) wait. */
   {
      struct hk_cmd_buffer *prior = new_cb(dev);
      uint8_t dummy_t[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *pr = add_vdm(prior, dev->dev.chip, 10, dummy_t, false);
      pr->sync.kind = HK_SYNC_GFX;
      pr->sync.seq = 1;
      prior->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = pr;
      prior->sync.last_any[HK_SYNC_VDM] = pr;

      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cmd_buffer *cb1 = new_cb(dev);
      struct hk_cs *pre0 = talloc(sizeof(*pre0));
      pre0->cmd = cb0;
      pre0->type = HK_CS_CDM;
      pre0->stats.cmds = pre0->stats.calls = 1;
      pre0->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      pre0->sync.seq = 2;
      list_addtail(&pre0->node, &cb0->control_streams);

      uint8_t t0[AGX_VDM_STREAM_LINK_CORE_LENGTH], t1[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *v0 = add_vdm(cb0, dev->dev.chip, 40, t0, true);
      struct hk_cs *v1 = add_vdm(cb1, dev->dev.chip, 40, t1, true);
      v0->sync.kind = HK_SYNC_GFX;
      v0->sync.seq = 3;
      v0->sync.pre_count = 1;
      v0->timestamp.vtx_end = lead_req;
      v0->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].cut = pre0;
      v0->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].cut = pre0;
      v0->sync.lead_ts_defer = true;
      v0->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      v0->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_CDM] = pre0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX_MEM)][HK_SYNC_CDM] = pre0;
      cb0->sync.last_any[HK_SYNC_CDM] = pre0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v0;
      cb0->sync.last_any[HK_SYNC_VDM] = v0;
      cb0->render_pack.head = cb0->render_pack.tail = true;
      cb0->render_pack.head_dep = cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.head_pass);
      init_pass(&cb0->render_pack.tail_pass);

      v1->sync.kind = HK_SYNC_GFX;
      v1->sync.seq = 2;
      v1->timestamp.end = end_req;
      cb1->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v1;
      cb1->sync.last_any[HK_SYNC_VDM] = v1;
      cb1->render_pack.head = cb1->render_pack.tail = true;
      cb1->render_pack.head_dep = cb1->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb1->render_pack.head_pass);
      init_pass(&cb1->render_pack.tail_pass);

      struct vk_command_buffer *arr[3] = {&prior->vk, &cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.ts_carrier_bo = &carrier;
      active_queue = &q;

      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_cmd =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(list_length(&pkt_cmd->control_streams) == 3);

      struct hk_cs *s0 =
         list_first_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      struct hk_cs *s1 = list_entry(s0->node.next, struct hk_cs, node);
      struct hk_cs *s2 =
         list_last_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      CHECK(s0->type == HK_CS_CDM && s0->stats.cmds == 1);
      CHECK(s1->type == HK_CS_CDM && s1->addr == carrier_va.addr &&
            s1->timestamp.end.handle == lead_req.handle);
      CHECK(s2->type == HK_CS_VDM && !s2->timestamp.vtx_end.handle);

      struct hk_cmd_buffer *rlist[2] = {prior, pkt_cmd};
      struct hk_sync_resolved resolved[4] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved, NULL));
      /* s0 (pre_cs CDM #1) overlaps prior VDM #1; s1 (carrier CDM #2) waits on
       * VDM #1; s2 TA waits only on s0 (CDM #1) while FRAG waits on VDM #1 and
       * carrier (CDM #2). */
      CHECK(resolved[1].barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].ta_split);
      CHECK(resolved[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[3].barrier_ta[HK_SYNC_CDM] == 1);
      CHECK(resolved[3].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].barrier[HK_SYNC_CDM] == 2);

      cleanup_queue_rpack(&q);
      hk_queue_lead_ts_detach_free(&q);
      active_queue = NULL;
   }

   /* 2. Unpacked standalone / SIMULTANEOUS_USE heavy CBs via
    *    hk_lead_ts_detach_submit(), submitted twice in one submit. */
   {
      struct hk_cmd_buffer *cb_sim = new_cb(dev);
      cb_sim->usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      uint8_t dummy_t[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *vs = add_vdm(cb_sim, dev->dev.chip, 64, dummy_t, false);
      vs->sync.kind = HK_SYNC_GFX;
      vs->sync.seq = 3;
      vs->timestamp.vtx_end = lead_req;
      vs->timestamp.end = end_req;
      vs->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      vs->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      vs->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      vs->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      vs->sync.lead_ts_defer = true;
      vs->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      vs->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      vs->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      vs->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb_sim->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = vs;
      cb_sim->sync.last_any[HK_SYNC_VDM] = vs;

      struct hk_sync_resolved orig_resolved = vs->sync.resolved;

      struct vk_command_buffer *arr[2] = {&cb_sim->vk, &cb_sim->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      q.ts_carrier_bo = &carrier;

      /* A kernel without COMPUTE_NO_QUERY_ACCESS refuses detach. */
      dev->dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;
      CHECK(!hk_lead_ts_detach_submit(dev, &q, &submit, &eff));
      dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

      /* Supported: both occurrences of SIMULTANEOUS_USE CB detach independently
       * without mutating cb_sim. */
      CHECK(hk_lead_ts_detach_submit(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *w0 =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cmd_buffer *w1 =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(w0 != cb_sim && w1 != cb_sim && w0 != w1);
      CHECK((w0->usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT) != 0);
      CHECK(list_length(&w0->control_streams) == 2 &&
            list_length(&w1->control_streams) == 2);
      struct hk_cs *w0_car =
         list_first_entry(&w0->control_streams, struct hk_cs, node);
      CHECK(w0_car->type == HK_CS_CDM && w0_car->addr == carrier_va.addr &&
            (size_t)((uint8_t *)w0_car->current - (uint8_t *)w0_car->start) ==
               hk_ts_carrier_stream_len(dev->dev.chip));

      struct hk_cmd_buffer *rlist[2] = {w0, w1};
      struct hk_sync_resolved resolved[4] = {0};
      CHECK(hk_sync_resolve_submit_ex(&q, rlist, 2, false, false, 0, resolved, NULL));
      /* 2nd occurrence's carrier waits on 1st render (VDM #1); 2nd render's TA
       * overlaps 1st render while its FRAG waits on VDM #1 and carrier CDM #2. */
      CHECK(resolved[2].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].ta_split);
      CHECK(resolved[3].barrier_ta[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[3].barrier_ta[HK_SYNC_CDM] == DRM_ASAHI_BARRIER_NONE);
      CHECK(resolved[3].barrier[HK_SYNC_VDM] == 1);
      CHECK(resolved[3].barrier[HK_SYNC_CDM] == 2);

      /* SIMULTANEOUS_USE CB is completely unmutated! */
      CHECK(list_is_singular(&cb_sim->control_streams));
      CHECK(vs->timestamp.vtx_end.handle == lead_req.handle);
      CHECK(vs->sync.lead_ts_defer);
      CHECK(memcmp(&vs->sync.resolved, &orig_resolved, sizeof(orig_resolved)) == 0);

      hk_queue_lead_ts_detach_free(&q);
   }

   /* 3. first_multi run with deferred lead_ts on member 0 must NOT overflow
    *    member 0's vtx_end without planner reservation (no assert, no NULL
    *    ts_carrier_bo dereference). */
   {
      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cmd_buffer *cb1 = new_cb(dev);
      struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 3, NULL, false);
      v_pref->sync.kind = HK_SYNC_GFX;
      v_pref->sync.seq = 1;
      add_pass_record(cb0, v_pref);

      uint8_t t0[AGX_VDM_STREAM_LINK_CORE_LENGTH], t1[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cs *v0 = add_vdm(cb0, dev->dev.chip, 40, t0, true);
      struct hk_cs *v1 = add_vdm(cb1, dev->dev.chip, 40, t1, true);
      v0->sync.kind = HK_SYNC_GFX;
      v0->sync.seq = 2;
      v0->timestamp.vtx_end = lead_req;
      v0->sync.dep[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_VDM].prior = lead_mask;
      v0->sync.dep_ta[HK_SYNC_CDM].prior = lead_mask;
      v0->sync.lead_ts_defer = true;
      v0->sync.lead_ts_prior[HK_SYNC_VDM] = lead_mask;
      v0->sync.lead_ts_prior[HK_SYNC_CDM] = lead_mask;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_VDM] = 0;
      v0->sync.lead_ts_saved_dep_ta_prior[HK_SYNC_CDM] = 0;
      cb0->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v0;
      cb0->sync.last_any[HK_SYNC_VDM] = v0;
      cb0->render_pack.head = false;
      cb0->render_pack.tail = true;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.tail_pass);

      v1->sync.kind = HK_SYNC_GFX;
      v1->sync.seq = 1;
      cb1->sync.last[util_logbase2(HK_SYNC_GFX)][HK_SYNC_VDM] = v1;
      cb1->sync.last_any[HK_SYNC_VDM] = v1;
      cb1->render_pack.head = cb1->render_pack.tail = true;
      cb1->render_pack.head_dep = cb1->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb1->render_pack.head_pass);
      init_pass(&cb1->render_pack.tail_pass);

      struct vk_command_buffer *arr[2] = {&cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = arr,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      q.sync.exact_prior = true;
      /* Deliberately leave q.ts_carrier_bo == NULL: planner reserves 0 overflow
       * stamps and does not detach lead_ts on first_multi, so packer must keep
       * member 0's vtx_end inline without touching ts_carrier_bo. */
      q.ts_carrier_bo = NULL;
      active_queue = &q;

      CHECK(hk_render_pack_runs(dev, &q, &submit, &eff));
      CHECK(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pkt_cmd =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      CHECK(pkt_cmd != cb0 && pkt_cmd != cb1);
      CHECK(list_is_singular(&pkt_cmd->control_streams));
      struct hk_cs *pcs =
         list_first_entry(&pkt_cmd->control_streams, struct hk_cs, node);
      CHECK(pcs->type == HK_CS_VDM);
      CHECK(pcs->timestamp.vtx_end.handle == lead_req.handle &&
            pcs->timestamp.vtx_end.offset_B == lead_req.offset_B);

      cleanup_queue_rpack(&q);
      hk_queue_lead_ts_detach_free(&q);
      active_queue = NULL;
   }

   dev->dev.params.features = saved_features;
}

static struct hk_cmd_buffer *
make_ts_only_cb(struct hk_device *dev, struct agx_bo *pool_bo, void *pool_map,
                uint32_t handle, uint32_t offset_B, bool with_alias)
{
   struct hk_cmd_buffer *cb = new_cb(dev);
   cb->render_pack.head_open = true;
   cb->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
   struct hk_cs *s = talloc(sizeof(*s));
   s->cmd = cb;
   s->type = HK_CS_CDM;
   s->sync.kind = HK_SYNC_STAMP;
   s->sync.seq = 1;
   list_addtail(&s->node, &cb->control_streams);
   cb->sync.last[util_logbase2(HK_SYNC_STAMP)][HK_SYNC_CDM] = s;
   cb->sync.last_any[HK_SYNC_CDM] = s;
   s->timestamp.end = (struct agx_timestamp_req){
      .addr = UINT64_C(0x5000000) + offset_B,
      .pool_bo = pool_bo,
      .pool_map = pool_map,
      .handle = handle,
      .offset_B = offset_B,
   };
   if (with_alias) {
      const struct agx_timestamp_req al = {
         .addr = UINT64_C(0x5000000) + offset_B + 8,
         .pool_bo = pool_bo,
         .pool_map = pool_map,
         .handle = handle,
         .offset_B = offset_B + 8,
      };
      assert(hk_cs_end_alias_add(s, al));
   }
   return cb;
}

/* Intervening timestamp-only CBs (cb=3, cb=5) between compatible render CBs
 * (cb=2, cb=4, cb=6) pack into ONE render packet with 0 overflow CDM carriers
 * when ts_alias_pack_enabled is true, stay split when disabled (HK_TS_ALIAS_PACK=0),
 * and refuse when cb=3 contains a real dispatch, query access, or END barrier. */
static void
test_timestamp_only_cb_intervening_pack(struct hk_device *dev)
{
   if (!hk_ts_carrier_supported(dev->dev.chip))
      return;

   alignas(8) uint64_t ts_mem[16] = {0};
   struct agx_bo pool_bo = {.size = sizeof(ts_mem), ._map = ts_mem};

   const uint64_t saved_features = dev->dev.params.features;
   const bool saved_alias_pack = dev->ts_alias_pack_enabled;
   dev->dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_NO_QUERY_ACCESS;

   /* 1. Enabled: cb2 -> ts(cb3: q1,q2) -> cb4(q3) -> ts(cb5: q4,q5) -> cb6(q6)
    *    merges into 1 render packet with end=q0 and 6 end_aliases (0 carriers). */
   dev->ts_alias_pack_enabled = true;
   {
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 92, NULL);
      struct hk_cmd_buffer *cb3 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 1 * 8, true);
      struct hk_cmd_buffer *cb4 = make_single_split(dev, 46, NULL);
      struct hk_cmd_buffer *cb5 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 4 * 8, true);
      struct hk_cmd_buffer *cb6 = make_single_split(dev, 177, NULL);

      struct hk_cs *v2 =
         list_last_entry(&cb2->control_streams, struct hk_cs, node);
      struct hk_cs *v4 =
         list_last_entry(&cb4->control_streams, struct hk_cs, node);
      struct hk_cs *v6 =
         list_last_entry(&cb6->control_streams, struct hk_cs, node);
      v2->timestamp.end = (struct agx_timestamp_req){
         .addr = UINT64_C(0x5000000), .pool_bo = &pool_bo, .pool_map = ts_mem,
         .handle = 7, .offset_B = 0};
      v4->timestamp.end = (struct agx_timestamp_req){
         .addr = UINT64_C(0x5000000) + 3 * 8, .pool_bo = &pool_bo,
         .pool_map = ts_mem, .handle = 7, .offset_B = 3 * 8};
      v6->timestamp.end = (struct agx_timestamp_req){
         .addr = UINT64_C(0x5000000) + 6 * 8, .pool_bo = &pool_bo,
         .pool_map = ts_mem, .handle = 7, .offset_B = 6 * 8};

      struct vk_command_buffer *cbs[] = {&cb2->vk, &cb3->vk, &cb4->vk,
                                         &cb5->vk, &cb6->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 5,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(eff.command_buffer_count == 1);
      assert(cb2->render_pack.linked != 0);
      assert(cb4->render_pack.linked != 0);

      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      assert(list_length(&pkt->control_streams) == 1);
      struct hk_cs *pcs =
         list_first_entry(&pkt->control_streams, struct hk_cs, node);
      assert(pcs->type == HK_CS_VDM && pcs->stats.cmds == 92 + 46 + 177);
      assert(pcs->timestamp.end.handle == 7 && pcs->timestamp.end.offset_B == 0);
      assert(hk_cs_end_alias_count(pcs) == 6);
      for (unsigned a = 0; a < 6; ++a) {
         const struct agx_timestamp_req *r = hk_cs_end_alias_get(pcs, a);
         assert(r->handle == 7 && r->offset_B == (a + 1) * 8);
      }

      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   /* 2. Disabled (HK_TS_ALIAS_PACK=0): cb3/cb5 are not absorbed. */
   dev->ts_alias_pack_enabled = false;
   {
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 92, NULL);
      struct hk_cmd_buffer *cb3 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 1 * 8, false);
      struct hk_cmd_buffer *cb4 = make_single_split(dev, 46, NULL);
      struct vk_command_buffer *cbs[] = {&cb2->vk, &cb3->vk, &cb4->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   /* 3. Enabled, but cb3 has a real compute dispatch / query copy / END barrier:
    *    must refuse packing across cb3. */
   dev->ts_alias_pack_enabled = true;
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 10, NULL);
      struct hk_cmd_buffer *cb3 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 8, false);
      struct hk_cmd_buffer *cb4 = make_single_split(dev, 10, NULL);
      struct hk_cs *c3 =
         list_first_entry(&cb3->control_streams, struct hk_cs, node);
      if (mode == 0)
         c3->stats.cmds = 1;
      else if (mode == 1)
         c3->query_access = true;
      else
         cb3->render_pack.head_dep = HK_M5_MERGE_DEP_END;

      struct vk_command_buffer *cbs[] = {&cb2->vk, &cb3->vk, &cb4->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   /* 4. Absorbed timestamp-only CB carrying CDM tail barriers (COMPUTE->COMPUTE
    *    and COMPUTE->VERTEX image barrier with bloom) between members with
    *    hoisted pre_cs must resolve those CDM requirements against last_cdm so
    *    pre2 waits on pre0 and queue->sync.tail_cdm_img_bloom is preserved for
    *    later submissions. */
   dev->ts_alias_pack_enabled = true;
   {
      const uint64_t img_bloom = UINT64_C(0x10400020);
      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cs *pre0 = talloc(sizeof(*pre0));
      pre0->cmd = cb0;
      pre0->type = HK_CS_CDM;
      pre0->stats.cmds = 1;
      pre0->stats.calls = 1;
      pre0->sync.kind = HK_SYNC_COMPUTE;
      pre0->sync.seq = 1;
      list_addtail(&pre0->node, &cb0->control_streams);
      cb0->sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = pre0;
      cb0->sync.last_any[HK_SYNC_CDM] = pre0;
      add_vdm(cb0, dev->dev.chip, 12, NULL, true);
      cb0->render_pack.head = true;
      cb0->render_pack.tail = true;
      cb0->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.head_pass);
      init_pass(&cb0->render_pack.tail_pass);

      struct hk_cmd_buffer *cb1 =
         make_ts_only_cb(dev, &pool_bo, ts_mem, 7, 8, false);
      cb1->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM].prior =
         HK_SYNC_COMPUTE;
      cb1->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM].prior =
         HK_SYNC_COMPUTE;
      cb1->sync.cdm_img_bloom = img_bloom;

      struct hk_cmd_buffer *cb2 = new_cb(dev);
      struct hk_cs *pre2 = talloc(sizeof(*pre2));
      pre2->cmd = cb2;
      pre2->type = HK_CS_CDM;
      pre2->stats.cmds = 1;
      pre2->stats.calls = 1;
      pre2->sync.kind = HK_SYNC_COMPUTE;
      pre2->sync.seq = 1;
      list_addtail(&pre2->node, &cb2->control_streams);
      cb2->sync.last[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM] = pre2;
      cb2->sync.last_any[HK_SYNC_CDM] = pre2;
      add_vdm(cb2, dev->dev.chip, 15, NULL, true);
      cb2->render_pack.head = true;
      cb2->render_pack.tail = true;
      cb2->render_pack.head_dep = HK_M5_MERGE_DEP_LOCAL;
      cb2->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb2->render_pack.head_pass);
      init_pass(&cb2->render_pack.tail_pass);

      struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk, &cb2->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      assert(hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(eff.command_buffer_count == 1);

      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      assert(list_length(&pkt->control_streams) == 3);
      struct hk_cs *p_streams[3];
      unsigned si = 0;
      list_for_each_entry(struct hk_cs, cs, &pkt->control_streams, node)
         p_streams[si++] = cs;
      assert(p_streams[0]->type == HK_CS_CDM);
      assert(p_streams[1]->type == HK_CS_CDM);
      assert(p_streams[2]->type == HK_CS_VDM);

      /* pre2 must wait on pre0, and pkt must carry CDM tail cuts + bloom. */
      assert(p_streams[1]->sync.dep[HK_SYNC_CDM].cut == p_streams[0]);
      assert(pkt->sync.req[util_logbase2(HK_SYNC_COMPUTE)][HK_SYNC_CDM].cut ==
             p_streams[0]);
      assert(pkt->sync.req[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM].cut ==
             p_streams[0]);
      assert(pkt->sync.cdm_img_bloom == img_bloom);

      /* Resolve pkt and a follow-up vertex-image render on a queue with
       * exact_prior: tail_cdm_img_bloom must stay intact and CB3's tiling
       * wait must point at pre0. */
      struct hk_queue q_sync = {0};
      q_sync.sync.exact_prior = true;
      struct hk_cmd_buffer *sub1[1] = {pkt};
      assert(hk_sync_resolve_submit(&q_sync, sub1, 1, false, false, 0, NULL));
      assert(p_streams[1]->sync.resolved.barrier[HK_SYNC_CDM] ==
             p_streams[0]->sync.resolved.index);
      assert(q_sync.sync.tail[util_logbase2(HK_SYNC_GFX_IMG)][HK_SYNC_CDM] ==
             p_streams[0]->sync.resolved.index);
      assert(q_sync.sync.tail_cdm_img_bloom == img_bloom);

      struct hk_cmd_buffer *cb3 = new_cb(dev);
      struct hk_cs *vdm3 = add_vdm(cb3, dev->dev.chip, 4, NULL, false);
      vdm3->sync.vtx_images = true;
      vdm3->sync.vtx_img_bloom = img_bloom;
      struct hk_cmd_buffer *sub2[1] = {cb3};
      assert(hk_sync_resolve_submit(&q_sync, sub2, 1, false, false, 0, NULL));
      assert(vdm3->sync.resolved.prior_ta[HK_SYNC_CDM] ==
             p_streams[0]->sync.resolved.index);

      cleanup_queue_rpack(&q);
      active_queue = NULL;
   }

   dev->dev.params.features = saved_features;
   dev->ts_alias_pack_enabled = saved_alias_pack;
}

static struct {
   uint32_t next_handle;
   uint64_t next_va;
   bool fail_alloc;
   enum agx_bo_flags last_flags;
} tbl_mock;

static struct agx_bo *
tbl_mock_bo_alloc(struct agx_device *adev, size_t size, size_t align,
                  enum agx_bo_flags flags, struct agx_va *va)
{
   (void)align;
   tbl_mock.last_flags = flags;
   if (tbl_mock.fail_alloc)
      return NULL;

   uint32_t handle = ++tbl_mock.next_handle;
   simple_mtx_lock(&adev->bo_map_lock);
   struct agx_bo *bo = agx_lookup_bo(adev, handle);
   memset(bo, 0, sizeof(*bo));
   bo->dev = adev;
   bo->handle = handle;
   bo->size = size;
   bo->align = AIL_PAGESIZE;
   bo->flags = flags | AGX_BO_NO_CACHE;
   const enum agx_va_flags va_flags = (flags & AGX_BO_LOW_VA) ? AGX_VA_USC : 0;
   bo->va = va ? va : agx_va_alloc(adev, size, AIL_PAGESIZE, va_flags, 0);
   assert(bo->va != NULL);
   simple_mtx_unlock(&adev->bo_map_lock);
   return bo;
}

static void
tbl_mock_bo_mmap(struct agx_device *adev, struct agx_bo *bo, void *fixed_addr,
                 size_t length)
{
   (void)adev;
   (void)fixed_addr;
   bo->_map_size = length ? length : bo->size;
   bo->_map = calloc(1, bo->_map_size);
   assert(bo->_map != NULL);
}

static void
tbl_mock_bo_munmap(struct agx_device *adev, struct agx_bo *bo)
{
   (void)adev;
   free(bo->_map);
   bo->_map = NULL;
   bo->_map_size = 0;
}

static void
tbl_mock_bo_free(struct agx_device *adev, uint32_t handle)
{
   (void)adev;
   (void)handle;
}

static void
init_mock_bo_dev(struct hk_device *dev, enum agx_chip chip)
{
   init_dev(dev, chip);
   memset(&tbl_mock, 0, sizeof(tbl_mock));
   tbl_mock.next_va = UINT64_C(0x1004000000);
   util_sparse_array_init(&dev->dev.bo_map, sizeof(struct agx_bo), 64);
   simple_mtx_init(&dev->dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&dev->dev.bo_cache.lock, mtx_plain);
   simple_mtx_init(&dev->dev.vma_lock, mtx_plain);
   simple_mtx_init(&dev->dev.usc_vma_lock, mtx_plain);
   util_vma_heap_init(&dev->dev.main_heap, UINT64_C(0x2000000000), UINT64_C(0x100000000));
   util_vma_heap_init(&dev->dev.usc_heap, UINT64_C(0x1004000000), UINT64_C(0x10000000));
   list_inithead(&dev->dev.bo_cache.lru);
   for (unsigned i = 0; i < ARRAY_SIZE(dev->dev.bo_cache.buckets); ++i)
      list_inithead(&dev->dev.bo_cache.buckets[i]);
   dev->dev.ops.bo_alloc = tbl_mock_bo_alloc;
   dev->dev.ops.bo_mmap = tbl_mock_bo_mmap;
   dev->dev.ops.bo_munmap = tbl_mock_bo_munmap;
   dev->dev.ops.bo_mmap_independent = true;
   dev->dev.ops.bo_free = tbl_mock_bo_free;
}

static void
fini_mock_bo_dev(struct hk_device *dev)
{
   util_vma_heap_finish(&dev->dev.main_heap);
   util_vma_heap_finish(&dev->dev.usc_heap);
   util_sparse_array_finish(&dev->dev.bo_map);
   simple_mtx_destroy(&dev->dev.vma_lock);
   simple_mtx_destroy(&dev->dev.usc_vma_lock);
   simple_mtx_destroy(&dev->dev.bo_map_lock);
   simple_mtx_destroy(&dev->dev.bo_mmap_lock);
   simple_mtx_destroy(&dev->dev.bo_cache.lock);
}

static void
fill_table_entries(struct hk_cs *cs, unsigned n_sc, uint8_t sc_tag,
                   unsigned n_db, uint8_t db_tag)
{
   util_dynarray_init(&cs->scissor, test_ctx);
   util_dynarray_init(&cs->depth_bias, test_ctx);
   util_dynarray_init(&cs->dbias_scissor_sites, test_ctx);
   if (n_sc) {
      uint8_t *p = util_dynarray_grow_bytes(&cs->scissor, n_sc,
                                            AGX_SCISSOR_LENGTH);
      for (unsigned i = 0; i < n_sc; ++i)
         memset(p + i * AGX_SCISSOR_LENGTH, (uint8_t)(sc_tag + i),
                AGX_SCISSOR_LENGTH);
   }
   if (n_db) {
      uint8_t *p = util_dynarray_grow_bytes(&cs->depth_bias, n_db,
                                            AGX_DEPTH_BIAS_LENGTH);
      for (unsigned i = 0; i < n_db; ++i)
         memset(p + i * AGX_DEPTH_BIAS_LENGTH, (uint8_t)(db_tag + i),
                AGX_DEPTH_BIAS_LENGTH);
   }
   cs->uploaded_scissor = UINT64_C(0x1002000000) + sc_tag * 0x100u;
   cs->uploaded_zbias = UINT64_C(0x1002100000) + db_tag * 0x100u;
}

static uint32_t
pack_dbs(uint16_t sc, uint16_t db)
{
   return (uint32_t)sc | ((uint32_t)db << 16);
}

static void
test_scissor_dbias_table_merge(enum agx_chip chip)
{
   struct hk_device dev;
   init_mock_bo_dev(&dev, chip);

   const bool inline_tables = hk_render_pack_inline_scissor_dbias(chip);
   struct hk_queue q = {0};

   /* 1. Differing scissor & depth-bias tables merge into one packet. */
   struct hk_cmd_buffer *cb0 = make_single_split(&dev, 4, NULL);
   struct hk_cmd_buffer *cb1 = make_single_split(&dev, 6, NULL);
   struct hk_cs *cs0 = list_first_entry(&cb0->control_streams, struct hk_cs, node);
   struct hk_cs *cs1 = list_first_entry(&cb1->control_streams, struct hk_cs, node);
   fill_table_entries(cs0, 2, 0x10, 1, 0x20);
   fill_table_entries(cs1, 1, 0x30, 2, 0x40);

   uint32_t w0 = pack_dbs(1, 0);
   uint32_t w1_a = pack_dbs(0, 0);
   uint32_t w1_b = pack_dbs(0, 1);
   hk_cs_record_dbias_scissor_site(cs0, &w0, 1, 0);
   hk_cs_record_dbias_scissor_site(cs1, &w1_a, 0, 0);
   hk_cs_record_dbias_scissor_site(cs1, &w1_b, 0, 1);

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};

   assert(hk_render_pack_runs(&dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 1);
   struct hk_cmd_buffer *pkt =
      container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
   struct hk_cs *pcs =
      list_first_entry(&pkt->control_streams, struct hk_cs, node);

   if (inline_tables) {
      assert(q.rpack.table_bo == NULL);
      assert(w0 == pack_dbs(1, 0));
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
      assert(!cb1->render_pack.has_rebased_tables);
   } else {
      assert(q.rpack.table_bo != NULL);
      assert(((tbl_mock.last_flags & AGX_BO_LOW_VA) != 0) ==
             agx_chip_native_agx3(chip));
      const uint8_t *map = agx_bo_map(q.rpack.table_bo);
      assert(map != NULL);
      assert(pcs->uploaded_scissor == q.rpack.table_bo->va->addr);
      assert(pcs->uploaded_zbias == q.rpack.table_bo->va->addr + 64u);
      /* Scissor table: [0x10, 0x11, 0x30] */
      assert(map[0] == 0x10 && map[16] == 0x11 && map[32] == 0x30);
      /* Depth-bias table at +64: [0x20, 0x40, 0x41] */
      assert(map[64] == 0x20 && map[64 + 12] == 0x40 && map[64 + 24] == 0x41);
      /* CB0 stays at offset (0, 0); CB1 rebased by (+2, +1). */
      assert(w0 == pack_dbs(1, 0));
      assert(w1_a == pack_dbs(2, 1));
      assert(w1_b == pack_dbs(2, 2));
      assert(!cb0->render_pack.has_rebased_tables);
      assert(cb1->render_pack.has_rebased_tables);

      /* 2. Re-submitting CB1 behind a larger CB0' rebases from original
       *    indices (+3, +2), never double-adding. */
      struct hk_cmd_buffer *cb0b = make_single_split(&dev, 3, NULL);
      struct hk_cs *cs0b =
         list_first_entry(&cb0b->control_streams, struct hk_cs, node);
      fill_table_entries(cs0b, 3, 0x50, 2, 0x60);
      struct vk_command_buffer *cbs2[] = {&cb0b->vk, &cb1->vk};
      struct vk_queue_submit submit2 = {
         .command_buffers = cbs2,
         .command_buffer_count = 2,
      };
      assert(hk_render_pack_runs(&dev, &q, &submit2, &eff));
      assert(w1_a == pack_dbs(3, 2));
      assert(w1_b == pack_dbs(3, 3));
      assert(cb1->render_pack.has_rebased_tables);

      /* 3. Re-submitting CB1 alone restores original (0, 0) / (0, 1) words. */
      struct vk_command_buffer *single[] = {&cb1->vk};
      struct vk_queue_submit submit_single = {
         .command_buffers = single,
         .command_buffer_count = 1,
      };
      assert(!hk_render_pack_runs(&dev, &q, &submit_single, &eff));
      assert(w1_a == pack_dbs(0, 0));
      assert(w1_b == pack_dbs(0, 1));
      assert(!cb1->render_pack.has_rebased_tables);
      assert(cs1->rpack_scissor_off == 0 && cs1->rpack_dbias_off == 0);

      /* 4. Simultaneous-use CB1 refuses table merge without mutating words. */
      cb1->usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      assert(!hk_render_pack_runs(&dev, &q, &submit, &eff));
      assert(q.rpack.table_bo == NULL);
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
      cb1->usage_flags &= ~VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

      /* 5. Site-array OOM latch refuses table merge safely. */
      cs1->dbias_scissor_sites_oom = true;
      assert(!hk_render_pack_runs(&dev, &q, &submit, &eff));
      assert(q.rpack.table_bo == NULL);
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
      cs1->dbias_scissor_sites_oom = false;

      /* 6. BO-alloc OOM falls back cleanly without mutating tails or words. */
      tbl_mock.fail_alloc = true;
      assert(!hk_render_pack_runs(&dev, &q, &submit, &eff));
      tbl_mock.fail_alloc = false;
      assert(q.rpack.table_bo == NULL);
      assert(cb0->render_pack.linked == 0);
      assert(w1_a == pack_dbs(0, 0) && w1_b == pack_dbs(0, 1));
   }

   cleanup_queue_rpack_dev(&dev, &q);
   fini_mock_bo_dev(&dev);
}

/* A render in each of two command buffers. The first command buffer makes later
 * transfer work wait for `carried` on subqueue `sq`, and the second render
 * waits for `prior` there. */
struct chain {
   unsigned sq;
   uint16_t carried, prior;
   /* The first command buffer has another render, which transfer work waits
    * for, before the one that is packed, or post-graphics work after it. */
   bool prefix, post;
};

/* Whether the renders form one, and what that one waits for on `sq`. */
static bool
packs_after_barriers(struct hk_device *dev, const struct chain *c,
                     uint16_t *waits)
{
   struct hk_cmd_buffer *cb0, *cb1 = make_single_split(dev, 5, NULL);
   struct hk_sync_dep carried = {.prior = c->carried};
   if (c->prefix) {
      cb0 = new_cb(dev);
      struct hk_cs *prefix = add_vdm(cb0, dev->dev.chip, 2, NULL, false);
      add_vdm(cb0, dev->dev.chip, 3, NULL, true);
      cb0->render_pack.tail = true;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.tail_pass);
      if (c->carried && c->sq == HK_SYNC_VDM)
         carried.cut = prefix;
   } else {
      cb0 = make_single_split(dev, 3, NULL);
   }
   if (c->post) {
      struct hk_cs *render =
         list_last_entry(&cb0->control_streams, struct hk_cs, node);
      struct hk_cs *post = talloc(sizeof(*post));
      post->cmd = cb0;
      post->type = HK_CS_CDM;
      post->stats.cmds = 1;
      post->sync.kind = HK_SYNC_GFX | HK_SYNC_GFX_MEM;
      post->sync.seq = render->sync.seq + 1;
      post->sync.heap_slot = render->sync.heap_slot = 1;
      list_addtail(&post->node, &cb0->control_streams);
   }
   cb0->sync.req[util_logbase2(HK_SYNC_XFER)][c->sq] = carried;
   struct hk_cs *render =
      list_first_entry(&cb1->control_streams, struct hk_cs, node);
   render->sync.dep[c->sq].prior = c->prior;

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};
   struct hk_queue q = {0};
   const bool packs = hk_render_pack_runs(dev, &q, &submit, &eff);
   *waits = 0;
   if (packs) {
      const struct hk_cmd_buffer *packet =
         container_of(eff.command_buffers[eff.command_buffer_count - 1],
                      struct hk_cmd_buffer, vk);
      const struct hk_cs *packed = hk_render_pack_find_vdm(packet, NULL, NULL);
      assert(packed && packed->render_pack_members == 2);
      *waits = packed->sync.dep[c->sq].prior;
   }
   cleanup_queue_rpack(&q);
   return packs;
}

/* FRAGMENT -> COPY in one command buffer, COPY -> COLOR_ATTACHMENT in the next.
 * The packed render waits for what the second barrier chains to, so the chain
 * does not split it. It does if it can lead to work that the packed render
 * cannot wait for. */
static void
test_barrier_chain(struct hk_device *dev)
{
   const uint16_t from_gfx = HK_SYNC_GFX, from_copy = HK_SYNC_XFER;
   uint16_t waits;
   for (unsigned sq = 0; sq < HK_SYNC_NUM_SQ; ++sq) {
      struct chain c = {.sq = sq};
      assert(packs_after_barriers(dev, &c, &waits) && !waits);
      c = (struct chain){.sq = sq, .carried = from_gfx};
      assert(packs_after_barriers(dev, &c, &waits) && !waits);
      c = (struct chain){.sq = sq, .prior = from_copy};
      assert(packs_after_barriers(dev, &c, &waits) && waits == from_copy);
      c.carried = from_gfx;
      assert(packs_after_barriers(dev, &c, &waits) &&
             waits == (from_gfx | from_copy));

      /* An earlier render of the first command buffer is not in the packet. */
      c = (struct chain){.sq = sq, .prior = from_copy, .prefix = true};
      assert(packs_after_barriers(dev, &c, &waits));
      c.carried = from_gfx;
      assert(!packs_after_barriers(dev, &c, &waits));

      /* Post-graphics work is compute work behind the packed render. */
      c = (struct chain){.sq = sq, .prior = from_copy, .post = true};
      assert(packs_after_barriers(dev, &c, &waits));
      c.carried = from_gfx;
      assert(packs_after_barriers(dev, &c, &waits) == (sq == HK_SYNC_VDM));
   }
}

static void
test_restore_usc_inval_on_commit(struct hk_device *dev)
{
   const uint32_t word_plain = AGX_VDM_BARRIER_CORE_PLAIN;
   const uint32_t word_inval =
      AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;

   /* Multi-stream CB whose tail VDM elided USC inval against its earlier VDM
    * anchor: stays unmutated when submitted alone, when a neighbor refuses,
    * when slice OOM aborts packing, or when barrier_ptr is NULL; restores
    * AGX_VDM_BARRIER_CORE_USC_INVAL and clears usc_inval_elided once a packed
    * run commits. */
   struct hk_cmd_buffer *cb0 = new_cb(dev);
   struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 3, NULL, false);
   struct hk_cs *v_tail = add_vdm(cb0, dev->dev.chip, 4, NULL, true);
   add_pass_record(cb0, v_pref);
   cb0->render_pack.tail = true;
   cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb0->render_pack.tail_pass);

   uint32_t bar_word = word_plain;
   v_tail->agx3_vdm_barrier_ptr = &bar_word;
   v_tail->sync.usc_inval_elided = true;
   v_tail->sync.usc_inval_anchor = v_pref;
   cb0->sync.has_usc_inval_elided = true;

   /* 1. Submitted alone -> does not pack, leaves USC inval elided. */
   {
      struct vk_command_buffer *cbs[] = {&cb0->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 1,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(bar_word == word_plain);
      assert(v_tail->sync.usc_inval_elided);
      assert(v_tail->sync.usc_inval_anchor == v_pref);
      cleanup_queue_rpack(&q);
   }

   /* 2. Incompatible neighbor -> refuses, leaves USC inval elided. */
   {
      struct hk_cmd_buffer *cb_bad = make_single_split(dev, 5, NULL);
      cb_bad->render_pack.head = false;
      struct vk_command_buffer *cbs[] = {&cb0->vk, &cb_bad->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(bar_word == word_plain);
      assert(v_tail->sync.usc_inval_elided);
      cleanup_queue_rpack(&q);
   }

   /* 3. Compatible neighbor + prefix-slice OOM -> aborts, leaves unmutated. */
   struct hk_cmd_buffer *cb1 = make_single_split(dev, 5, NULL);
   {
      struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      active_queue = &q;
      slice_grow_failures = 0;
      fail_slice_record_grow = true;
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      fail_slice_record_grow = false;
      active_queue = NULL;
      assert(slice_grow_failures == 1);
      assert(bar_word == word_plain);
      assert(v_tail->sync.usc_inval_elided);
      assert(v_tail->sync.usc_inval_anchor == v_pref);
      cleanup_queue_rpack(&q);
   }

   /* 4. Unpatchable barrier pointer (NULL) refuses packing cleanly. */
   {
      v_tail->agx3_vdm_barrier_ptr = NULL;
      struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(!hk_render_pack_runs(dev, &q, &submit, &eff));
      assert(v_tail->sync.usc_inval_elided);
      v_tail->agx3_vdm_barrier_ptr = &bar_word;
      cleanup_queue_rpack(&q);
   }

   /* 5. Compatible neighbor commits -> packs, restores USC inval, flushes. */
   {
      struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
      struct vk_queue_submit submit = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      watch_flush_ptr = &bar_word;
      flush_bar_hits = 0;
      assert(hk_render_pack_runs(dev, &q, &submit, &eff));
      watch_flush_ptr = NULL;
      assert(eff.command_buffer_count == 2);
      assert(bar_word == word_inval);
      assert(!v_tail->sync.usc_inval_elided);
      assert(v_tail->sync.usc_inval_anchor == NULL);
      if (hk_g17p_cached_cmd_memory(&dev->dev))
         assert(flush_bar_hits == 1);
      cleanup_queue_rpack(&q);
   }
}

static struct hk_cs *
add_vdm_recorded(struct hk_cmd_buffer *cb, enum agx_chip chip, unsigned draws,
                 uint32_t *bar_word, bool set_term)
{
   struct hk_cs *cs = talloc(sizeof(*cs));
   cs->cmd = cb;
   cs->type = HK_CS_VDM;
   cs->stats.cmds = draws;
   cs->stats.calls = draws;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = 24;
   cs->tib.tile_size = 32 * 32;
   cs->cr.width = 3024;
   cs->cr.height = 1964;
   cs->cr.layers = 1;
   cs->cr.depth.buffer = UINT64_C(0x3000000);
   cs->cr.bg.main.usc = cs->cr.bg.partial.usc = bg_usc;
   cs->cr.eot.main.usc = cs->cr.eot.partial.usc = eot_usc;
   cs->area_x1 = 3024;
   cs->area_y1 = 1964;
   cs->tile_resources.stage = 1;

   uint8_t *bytes = talloc(64 + HK_CS_SPACE_PADDING);
   size_t t_len = 0;
   if (agx_chip_is_agx2(chip)) {
      uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
      agx_vdm_terminate(term);
      memcpy(bytes + 60, term, sizeof(term));
      t_len = sizeof(term);
   } else {
      struct agx_vdm_stream_terminate_core t;
      assert(agx_vdm_stream_terminate_core_pack(chip, &t));
      memcpy(bytes + 60, t.bytes, t.length);
      t_len = t.length;
   }
   cs->start = bytes;
   cs->current = bytes + 60 + t_len;
   cs->end = bytes + 64 + HK_CS_SPACE_PADDING;
   cs->addr = next_addr;
   next_addr += 0x10000;

   *bar_word = AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
   cs->agx3_vdm_barrier_ptr = bar_word;
   list_addtail(&cs->node, &cb->control_streams);
   hk_sync_stream_created(cb, cs, &cb->current_cs.gfx, false);

   if (set_term) {
      cb->render_pack.terminate = bytes + 60;
      cb->render_pack.linked = 0;
   }
   return cs;
}

static void
test_prefix_slice_stale_alias_restores_usc_inval(struct hk_device *dev)
{
   const uint32_t word_plain = AGX_VDM_BARRIER_CORE_PLAIN;
   const uint32_t word_inval =
      AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
   const VkMemoryBarrier2 frag_mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo frag_dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &frag_mb,
   };

   const uint64_t saved_features = dev->dev.params.features;
   const bool saved_load_hazard_frag = dev->load_hazard_frag;
   const uint32_t saved_alias_gen = dev->buffer_alias_mem_gen;

   dev->dev.params.features |= DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2;
   dev->load_hazard_frag = true;
   dev->buffer_alias_mem_gen = 1;

   /* CB A: R1 (aliasable attachment), R2 (elided USC inval), R3 (elided tail).
    * After recording, buffer_alias_mem_gen advances and A is submitted with B
    * whose head packs with R3. hk_render_pack_runs() restores R3 and slices
    * [R1, R2]; hk_sync_resolve_submit() must still restore R2 in the slice. */
   struct hk_cmd_buffer *cb0 = new_cb(dev);
   cb0->sync.has_alias_image_render = true;
   cb0->sync.buffer_alias_mem_gen = 1;
   uint32_t b1 = 0, b2 = 0, b3 = 0;

   hk_sync_pipeline_barrier_info(cb0, &frag_dep, true);
   cb0->state.gfx.render.m5_attachments_alias_image = true;
   struct hk_cs *r1 = add_vdm_recorded(cb0, dev->dev.chip, 3, &b1, false);
   cb0->state.gfx.render.m5_attachments_alias_image = false;
   assert(r1->sync.alias_image_render && b1 == word_inval &&
          !r1->sync.usc_inval_elided && cb0->sync.usc_inval_vdm == r1);

   hk_sync_pipeline_barrier_info(cb0, &frag_dep, true);
   struct hk_cs *r2 = add_vdm_recorded(cb0, dev->dev.chip, 3, &b2, false);
   assert(b2 == word_plain && r2->sync.usc_inval_elided &&
          r2->sync.usc_inval_anchor == r1 && cb0->sync.has_usc_inval_elided);

   hk_sync_pipeline_barrier_info(cb0, &frag_dep, true);
   struct hk_cs *r3 = add_vdm_recorded(cb0, dev->dev.chip, 4, &b3, true);
   assert(b3 == word_plain && r3->sync.usc_inval_elided &&
          r3->sync.usc_inval_anchor == r1);

   cb0->render_pack.tail = true;
   cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
   init_pass(&cb0->render_pack.tail_pass);

   struct hk_cmd_buffer *cb1 = make_single_split(dev, 5, NULL);

   /* Buffer bound over R1's attachment memory after recording. */
   dev->buffer_alias_mem_gen = 2;

   struct vk_command_buffer *cbs[] = {&cb0->vk, &cb1->vk};
   struct vk_queue_submit submit = {
      .command_buffers = cbs,
      .command_buffer_count = 2,
   };
   struct vk_queue_submit eff = {0};
   struct hk_queue q = {0};
   assert(hk_render_pack_runs(dev, &q, &submit, &eff));
   assert(eff.command_buffer_count == 2);

   /* Pack commit restores R3; R2 remains in the prefix slice for the resolver. */
   assert(b3 == word_inval && !r3->sync.usc_inval_elided &&
          r3->sync.usc_inval_anchor == NULL);
   assert(b2 == word_plain);

   struct hk_cmd_buffer *prefix =
      container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
   struct hk_cmd_buffer *pkt =
      container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
   assert(list_length(&prefix->control_streams) == 2);
   assert(prefix->sync.has_alias_image_render &&
          prefix->sync.buffer_alias_mem_gen == 1);
   assert(prefix->sync.has_usc_inval_elided);

   struct hk_queue q_sync = {0};
   q_sync.sync.exact_prior = true;
   struct hk_cmd_buffer *sub[] = {prefix, pkt};
   assert(hk_sync_resolve_submit(&q_sync, sub, 2, false, false, 0, NULL));

   struct hk_cs *r1_slice =
      list_first_entry(&prefix->control_streams, struct hk_cs, node);
   struct hk_cs *r2_slice =
      list_last_entry(&prefix->control_streams, struct hk_cs, node);
   assert(b2 == word_inval);
   assert(!r2_slice->sync.usc_inval_elided &&
          !prefix->sync.has_usc_inval_elided);
   assert((r1_slice->sync.kind & HK_SYNC_GFX_MEM) != 0);

   cleanup_queue_rpack(&q);
   dev->dev.params.features = saved_features;
   dev->load_hazard_frag = saved_load_hazard_frag;
   dev->buffer_alias_mem_gen = saved_alias_gen;
}

static struct hk_cmd_buffer *
make_suspended_cb(struct hk_device *dev, unsigned draws,
                  uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH],
                  bool simultaneous, VkAttachmentStoreOp depth_store_op,
                  bool depth_covered, bool cover_depth)
{
   struct hk_cmd_buffer *cb = make_single_split(dev, draws, saved_term);
   if (simultaneous)
      cb->usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   cb->render_pack.head_pass.flags = VK_RENDERING_SUSPENDING_BIT;
   cb->render_pack.tail_pass.flags = VK_RENDERING_SUSPENDING_BIT;
   cb->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].store_op = depth_store_op;
   cb->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op = depth_store_op;
   struct hk_cs *cs =
      list_first_entry(&cb->control_streams, struct hk_cs, node);
   cs->g17p_pass_ends = false;
   cs->cr.eot.partial.usc = eot_usc;
   cs->cr.eot.main.usc = eot_usc;
   agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = true;
   }
   cs->rpack_has_closing = true;
   cs->rpack_closing_eot_main.usc = eot_usc + 0x40;
   cs->rpack_closing_zls_precise = true;
   cs->rpack_closing_depth_covered = depth_covered;
   cs->rpack_closing_cover_depth = cover_depth;
   cs->rpack_closing_zls_drop_store =
      (depth_store_op == VK_ATTACHMENT_STORE_OP_DONT_CARE)
         ? VK_IMAGE_ASPECT_DEPTH_BIT
         : 0;
   cs->rpack_closing_eot_stored_mask = 0x7;
   cs->rpack_closing_eot_full_stored_mask = 0x7;
   agx_pack(&cs->rpack_closing_zls_control, ZLS_CONTROL, cfg) {
      cfg.z_load = true;
      cfg.z_store = (depth_store_op == VK_ATTACHMENT_STORE_OP_STORE);
   }
   return cb;
}

static struct hk_cmd_buffer *
make_empty_fixup_cb(struct hk_device *dev, bool is_resume,
                    VkAttachmentStoreOp depth_store_op)
{
   struct hk_cmd_buffer *cb = new_cb(dev);
   cb->render_pack.empty_resume = is_resume;
   cb->render_pack.empty_suspend = !is_resume;
   init_pass(&cb->render_pack.empty_pass);
   cb->render_pack.empty_pass.att[HK_RENDER_PACK_DEPTH].store_op =
      depth_store_op;
   return cb;
}

static void
test_single_cb_suspend_resume_close(struct hk_device *dev)
{
   /* (a) Reusable AND SIMULTANEOUS_USE suspended CB immutability:
    * submit 1 with matching empty_resume closes submit-local packet copy
    * (g17p_pass_ends=true, closing EOT, z_store=false, cover_draw.depth=true),
    * leaving original cb->cs and VDM terminate bytes 100% untouched;
    * submit 2 standalone stays unclosed; submit 3 with real drawing RESUMING
    * continuation (for non-simultaneous) packs cleanly as 2-CB run. */
   for (unsigned sim = 0; sim < 2; ++sim) {
      uint8_t saved_term[AGX_VDM_STREAM_LINK_CORE_LENGTH];
      struct hk_cmd_buffer *cb_susp =
         make_suspended_cb(dev, 4, saved_term, sim != 0,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, true);
      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct hk_cs *orig_cs =
         list_first_entry(&cb_susp->control_streams, struct hk_cs, node);
      const struct hk_cs cs_snapshot = *orig_cs;

      /* Submit 1: [cb_susp, empty_resume] -> closed 1-member packet. */
      struct vk_command_buffer *cbs1[] = {&cb_susp->vk, &fix_res->vk};
      struct vk_queue_submit sub1 = {
         .command_buffers = cbs1,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff1 = {0};
      struct hk_queue q1 = {0};
      q1.cover_inputs_ready = true;
      assert(hk_render_pack_runs(dev, &q1, &sub1, &eff1));
      assert(eff1.command_buffer_count == 1);
      struct hk_cmd_buffer *pkt1 =
         container_of(eff1.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cs *pcs1 =
         list_first_entry(&pkt1->control_streams, struct hk_cs, node);
      agx_unpack(NULL, &pcs1->cr.zls_control, ZLS_CONTROL, zc1);
      assert(pcs1->g17p_pass_ends);
      assert(pcs1->cr.eot.main.usc == eot_usc + 0x40);
      assert(!zc1.z_store && zc1.z_load);
      assert(pcs1->cover_draw.depth);
      assert(!pcs1->m5_continued_pass);
      assert(pcs1->render_pack_members == 1);
      assert(pcs1->stream_owner == cb_susp);

      /* Original CB and its VDM stream MUST remain 100% immutable! */
      assert(memcmp(orig_cs, &cs_snapshot, sizeof(*orig_cs)) == 0);
      assert(cb_susp->render_pack.linked == 0);
      assert(memcmp(cb_susp->render_pack.terminate, saved_term,
                    sizeof(saved_term)) == 0);
      cleanup_queue_rpack(&q1);

      /* Submit 2 (cross-submit): [cb_susp] alone -> stays unclosed. */
      struct vk_command_buffer *cbs2[] = {&cb_susp->vk};
      struct vk_queue_submit sub2 = {
         .command_buffers = cbs2,
         .command_buffer_count = 1,
      };
      struct vk_queue_submit eff2 = {0};
      struct hk_queue q2 = {0};
      assert(!hk_render_pack_runs(dev, &q2, &sub2, &eff2));
      assert(!orig_cs->g17p_pass_ends);
      assert(orig_cs->cr.eot.main.usc == eot_usc);
      assert(!orig_cs->cover_draw.depth);
      agx_unpack(NULL, &orig_cs->cr.zls_control, ZLS_CONTROL, zc2);
      assert(zc2.z_store && zc2.z_load);
      cleanup_queue_rpack(&q2);

      /* Submit 3: [cb_susp, cb_draw_resume] for reusable CB -> packs 2-CB run. */
      if (!sim) {
         struct hk_cmd_buffer *cb_res = make_single_split(dev, 5, NULL);
         cb_res->render_pack.head_pass.flags = VK_RENDERING_RESUMING_BIT;
         cb_res->render_pack.tail_pass.flags = VK_RENDERING_RESUMING_BIT;
         cb_res->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_DONT_CARE;
         cb_res->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_DONT_CARE;
         struct hk_cs *rcs =
            list_first_entry(&cb_res->control_streams, struct hk_cs, node);
         rcs->g17p_pass_begins = false;
         rcs->g17p_pass_ends = true;
         rcs->cr.eot.main.usc = eot_usc + 0x80;
         agx_pack(&rcs->cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_load = true;
            cfg.z_store = false;
         }
         struct vk_command_buffer *cbs3[] = {&cb_susp->vk, &cb_res->vk};
         struct vk_queue_submit sub3 = {
            .command_buffers = cbs3,
            .command_buffer_count = 2,
         };
         struct vk_queue_submit eff3 = {0};
         struct hk_queue q3 = {0};
         assert(hk_render_pack_runs(dev, &q3, &sub3, &eff3));
         assert(eff3.command_buffer_count == 1);
         struct hk_cmd_buffer *pkt3 =
            container_of(eff3.command_buffers[0], struct hk_cmd_buffer, vk);
         struct hk_cs *pcs3 =
            list_first_entry(&pkt3->control_streams, struct hk_cs, node);
         assert(pcs3->g17p_pass_ends && pcs3->render_pack_members == 2);
         assert(pcs3->cr.eot.main.usc == eot_usc + 0x80);
         assert(!orig_cs->g17p_pass_ends);
         cleanup_queue_rpack(&q3);
      }
   }

   /* (b) Read-only z32f:L-:c depth + rpack_closing_depth_covered clears both
    * z_store and z_load on the closed packet copy while leaving source intact. */
   {
      struct hk_cmd_buffer *cb_cov =
         make_suspended_cb(dev, 1, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, true, false);
      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct hk_cs *orig =
         list_first_entry(&cb_cov->control_streams, struct hk_cs, node);
      struct vk_command_buffer *cbs[] = {&cb_cov->vk, &fix_res->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 1);
      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cs *pcs =
         list_first_entry(&pkt->control_streams, struct hk_cs, node);
      agx_unpack(NULL, &pcs->cr.zls_control, ZLS_CONTROL, zc);
      assert(pcs->g17p_pass_ends && !zc.z_store && !zc.z_load);
      assert((pcs->render_pack_zls_elided_load & VK_IMAGE_ASPECT_DEPTH_BIT) !=
             0);
      agx_unpack(NULL, &orig->cr.zls_control, ZLS_CONTROL, zo);
      assert(!orig->g17p_pass_ends && zo.z_store && zo.z_load);
      cleanup_queue_rpack(&q);
   }

   /* (c) Intervening non-bridge work (compute or render CB) prevents close. */
   {
      struct hk_cmd_buffer *cb_susp =
         make_suspended_cb(dev, 3, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, false);
      struct hk_cmd_buffer *cb_cdm = new_cb(dev);
      struct hk_cs *cdm = talloc(sizeof(*cdm));
      cdm->cmd = cb_cdm;
      cdm->type = HK_CS_CDM;
      cdm->stats.cmds = 1;
      cdm->sync.kind = HK_SYNC_COMPUTE;
      cdm->sync.seq = 1;
      list_addtail(&cdm->node, &cb_cdm->control_streams);
      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);

      struct vk_command_buffer *cbs[] = {
         &cb_susp->vk, &cb_cdm->vk, &fix_res->vk,
      };
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(!hk_render_pack_runs(dev, &q, &sub, &eff));
      cleanup_queue_rpack(&q);
   }

   /* (d) Multi-CB suspended run (real_count >= 2) + empty_resume applies
    * closing EOT and ZLS control while never dropping z_load or arming
    * cover_draw.depth. */
   {
      struct hk_cmd_buffer *cb1 =
         make_suspended_cb(dev, 3, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, false);
      struct hk_cmd_buffer *cb2 =
         make_suspended_cb(dev, 4, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, true, true);
      cb2->render_pack.head_pass.flags =
         VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT;
      cb2->render_pack.tail_pass.flags =
         VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT;
      struct hk_cs *cs2 =
         list_first_entry(&cb2->control_streams, struct hk_cs, node);
      cs2->g17p_pass_begins = false;
      cs2->rpack_closing_eot_main.usc = eot_usc + 0xc0;
      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);

      struct vk_command_buffer *cbs[] = {&cb1->vk, &cb2->vk, &fix_res->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 1);
      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cs *pcs =
         list_first_entry(&pkt->control_streams, struct hk_cs, node);
      agx_unpack(NULL, &pcs->cr.zls_control, ZLS_CONTROL, zc);
      assert(pcs->g17p_pass_ends && pcs->render_pack_members == 2);
      assert(pcs->cr.eot.main.usc == eot_usc + 0xc0);
      assert(!zc.z_store && zc.z_load);
      assert(!pcs->cover_draw.depth && pcs->m5_continued_pass);
      cleanup_queue_rpack(&q);
   }

   /* (e) Multi-stream CB [prefix, tail_vdm(SUSP)] + empty_resume:
    * emits [prefix_slice, pkt], preserves sync.req, restores usc_inval_elided
    * on non-SIMULTANEOUS_USE, and refuses close on SIMULTANEOUS_USE with
    * usc_inval_elided without touching the barrier word. */
   for (unsigned sim = 0; sim < 2; ++sim) {
      const uint32_t word_plain = AGX_VDM_BARRIER_CORE_PLAIN;
      const uint32_t word_inval =
         AGX_VDM_BARRIER_CORE_PLAIN | AGX_VDM_BARRIER_CORE_USC_INVAL;
      uint32_t bar_word = word_plain;

      struct hk_cmd_buffer *cb0 = new_cb(dev);
      if (sim)
         cb0->usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
      struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 2, NULL, false);
      struct hk_cs *v_tail = add_vdm(cb0, dev->dev.chip, 3, NULL, true);
      add_pass_record(cb0, v_pref);
      add_pass_record(cb0, v_tail);
      v_tail->g17p_pass_ends = false;
      v_tail->rpack_has_closing = true;
      v_tail->rpack_closing_eot_main.usc = eot_usc + 0x40;
      v_tail->rpack_closing_zls_precise = true;
      agx_pack(&v_tail->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = true;
      }
      agx_pack(&v_tail->rpack_closing_zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = false;
      }
      v_tail->sync.usc_inval_elided = true;
      v_tail->sync.usc_inval_anchor = v_pref;
      v_tail->agx3_vdm_barrier_ptr = &bar_word;
      cb0->sync.has_usc_inval_elided = true;
      cb0->render_pack.tail = true;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.tail_pass);
      cb0->render_pack.tail_pass.flags = VK_RENDERING_SUSPENDING_BIT;
      cb0->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op =
         VK_ATTACHMENT_STORE_OP_DONT_CARE;
      const unsigned k_comp = util_logbase2(HK_SYNC_COMPUTE);
      cb0->sync.req[k_comp][HK_SYNC_VDM].cut = v_tail;
      cb0->sync.req[k_comp][HK_SYNC_VDM].prior = HK_SYNC_GFX;

      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct vk_command_buffer *cbs[] = {&cb0->vk, &fix_res->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      if (sim) {
         assert(!hk_render_pack_runs(dev, &q, &sub, &eff));
         assert(bar_word == word_plain);
         assert(v_tail->sync.usc_inval_elided);
      } else {
         assert(hk_render_pack_runs(dev, &q, &sub, &eff));
         assert(eff.command_buffer_count == 2);
         assert(bar_word == word_inval);
         assert(!v_tail->sync.usc_inval_elided);
         struct hk_cmd_buffer *pkt =
            container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
         struct hk_cs *pcs =
            list_first_entry(&pkt->control_streams, struct hk_cs, node);
         assert(pcs->g17p_pass_ends);
         assert(pkt->sync.req[k_comp][HK_SYNC_VDM].cut == pcs);
         assert((pkt->sync.req[k_comp][HK_SYNC_VDM].prior & HK_SYNC_GFX) != 0);
      }
      cleanup_queue_rpack(&q);
   }

   /* (f) step == 3 fallback: [cb1(SUSP), empty_resume, empty_suspend,
    * cb2(RESUMING, incompatible)] -> closes cb1 at empty_resume and leaves
    * empty_suspend + cb2 intact. */
   {
      struct hk_cmd_buffer *cb1 =
         make_suspended_cb(dev, 3, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, false);
      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct hk_cmd_buffer *fix_susp =
         make_empty_fixup_cb(dev, false, VK_ATTACHMENT_STORE_OP_STORE);
      struct hk_cmd_buffer *cb2 = make_single_split(dev, 4, NULL);
      cb2->render_pack.head_pass.flags = VK_RENDERING_RESUMING_BIT;
      cb2->render_pack.tail_pass.flags = VK_RENDERING_RESUMING_BIT;
      cb2->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].store_op =
         VK_ATTACHMENT_STORE_OP_STORE;
      /* Different renderArea makes cb2 incompatible with cb1, forcing step==3
       * rejection and fallback to closing cb1 with fix_res! */
      cb2->render_pack.head_pass.area.extent.width = 1024;
      fix_susp->render_pack.empty_pass.area.extent.width = 1024;
      struct hk_cs *cs2 =
         list_first_entry(&cb2->control_streams, struct hk_cs, node);
      cs2->g17p_pass_begins = false;
      cs2->cr.width = 1024;

      struct vk_command_buffer *cbs[] = {
         &cb1->vk, &fix_res->vk, &fix_susp->vk, &cb2->vk,
      };
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 4,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 3);
      struct hk_cmd_buffer *pkt1 =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cs *pcs1 =
         list_first_entry(&pkt1->control_streams, struct hk_cs, node);
      assert(pcs1->g17p_pass_ends && pcs1->render_pack_members == 1);
      assert(eff.command_buffers[1] == &fix_susp->vk);
      assert(eff.command_buffers[2] == &cb2->vk);
      cleanup_queue_rpack(&q);
   }

   /* (g) Contrasting worst-case workload: mismatched Suspend Store fixup,
    * sideband empty_resume, or missing rpack_has_closing MUST NOT close,
    * and repeated rejected submits stay O(1) with zero mutations. */
   {
      struct hk_cmd_buffer *cb_susp =
         make_suspended_cb(dev, 3, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, false);
      struct hk_cmd_buffer *bad_store_fix =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_STORE);
      struct hk_cmd_buffer *sideband_fix =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      sideband_fix->sync.host_flush_kinds = HK_SYNC_GFX;
      struct hk_cmd_buffer *good_fix =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct hk_cs *orig =
         list_first_entry(&cb_susp->control_streams, struct hk_cs, node);

      struct hk_queue q = {0};
      struct vk_queue_submit eff = {0};

      /* Mismatched storeOp fixup refused across 256 contrasting iterations. */
      struct vk_command_buffer *cbs_bad[] = {&cb_susp->vk, &bad_store_fix->vk};
      struct vk_queue_submit sub_bad = {
         .command_buffers = cbs_bad,
         .command_buffer_count = 2,
      };
      for (unsigned iter = 0; iter < 256; ++iter) {
         assert(!hk_render_pack_runs(dev, &q, &sub_bad, &eff));
         assert(!orig->g17p_pass_ends);
      }

      /* Sideband empty_resume refused. */
      struct vk_command_buffer *cbs_sb[] = {&cb_susp->vk, &sideband_fix->vk};
      struct vk_queue_submit sub_sb = {
         .command_buffers = cbs_sb,
         .command_buffer_count = 2,
      };
      assert(!hk_render_pack_runs(dev, &q, &sub_sb, &eff));
      assert(!orig->g17p_pass_ends);

      /* Missing rpack_has_closing refused. */
      orig->rpack_has_closing = false;
      struct vk_command_buffer *cbs_no[] = {&cb_susp->vk, &good_fix->vk};
      struct vk_queue_submit sub_no = {
         .command_buffers = cbs_no,
         .command_buffer_count = 2,
      };
      assert(!hk_render_pack_runs(dev, &q, &sub_no, &eff));
      assert(!orig->g17p_pass_ends);
      cleanup_queue_rpack(&q);
   }

   /* (h) Multi-member STORE -> NONE -> NONE(SUSP) + empty_resume(NONE) MUST
    * preserve earlier member's depth and stencil stores, while explicit
    * DONT_CARE and all-NONE chains drop stores cleanly. */
   for (unsigned aspect_mode = 0; aspect_mode < 2; ++aspect_mode) {
      const bool test_stencil = aspect_mode == 1;
      const unsigned slot =
         test_stencil ? HK_RENDER_PACK_STENCIL : HK_RENDER_PACK_DEPTH;

      /* Case h1: A(STORE) -> B(NONE) -> C(NONE, SUSP) + empty_resume(NONE) */
      struct hk_cmd_buffer *a = make_single_split(dev, 3, NULL);
      struct hk_cmd_buffer *b = make_single_split(dev, 3, NULL);
      struct hk_cmd_buffer *c = make_single_split(dev, 3, NULL);
      struct hk_cmd_buffer *fix =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_NONE);
      struct hk_cmd_buffer *members[3] = {a, b, c};
      for (unsigned m = 0; m < 3; ++m) {
         if (test_stencil) {
            members[m]->render_pack.head_pass.att[slot] =
               members[m]->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH];
            members[m]->render_pack.tail_pass.att[slot] =
               members[m]->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH];
         }
      }
      if (test_stencil) {
         fix->render_pack.empty_pass.att[slot] =
            fix->render_pack.empty_pass.att[HK_RENDER_PACK_DEPTH];
         fix->render_pack.empty_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_STORE;
      }
      a->render_pack.head_pass.att[slot].store_op =
         VK_ATTACHMENT_STORE_OP_STORE;
      a->render_pack.tail_pass.att[slot].store_op =
         VK_ATTACHMENT_STORE_OP_STORE;
      b->render_pack.head_pass.att[slot].store_op = VK_ATTACHMENT_STORE_OP_NONE;
      b->render_pack.tail_pass.att[slot].store_op = VK_ATTACHMENT_STORE_OP_NONE;
      c->render_pack.head_pass.att[slot].store_op = VK_ATTACHMENT_STORE_OP_NONE;
      c->render_pack.tail_pass.att[slot].store_op = VK_ATTACHMENT_STORE_OP_NONE;
      c->render_pack.head_pass.flags = VK_RENDERING_SUSPENDING_BIT;
      c->render_pack.tail_pass.flags = VK_RENDERING_SUSPENDING_BIT;
      fix->render_pack.empty_pass.att[slot].store_op =
         VK_ATTACHMENT_STORE_OP_NONE;

      struct hk_cs *ca =
         list_first_entry(&a->control_streams, struct hk_cs, node);
      struct hk_cs *cb_cs =
         list_first_entry(&b->control_streams, struct hk_cs, node);
      struct hk_cs *cc =
         list_first_entry(&c->control_streams, struct hk_cs, node);
      if (test_stencil) {
         ca->cr.stencil.buffer = UINT64_C(0x4000000);
         cb_cs->cr.stencil.buffer = UINT64_C(0x4000000);
         cc->cr.stencil.buffer = UINT64_C(0x4000000);
      }
      agx_pack(&ca->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = true;
         cfg.s_load = test_stencil;
         cfg.s_store = test_stencil;
      }
      agx_pack(&cb_cs->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = test_stencil;
         cfg.s_load = test_stencil;
         cfg.s_store = false;
      }
      cc->g17p_pass_ends = false;
      agx_pack(&cc->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = true;
         cfg.s_load = test_stencil;
         cfg.s_store = test_stencil;
      }
      cc->rpack_has_closing = true;
      cc->rpack_closing_eot_main = cc->cr.eot.main;
      cc->rpack_closing_zls_precise = true;
      cc->rpack_closing_zls_drop_store = 0; /* STORE_OP_NONE, not DONT_CARE */
      agx_pack(&cc->rpack_closing_zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = test_stencil;
         cfg.s_load = test_stencil;
         cfg.s_store = false;
      }

      struct vk_command_buffer *cbs[] = {&a->vk, &b->vk, &c->vk, &fix->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 4,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 1);
      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cs *pcs =
         list_first_entry(&pkt->control_streams, struct hk_cs, node);
      agx_unpack(NULL, &pcs->cr.zls_control, ZLS_CONTROL, zp);
      assert(pcs->g17p_pass_ends && pcs->render_pack_members == 3);
      if (test_stencil)
         assert(zp.z_store && zp.s_store);
      else
         assert(zp.z_store);
      cleanup_queue_rpack(&q);

      /* Case h2: A(NONE, SUSP) -> B(NONE, RESUMING|SUSP) + empty_resume(NONE):
       * no earlier member stored, so forced partial store drops cleanly. */
      struct hk_cmd_buffer *na =
         make_suspended_cb(dev, 3, NULL, false, VK_ATTACHMENT_STORE_OP_NONE,
                           false, false);
      struct hk_cmd_buffer *nb =
         make_suspended_cb(dev, 3, NULL, false, VK_ATTACHMENT_STORE_OP_NONE,
                           false, false);
      nb->render_pack.head_pass.flags =
         VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT;
      nb->render_pack.tail_pass.flags =
         VK_RENDERING_RESUMING_BIT | VK_RENDERING_SUSPENDING_BIT;
      struct hk_cs *cs_na =
         list_first_entry(&na->control_streams, struct hk_cs, node);
      struct hk_cs *cs_nb =
         list_first_entry(&nb->control_streams, struct hk_cs, node);
      cs_nb->g17p_pass_begins = false;
      if (test_stencil) {
         na->render_pack.head_pass.att[slot] =
            na->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH];
         na->render_pack.tail_pass.att[slot] =
            na->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH];
         nb->render_pack.head_pass.att[slot] =
            nb->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH];
         nb->render_pack.tail_pass.att[slot] =
            nb->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH];
         na->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_STORE;
         na->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_STORE;
         nb->render_pack.head_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_STORE;
         nb->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op =
            VK_ATTACHMENT_STORE_OP_STORE;
         cs_na->cr.stencil.buffer = cs_nb->cr.stencil.buffer =
            UINT64_C(0x4000000);
         agx_pack(&cs_na->cr.zls_control, ZLS_CONTROL, cfg) {
            cfg.z_load = true;
            cfg.z_store = true;
            cfg.s_load = true;
            cfg.s_store = true;
         }
         cs_nb->cr.zls_control = cs_na->cr.zls_control;
         agx_pack(&cs_na->rpack_closing_zls_control, ZLS_CONTROL, cfg) {
            cfg.z_load = true;
            cfg.z_store = true;
            cfg.s_load = true;
            cfg.s_store = false;
         }
         cs_nb->rpack_closing_zls_control = cs_na->rpack_closing_zls_control;
      }
      struct vk_command_buffer *cbs2[] = {&na->vk, &nb->vk, &fix->vk};
      struct vk_queue_submit sub2 = {
         .command_buffers = cbs2,
         .command_buffer_count = 3,
      };
      struct vk_queue_submit eff2 = {0};
      struct hk_queue q2 = {0};
      assert(hk_render_pack_runs(dev, &q2, &sub2, &eff2));
      assert(eff2.command_buffer_count == 1);
      struct hk_cmd_buffer *pkt2 =
         container_of(eff2.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cs *pcs2 =
         list_first_entry(&pkt2->control_streams, struct hk_cs, node);
      agx_unpack(NULL, &pcs2->cr.zls_control, ZLS_CONTROL, zp2);
      assert(pcs2->g17p_pass_ends && pcs2->render_pack_members == 2);
      if (test_stencil)
         assert(zp2.z_store && !zp2.s_store);
      else
         assert(!zp2.z_store);
      cleanup_queue_rpack(&q2);
   }

   /* (i) Contrasting losing workloads (agent-guidelines#27):
    *   i1: 16-stream CB whose last pass is suspended with ALL attachments STORE
    *       and no cover benefit + empty_resume -> stays on zero-slice fast path.
    *   i2: Same 16-stream all-STORE CB with speculative rpack_closing_cover_depth
    *       but cover_inputs_ready == false (pending wait) -> refused at zero
    *       slice/packet cost!
    *   i3: Same 16-stream all-STORE CB with cover_inputs_ready == true but
    *       cover proof fails at submit time (hk_cover_cs_applies_ordered() ->
    *       false) -> measures worst-case failed-evaluation slice + packet cost. */
   {
      struct hk_cmd_buffer *cb_multi = new_cb(dev);
      for (unsigned s = 0; s < 15; ++s) {
         struct hk_cs *vp = add_vdm(cb_multi, dev->dev.chip, 2, NULL, false);
         add_pass_record(cb_multi, vp);
      }
      struct hk_cs *vt = add_vdm(cb_multi, dev->dev.chip, 4, NULL, true);
      add_pass_record(cb_multi, vt);
      vt->g17p_pass_ends = false;
      vt->cr.eot.partial.usc = eot_usc;
      vt->cr.eot.main.usc = eot_usc;
      agx_pack(&vt->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = true;
      }
      vt->rpack_has_closing = true;
      vt->rpack_closing_eot_main.usc = eot_usc + 0x40;
      vt->rpack_closing_eot_drops_store = false;
      vt->rpack_closing_zls_precise = true;
      vt->rpack_closing_zls_control = vt->cr.zls_control;
      vt->rpack_closing_depth_covered = false;
      vt->rpack_closing_cover_depth = false;
      cb_multi->render_pack.tail = true;
      cb_multi->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb_multi->render_pack.tail_pass);
      cb_multi->render_pack.tail_pass.flags = VK_RENDERING_SUSPENDING_BIT;
      cb_multi->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op =
         VK_ATTACHMENT_STORE_OP_STORE;

      struct hk_cmd_buffer *fix_store =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_STORE);
      struct vk_command_buffer *cbs[] = {&cb_multi->vk, &fix_store->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};

      /* i1: all-STORE losing input (benefit gate refuses). */
      struct timespec t0, t1;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      for (unsigned iter = 0; iter < 256; ++iter) {
         assert(!hk_render_pack_runs(dev, &q, &sub, &eff));
         assert(q.rpack.packets == NULL);
         assert(q.rpack.slices == NULL);
      }
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ns_all_store =
         ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) /
         256.0;

      /* i2: speculative rpack_closing_cover_depth with cover_inputs_ready=false
       * (pending external/host wait) -> benefit gate refuses with 0 slices/packets. */
      vt->rpack_closing_cover_depth = true;
      q.cover_inputs_ready = false;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      for (unsigned iter = 0; iter < 256; ++iter) {
         assert(!hk_render_pack_runs(dev, &q, &sub, &eff));
         assert(q.rpack.packets == NULL);
         assert(q.rpack.slices == NULL);
      }
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ns_wait_blocked =
         ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) /
         256.0;

      /* i3: speculative rpack_closing_cover_depth with cover_inputs_ready=true
       * but failed submit-time cover evaluation -> measures slice + packet cost. */
      q.cover_inputs_ready = true;
      /* Warm scratch buffers once (steady-state reuse), then time 256 submits. */
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 2);
      clock_gettime(CLOCK_MONOTONIC, &t0);
      for (unsigned iter = 0; iter < 256; ++iter) {
         assert(hk_render_pack_runs(dev, &q, &sub, &eff));
         assert(eff.command_buffer_count == 2);
         struct hk_cmd_buffer *pkt =
            container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
         struct hk_cs *pcs =
            list_first_entry(&pkt->control_streams, struct hk_cs, node);
         assert(pcs->cover_draw.depth);
         const char *miss = NULL;
         /* Cover draw has empty/invalid proof inputs so submit-time eval fails. */
         assert(!hk_cover_cs_applies_ordered(
            pcs, q.cover_inputs_ready, (struct hk_cover_order){0}, &miss));
      }
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ns_cover_fail =
         ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) /
         256.0;

      /* Baseline proxy: exact same 16-stream CB paired with a non-matching
       * empty_resume (width mismatch -> never considers single close). */
      fix_store->render_pack.empty_pass.area.extent.width = 1024;
      clock_gettime(CLOCK_MONOTONIC, &t0);
      for (unsigned iter = 0; iter < 256; ++iter) {
         assert(!hk_render_pack_runs(dev, &q, &sub, &eff));
      }
      clock_gettime(CLOCK_MONOTONIC, &t1);
      const double ns_baseline =
         ((double)(t1.tv_sec - t0.tv_sec) * 1e9 + (double)(t1.tv_nsec - t0.tv_nsec)) /
         256.0;

      if (dev->dev.chip == AGX_CHIP_G17P) {
         printf("  [bench %s] 16-stream losing inputs (256x): all-STORE=%.1f ns/submit (0 slices), "
                "cover+wait-blocked=%.1f ns/submit (0 slices), cover-eval-fail=%.1f ns/submit (1 slice+1 pkt), "
                "mismatch-baseline=%.1f ns/submit\n",
                agx_chip_name(dev->dev.chip), ns_all_store, ns_wait_blocked,
                ns_cover_fail, ns_baseline);
      }
      cleanup_queue_rpack(&q);
   }

   /* (j) G17P compressed storage-decompression attachment refusal vs allowed
    * uncompressed EOT. */
   {
      struct hk_cmd_buffer *cb_st =
         make_suspended_cb(dev, 3, NULL, false,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, false);
      struct hk_cmd_buffer *fix_st =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      cb_st->render_pack.tail_pass.att[0].g17p_storage_decomp = true;
      cb_st->render_pack.tail_pass.att[0].g17p_uncompressed_eot = false;
      fix_st->render_pack.empty_pass.att[0].g17p_storage_decomp = true;
      fix_st->render_pack.empty_pass.att[0].g17p_uncompressed_eot = false;

      struct vk_command_buffer *cbs[] = {&cb_st->vk, &fix_st->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(!hk_render_pack_runs(dev, &q, &sub, &eff));

      cb_st->render_pack.tail_pass.att[0].g17p_uncompressed_eot = true;
      fix_st->render_pack.empty_pass.att[0].g17p_uncompressed_eot = true;
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 1);
      cleanup_queue_rpack(&q);
   }

   /* (k) Multi-stream prefix slice retains cover-pending eligibility
    * (!stream_owner || render_pack_members <= 1) and preserves a tail sync.req
    * cut targeting a prefix stream. */
   {
      const unsigned k_comp = util_logbase2(HK_SYNC_COMPUTE);
      struct hk_cmd_buffer *cb0 = new_cb(dev);
      struct hk_cs *v_pref = add_vdm(cb0, dev->dev.chip, 2, NULL, false);
      struct hk_cs *v_tail = add_vdm(cb0, dev->dev.chip, 3, NULL, true);
      v_pref->cover_draw.depth = true;
      add_pass_record(cb0, v_pref);
      add_pass_record(cb0, v_tail);
      v_tail->g17p_pass_ends = false;
      v_tail->rpack_has_closing = true;
      v_tail->rpack_closing_eot_main.usc = eot_usc + 0x40;
      v_tail->rpack_closing_zls_precise = true;
      agx_pack(&v_tail->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = true;
      }
      agx_pack(&v_tail->rpack_closing_zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = true;
         cfg.z_store = false;
      }
      cb0->render_pack.tail = true;
      cb0->render_pack.tail_dep = HK_M5_MERGE_DEP_LOCAL;
      init_pass(&cb0->render_pack.tail_pass);
      cb0->render_pack.tail_pass.flags = VK_RENDERING_SUSPENDING_BIT;
      cb0->render_pack.tail_pass.att[HK_RENDER_PACK_DEPTH].store_op =
         VK_ATTACHMENT_STORE_OP_DONT_CARE;
      /* Tail requirement names prefix stream v_pref directly. */
      cb0->sync.req[k_comp][HK_SYNC_VDM].cut = v_pref;
      cb0->sync.req[k_comp][HK_SYNC_VDM].prior = HK_SYNC_GFX;

      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct vk_command_buffer *cbs[] = {&cb0->vk, &fix_res->vk};
      struct vk_queue_submit sub = {
         .command_buffers = cbs,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit eff = {0};
      struct hk_queue q = {0};
      assert(hk_render_pack_runs(dev, &q, &sub, &eff));
      assert(eff.command_buffer_count == 2);
      struct hk_cmd_buffer *pref_slice =
         container_of(eff.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cmd_buffer *pkt =
         container_of(eff.command_buffers[1], struct hk_cmd_buffer, vk);
      struct hk_cs *pref_cs =
         list_first_entry(&pref_slice->control_streams, struct hk_cs, node);
      assert(pref_cs->stream_owner == cb0);
      assert(pref_cs->render_pack_members == 0);
      assert(pref_cs->cover_draw.depth);
      assert((pkt->sync.req[k_comp][HK_SYNC_VDM].prior & HK_SYNC_GFX) != 0);
      cleanup_queue_rpack(&q);
   }

   /* (l) Cross-submit (Submit 1 = [cb_susp], Submit 2 = [empty_resume]) AND
    * concurrent two-queue SIMULTANEOUS_USE submits stay isolated and sound. */
   {
      struct hk_cmd_buffer *cb_sim =
         make_suspended_cb(dev, 4, NULL, true,
                           VK_ATTACHMENT_STORE_OP_DONT_CARE, false, false);
      struct hk_cmd_buffer *fix_res =
         make_empty_fixup_cb(dev, true, VK_ATTACHMENT_STORE_OP_DONT_CARE);
      struct hk_cs *orig =
         list_first_entry(&cb_sim->control_streams, struct hk_cs, node);
      const struct hk_cs snap = *orig;

      /* Cross-submit: submit 1 [cb_sim], submit 2 [fix_res]. */
      struct hk_queue q_cross = {0};
      struct vk_command_buffer *c1[] = {&cb_sim->vk};
      struct vk_command_buffer *c2[] = {&fix_res->vk};
      struct vk_queue_submit s1 = {.command_buffers = c1, .command_buffer_count = 1};
      struct vk_queue_submit s2 = {.command_buffers = c2, .command_buffer_count = 1};
      struct vk_queue_submit e1 = {0}, e2 = {0};
      assert(!hk_render_pack_runs(dev, &q_cross, &s1, &e1));
      assert(!hk_render_pack_runs(dev, &q_cross, &s2, &e2));
      assert(memcmp(orig, &snap, sizeof(*orig)) == 0);
      cleanup_queue_rpack(&q_cross);

      /* Two independent queues concurrently holding closed submit-local packets
       * from the SAME SIMULTANEOUS_USE command buffer. */
      struct hk_queue qa = {0}, qb = {0};
      struct vk_command_buffer *pair[] = {&cb_sim->vk, &fix_res->vk};
      struct vk_queue_submit sub = {
         .command_buffers = pair,
         .command_buffer_count = 2,
      };
      struct vk_queue_submit ea = {0}, eb = {0};
      assert(hk_render_pack_runs(dev, &qa, &sub, &ea));
      assert(hk_render_pack_runs(dev, &qb, &sub, &eb));
      assert(ea.command_buffer_count == 1 && eb.command_buffer_count == 1);
      struct hk_cmd_buffer *pa =
         container_of(ea.command_buffers[0], struct hk_cmd_buffer, vk);
      struct hk_cmd_buffer *pb =
         container_of(eb.command_buffers[0], struct hk_cmd_buffer, vk);
      assert(pa != pb && pa != cb_sim && pb != cb_sim);
      struct hk_cs *pcs_a =
         list_first_entry(&pa->control_streams, struct hk_cs, node);
      struct hk_cs *pcs_b =
         list_first_entry(&pb->control_streams, struct hk_cs, node);
      assert(pcs_a->g17p_pass_ends && pcs_b->g17p_pass_ends);
      assert(memcmp(orig, &snap, sizeof(*orig)) == 0);
      cleanup_queue_rpack(&qa);
      cleanup_queue_rpack(&qb);
   }
}

int
main(void)
{
   test_ctx = ralloc_context(NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(fake_views); ++i)
      fake_views[i] = talloc(64);

   static const enum agx_chip chips[] = {
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      struct hk_device dev;
      init_dev(&dev, chips[i]);
      test_prefix_slice_oom(&dev);
      test_middle_slice_oom(&dev);
      test_inter_run_suffix_slice_oom(&dev);
      test_trailing_suffix_slice_oom(&dev);
      test_overflow_stamp_carrier(&dev);
      test_first_member_stamp_has_slot(&dev);
      test_last_member_stamp_has_slot(&dev);
      test_lead_ts_detach_submit_and_render_pack(&dev);
      test_timestamp_only_cb_intervening_pack(&dev);
      test_barrier_chain(&dev);
      test_restore_usc_inval_on_commit(&dev);
      test_prefix_slice_stale_alias_restores_usc_inval(&dev);
      test_single_cb_suspend_resume_close(&dev);
      test_scissor_dbias_table_merge(chips[i]);
   }
   test_scissor_dbias_table_merge(AGX_CHIP_G13G);

   ralloc_free(test_ctx);
   puts("PASS hk_render_pack_slice_oom");
   return 0;
}
