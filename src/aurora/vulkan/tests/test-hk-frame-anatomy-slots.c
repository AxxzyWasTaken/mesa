/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 *
 * The timestamp slots of the frame anatomy, driven through its entry points.
 *
 * A sampled submission takes one slot per command and gives it back once its
 * queue has completed it. More commands can be in flight than there are slots,
 * and queues complete in any order: a slot must come back exactly once, and
 * only after the timestamps in it have been read.
 */
#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xf86drm.h>

#include "agx_bo.h"
#include "agx_device.h"

/* Stand in for the kernel. */
#define TS_HANDLE 77
#define QUEUES    3

static uint64_t progress[QUEUES + 1]; /* by syncobj */
static unsigned queries, waits;
static uint64_t ts_mem[256 * 1024 / 8];
static struct agx_bo ts_bo;

static struct agx_bo *
fake_bo_create(void)
{
   return &ts_bo;
}

static int
fake_bind_timestamps(uint32_t *handle)
{
   *handle = TS_HANDLE;
   return 0;
}

static int
fake_syncobj_query(const uint32_t *handles, uint64_t *points)
{
   queries++;
   *points = progress[handles[0]];
   return 0;
}

static int
fake_syncobj_wait(void)
{
   waits++;
   return 0;
}

#define agx_bo_create(...)                 fake_bo_create()
#define agx_bo_map(bo)                     ((void *)ts_mem)
#define agx_bo_unreference(...)            ((void)0)
#define agx_bind_timestamps(dev, bo, out)  fake_bind_timestamps(out)
#define drmSyncobjQuery(fd, h, p, n)       fake_syncobj_query(h, p)
#define drmSyncobjTimelineWait(fd, h, p, ...) ((void)(p), fake_syncobj_wait())
#include "hk_frame_anatomy.c"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

void *
hk_cmd_buffer_emit_cs_jump(struct hk_cmd_buffer *cmd, void *current,
                           uint64_t target, bool vdm)
{
   return current;
}

void
hk_cmd_buffer_move_sparse_sites(struct hk_cmd_buffer *cmd,
                                const void *from, const void *from_end,
                                uint8_t *to, size_t skip)
{
}

bool
hk_drm_attachment_set_add(struct hk_drm_attachment_set *set,
                          uint64_t pointer, uint64_t size)
{
   return true;
}

static struct hk_device *dev;
static struct hk_queue *queues[QUEUES];
static char log_path[] = "/tmp/hk-frame-anatomy-slots-XXXXXX";

#define SLOTS (sizeof(ts_mem) / (HK_FA_STAMPS * sizeof(uint64_t)))

/* The queue and the point that will write each slot, 0 when nobody does. */
static struct {
   unsigned queue;
   uint64_t point;
} writer[SLOTS];

struct submission {
   struct hk_frame_anatomy_submit *s;
   unsigned count, slots;
   uint32_t first_slot;
};

/* The commands of a submission, without its end. */
static struct submission
begin(unsigned q, unsigned count)
{
   struct submission sub = {.count = count};
   sub.s = hk_frame_anatomy_begin_submit(dev, queues[q], count);
   CHECK(sub.s);
   const uint64_t point = queues[q]->drm.timeline_value + 1;

   for (unsigned i = 0; i < count; ++i) {
      struct hk_cs cs = {.type = HK_CS_CDM};
      struct drm_asahi_cmd_compute c = {0};
      hk_frame_anatomy_compute(sub.s, dev, &cs, &c, 0, i, 0);
      if (!c.ts.end.handle)
         continue;

      CHECK(c.ts.start.handle == TS_HANDLE && c.ts.end.handle == TS_HANDLE);
      const uint32_t slot =
         c.ts.start.offset / (HK_FA_STAMPS * sizeof(uint64_t));
      CHECK(slot < SLOTS);
      /* The slot's last user must have completed and been read. */
      CHECK(!writer[slot].point);
      writer[slot].queue = q;
      writer[slot].point = point;
      if (!sub.slots++)
         sub.first_slot = slot;
   }
   return sub;
}

static void
end(unsigned q, struct submission sub)
{
   queues[q]->drm.timeline_value++;
   hk_frame_anatomy_end_submit(sub.s, dev, queues[q], VK_SUCCESS);
}

static struct submission
submit(unsigned q, unsigned count)
{
   struct submission sub = begin(q, count);
   end(q, sub);
   return sub;
}

/* The queue has run everything submitted to it. */
static void
complete(unsigned q)
{
   const uint32_t syncobj = queues[q]->drm.syncobj;
   progress[syncobj] = queues[q]->drm.timeline_value;
   for (unsigned i = 0; i < SLOTS; ++i) {
      if (writer[i].point && writer[i].queue == q &&
          writer[i].point <= progress[syncobj]) {
         ts_mem[i * HK_FA_STAMPS] = 1000000ull * (q + 1) + writer[i].point;
         ts_mem[i * HK_FA_STAMPS + 1] = 2000000ull * (q + 1) + writer[i].point;
         writer[i].point = 0;
      }
   }
}

/* A submission without commands reads back what has completed. */
static void
read_back(void)
{
   queries = 0;
   hk_frame_anatomy_end_submit(hk_frame_anatomy_begin_submit(dev, queues[0], 0),
                               dev, queues[0], VK_SUCCESS);
}

/* The number of log lines with the timestamps of (queue, point). */
static unsigned
logged(unsigned q, uint64_t point)
{
   char want[64], line[2048];
   unsigned n = 0;
   snprintf(want, sizeof(want), " ts_ns=%llu,%llu ",
            1000000ull * (q + 1) + point, 2000000ull * (q + 1) + point);
   FILE *f = fopen(log_path, "r");
   CHECK(f);
   while (fgets(line, sizeof(line), f))
      n += line[0] == 'C' && strstr(line, want) != NULL;
   fclose(f);
   return n;
}

static void
open_log(void)
{
   memset(ts_mem, 0, sizeof(ts_mem));
   memset(writer, 0, sizeof(writer));
   CHECK(truncate(log_path, 0) == 0);
   for (unsigned q = 0; q < QUEUES; ++q) {
      queues[q]->drm.timeline_value = 0;
      progress[queues[q]->drm.syncobj] = 0;
   }
   hk_frame_anatomy_init(dev);
   CHECK(dev->frame_anatomy);
}

/* More commands than slots, several times over. The commands left without a
 * slot must not take one back. */
static void
test_exhaustion(void)
{
   open_log();
   for (unsigned round = 0; round < 4; ++round) {
      CHECK(submit(0, SLOTS + 100).slots == SLOTS);
      CHECK(submit(0, 7).slots == 0);
      complete(0);
      struct submission after = submit(0, 7);
      CHECK(after.slots == 7);
      CHECK(logged(0, queues[0]->drm.timeline_value - 2) == SLOTS);
      complete(0);
      read_back();
      CHECK(logged(0, queues[0]->drm.timeline_value) == 7);
   }
   hk_frame_anatomy_finish(dev);
}

/* One queue does not get anywhere while another submits and completes more
 * than all slots. */
static void
test_stalled_queue(void)
{
   open_log();
   CHECK(submit(1, 5).slots == 5);
   for (unsigned i = 0; i < 40; ++i) {
      CHECK(submit(0, SLOTS / 16).slots == SLOTS / 16);
      complete(0);
   }
   read_back();
   CHECK(logged(0, 40) == SLOTS / 16);
   CHECK(logged(1, 1) == 0);
   complete(1);
   read_back();
   CHECK(logged(1, 1) == 5);
   hk_frame_anatomy_finish(dev);
}

/* Two threads fill their submissions at the same time and the one that began
 * last ends, and completes, first. A third queue then takes every slot that is
 * left. begin() checks that it gets none that is still to be written. */
static void
test_overlapping_submissions(void)
{
   open_log();
   for (unsigned i = 0; i < 50; ++i) {
      struct submission a = begin(0, 60), b = begin(1, 90);
      CHECK(a.slots == 60 && b.slots == 90);
      end(1, b);
      complete(1);
      read_back();
      CHECK(submit(2, SLOTS - 60).slots == SLOTS - 60);
      end(0, a);
      complete(2);
      complete(0);
   }
   read_back();
   CHECK(logged(0, 50) == 60);
   CHECK(logged(1, 50) == 90);
   CHECK(logged(2, 50) == SLOTS - 60);
   hk_frame_anatomy_finish(dev);
}

/* Reading back asks the kernel once per queue, however the records of the
 * queues alternate and however many are not done. */
static void
test_query_count(void)
{
   open_log();
   for (unsigned i = 0; i < 100; ++i) {
      for (unsigned q = 0; q < QUEUES; ++q)
         submit(q, 2);
   }
   read_back();
   CHECK(queries == QUEUES);
   complete(1);
   read_back();
   CHECK(queries == QUEUES);
   CHECK(logged(1, 1) == 2 && logged(1, 100) == 2);
   read_back();
   CHECK(queries == QUEUES - 1);
   hk_frame_anatomy_finish(dev);
}

/* The slots of a submission that failed come back without completing, but
 * last: a part of it may have reached the GPU. */
static void
test_failed_submission(void)
{
   open_log();
   struct submission failed = begin(0, 10);
   CHECK(failed.slots == 10);
   for (unsigned i = 0; i < 10; ++i)
      writer[failed.first_slot + i].point = 0;
   hk_frame_anatomy_end_submit(failed.s, dev, queues[0], VK_ERROR_DEVICE_LOST);
   struct submission next = submit(1, SLOTS - 10);
   CHECK(next.slots == SLOTS - 10);
   CHECK(next.first_slot == failed.first_slot + 10);
   struct submission last = submit(2, 11);
   CHECK(last.slots == 10 && last.first_slot == failed.first_slot);
   hk_frame_anatomy_finish(dev);
}

/* Edge stamps are written after packing. Legacy renders end at ts_frag,
 * even when another command immediately follows them in the payload.
 */
static void
test_render_edges(void)
{
   open_log();
   dev->frame_anatomy->ts_mode = HK_FA_TS_EDGES;
   dev->frame_anatomy->render_end_copies = true;
   const size_t legacy =
      offsetof(struct drm_asahi_cmd_render, bg_eot_rsrc_spec_hi);
   const size_t full = sizeof(struct drm_asahi_cmd_render);
   const size_t sizes[] = {legacy - 1, legacy, full};

   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      struct {
         struct drm_asahi_cmd_header h;
         struct drm_asahi_cmd_render r;
      } p = {
         .h = {.cmd_type = DRM_ASAHI_CMD_RENDER,
               .size = sizes[i],
               .vdm_barrier = 7},
         .r.ts_frag.end.handle = 123,
      };
      struct hk_frame_anatomy_submit *s =
         hk_frame_anatomy_begin_submit(dev, queues[0], 1);
      CHECK(s);
      struct hk_frame_anatomy_rec *rec = hk_fa_new_rec(s, dev, 'R', 0);
      CHECK(rec);
      hk_frame_anatomy_prepare(s, dev, &p, sizeof(p));
      hk_frame_anatomy_note_barriers(s, &p, 0, sizeof(p));

      const bool valid = sizes[i] >= legacy;
      CHECK(rec->barriers_known == valid);
      CHECK(!valid || rec->vdm_barrier == 7);
      CHECK(p.r.ts_vtx.start.handle == (valid ? TS_HANDLE : 0));
      CHECK(p.r.ts_vtx.end.handle == (valid ? TS_HANDLE : 0));
      CHECK(p.r.ts_frag.start.handle == (valid ? TS_HANDLE : 0));
      CHECK(p.r.ts_frag.end.handle == 123);
      CHECK(p.r.ts_frag_end_copies[0].handle ==
            (sizes[i] == full ? TS_HANDLE : 0));
      hk_frame_anatomy_end_submit(s, dev, queues[0], VK_SUCCESS);
   }
   hk_frame_anatomy_finish(dev);
}

/* At device destruction every record is written, those that never completed
 * too. A queue that is stuck is waited for once, not once per record. */
static void
test_finish(void)
{
   open_log();
   CHECK(submit(0, 3).slots == 3);
   complete(0);
   for (unsigned i = 0; i < 5; ++i)
      CHECK(submit(1, 4).slots == 4);
   waits = 0;
   hk_frame_anatomy_finish(dev);
   CHECK(waits == 1); /* queue 0 was read back when queue 1 submitted */
   CHECK(logged(0, 1) == 3);

   char line[2048];
   unsigned unfinished = 0;
   FILE *f = fopen(log_path, "r");
   CHECK(f);
   while (fgets(line, sizeof(line), f))
      unfinished += strstr(line, "(not retired at device destruction)") != NULL;
   fclose(f);
   CHECK(unfinished == 5 * 4);
}

int
main(void)
{
   const int fd = mkstemp(log_path);
   CHECK(fd >= 0);
   close(fd);
   unsetenv("BRL_FRAME_ANATOMY");
   unsetenv("BRL_FRAME_ANATOMY_EVERY");
   unsetenv("BRL_FRAME_ANATOMY_TS");
   setenv("HK_FRAME_ANATOMY", log_path, 1);
   setenv("HK_FRAME_ANATOMY_EVERY", "1", 1);
   setenv("HK_FRAME_ANATOMY_TS", "all", 1);

   dev = calloc(1, sizeof(*dev));
   CHECK(dev);
   dev->dev.user_timestamp_to_ns.num = 1;
   dev->dev.user_timestamp_to_ns.den = 1;
   for (unsigned q = 0; q < QUEUES; ++q) {
      queues[q] = calloc(1, sizeof(*queues[q]));
      CHECK(queues[q]);
      queues[q]->drm.syncobj = q + 1;
   }

   test_exhaustion();
   test_stalled_queue();
   test_overlapping_submissions();
   test_query_count();
   test_failed_submission();
   test_render_edges();
   test_finish();

   for (unsigned q = 0; q < QUEUES; ++q)
      free(queues[q]);
   free(dev);
   unlink(log_path);
   printf("hk frame anatomy slots: ok\n");
   return 0;
}
