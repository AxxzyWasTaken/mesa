/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for Borealis CPU submission hotspots:
 * 1. hk_g17p_vdm_lookup() 4-entry VDM span MRU and stream/main BO cache across
 *    recording (bind=true), non-simultaneous submit (bind=false), and
 *    SIMULTANEOUS_USE read-only submit paths.
 */

#undef NDEBUG
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../hk_cmd_draw.c"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct submit_cpu_fixture {
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
};

static void
fixture_init(struct submit_cpu_fixture *f)
{
   memset(f, 0, sizeof(*f));
   f->pdev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.dev.chip = AGX_CHIP_G17P;
   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);

   f->pool.vk.base.type = VK_OBJECT_TYPE_COMMAND_POOL;
   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();

   f->cmd.vk.base.type = VK_OBJECT_TYPE_COMMAND_BUFFER;
   f->cmd.vk.base.device = &f->dev.vk;
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&f->cmd.control_streams);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.streams.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.vdm.bos);
}

static void
test_vdm_lookup_caches(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* Six distinct VDM slab spans leased by the command buffer. */
   struct hk_vdm_allocation allocs[6];
   memset(allocs, 0, sizeof(allocs));
   for (unsigned i = 0; i < ARRAY_SIZE(allocs); ++i) {
      allocs[i].addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x100000000) +
                       (uint64_t)i * 0x10000;
      allocs[i].size = 0x4000;
      allocs[i].alias = AGX_G17P_VDM_ALIAS_BASE + (uint64_t)i * 0x4000;
      list_addtail(&allocs[i].link, &f.cmd.vdm_allocations);
   }

   /* Three disjoint stream/main BOs: two inside the direct payload aperture
    * and one above AGX_G17P_VDM_USER_LIMIT with a low alias. */
   struct hk_cmd_bo stream_bo0 = {
      .addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x40000000),
      .size = 0x10000,
      .stream_only = true,
   };
   struct hk_cmd_bo stream_bo1 = {
      .addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x40010000),
      .size = 0x10000,
      .stream_only = true,
   };
   struct hk_cmd_bo high_main_bo = {
      .addr = AGX_G17P_VDM_USER_LIMIT + UINT64_C(0x200000),
      .size = 0x20000,
      .g17p_vdm_alias = AGX_G17P_VDM_ALIAS_BASE + UINT64_C(0x100000),
   };
   list_addtail(&stream_bo0.link, &f.cmd.uploader.main.bos);
   list_addtail(&stream_bo1.link, &f.cmd.uploader.main.bos);
   list_addtail(&high_main_bo.link, &f.cmd.uploader.main.bos);
   f.cmd.uploader.streams.current_bo = &stream_bo1;
   f.cmd.uploader.main.current_bo = &high_main_bo;

   /* Record-time lookups (bind=true) populate the 4-entry VDM span MRU. */
   for (unsigned i = 0; i < 4; ++i) {
      const uint64_t off = 0x100 + i * 0x40;
      const uint64_t got = hk_g17p_vdm_compact(&f.cmd, allocs[i].addr + off);
      const uint64_t expect =
         (allocs[i].alias + off) - AGX_G17P_VDM_USER_BASE;
      CHECK(got == expect);
   }
   CHECK(f.cmd.g17p_vdm_last_allocation == &allocs[3]);
   CHECK(f.cmd.g17p_vdm_recent_allocations[0] == &allocs[2]);
   CHECK(f.cmd.g17p_vdm_recent_allocations[1] == &allocs[1]);
   CHECK(f.cmd.g17p_vdm_recent_allocations[2] == &allocs[0]);

   /* Alternating between stream BOs, high main BO, and VDM spans keeps all
    * 4 VDM spans cached while populating the BO cache separately. */
   for (unsigned iter = 0; iter < 8; ++iter) {
      const unsigned idx = iter & 3;
      const uint64_t off = 0x80 + iter * 16;

      CHECK(hk_g17p_vdm_compact(&f.cmd, stream_bo1.addr + off) ==
            (stream_bo1.addr + off) - AGX_G17P_VDM_USER_BASE);
      CHECK(hk_g17p_vdm_compact(&f.cmd, stream_bo0.addr + off) ==
            (stream_bo0.addr + off) - AGX_G17P_VDM_USER_BASE);
      CHECK(hk_g17p_vdm_compact(&f.cmd, high_main_bo.addr + off) ==
            (high_main_bo.g17p_vdm_alias + off) - AGX_G17P_VDM_USER_BASE);

      const uint64_t vdm_got =
         hk_g17p_vdm_compact(&f.cmd, allocs[idx].addr + off);
      CHECK(vdm_got == (allocs[idx].alias + off) - AGX_G17P_VDM_USER_BASE);
      CHECK(f.cmd.g17p_vdm_last_allocation == &allocs[idx]);
   }
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == &high_main_bo);
   CHECK(f.cmd.g17p_vdm_recent_bos[1] == &stream_bo0);
   CHECK(f.cmd.g17p_vdm_recent_bos[2] == &stream_bo1);

   /* Non-SIMULTANEOUS_USE submit lookups (bind=false) update the MRU cleanly
    * when translating spans outside the current 4-entry set. */
   CHECK(!(f.cmd.usage_flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT));
   const uint64_t alias4 = hk_g17p_vdm_alias(&f.cmd, allocs[4].addr + 0x200);
   CHECK(alias4 == allocs[4].alias + 0x200);
   CHECK(f.cmd.g17p_vdm_last_allocation == &allocs[4]);

   const uint64_t stream_alias =
      hk_g17p_vdm_alias(&f.cmd, stream_bo0.addr + 0x40);
   CHECK(stream_alias == stream_bo0.addr + 0x40);
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == &stream_bo0);

   /* SIMULTANEOUS_USE submit lookups (bind=false) must stay strictly read-only
    * while still translating spans and BOs accurately. */
   f.cmd.usage_flags |= VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   struct hk_vdm_allocation *saved_last = f.cmd.g17p_vdm_last_allocation;
   struct hk_vdm_allocation *saved_recent[3];
   memcpy(saved_recent, f.cmd.g17p_vdm_recent_allocations, sizeof(saved_recent));
   struct hk_cmd_bo *saved_bos[4];
   memcpy(saved_bos, f.cmd.g17p_vdm_recent_bos, sizeof(saved_bos));

   CHECK(hk_g17p_vdm_alias(&f.cmd, allocs[5].addr + 0x300) ==
         allocs[5].alias + 0x300);
   CHECK(hk_g17p_vdm_alias(&f.cmd, stream_bo1.addr + 0x80) ==
         stream_bo1.addr + 0x80);
   CHECK(hk_g17p_vdm_alias(&f.cmd, high_main_bo.addr + 0x100) ==
         high_main_bo.g17p_vdm_alias + 0x100);

   CHECK(f.cmd.g17p_vdm_last_allocation == saved_last);
   CHECK(memcmp(f.cmd.g17p_vdm_recent_allocations, saved_recent,
                sizeof(saved_recent)) == 0);
   CHECK(memcmp(f.cmd.g17p_vdm_recent_bos, saved_bos, sizeof(saved_bos)) == 0);

   printf("PASS test_vdm_lookup_caches\n");
}

int
main(void)
{
   test_vdm_lookup_caches();
   return 0;
}
