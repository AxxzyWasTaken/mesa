/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for Borealis CPU submission hotspots:
 * 1. hk_g17p_vdm_lookup() 4-entry VDM span MRU and stream/main BO cache across
 *    recording (bind=true), non-simultaneous submit (bind=false), and
 *    SIMULTANEOUS_USE read-only submit paths.
 * 2. hk_update_fast_linked() 4-entry per-stage MRU cache avoiding lock-free
 *    table lookups when alternating between 2..4 pipelines or variants.
 * 3. hk_vs_link_key_build() fused single-pass attribute key builder bit-for-bit
 *    equivalence across alignment, robustness, sparse masks, and legacy VB
 *    unaligned-slot cases.
 * 4. hk_uvs_fs_masks() one link key per placement of the varyings, and
 *    hk_fast_link_vs_uvs_stale() never answering from outdated masks.
 */

/* Match the NIR library's build mode when including hk_cmd_draw.c.
 * CHECK below still evaluates every test in release builds. */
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

static void
test_vdm_lookup_compact_first(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* With no VDM slab allocations leased, direct-aperture addresses take the
    * O(1) compact-first fast path without touching BO caches, while addresses
    * above AGX_G17P_VDM_USER_LIMIT still resolve through BO aliases. */
   CHECK(list_is_empty(&f.cmd.vdm_allocations));
   struct hk_cmd_bo low_bo = {
      .addr = AGX_G17P_VDM_USER_BASE + UINT64_C(0x20000000),
      .size = 0x10000,
      .stream_only = true,
   };
   struct hk_cmd_bo high_bo = {
      .addr = AGX_G17P_VDM_USER_LIMIT + UINT64_C(0x400000),
      .size = 0x20000,
      .g17p_vdm_alias = AGX_G17P_VDM_ALIAS_BASE + UINT64_C(0x200000),
   };
   list_addtail(&low_bo.link, &f.cmd.uploader.streams.bos);
   list_addtail(&high_bo.link, &f.cmd.uploader.main.bos);
   f.cmd.uploader.streams.current_bo = &low_bo;
   f.cmd.uploader.main.current_bo = &high_bo;

   for (unsigned i = 0; i < 4; ++i) {
      const uint64_t addr = low_bo.addr + i * 0x100;
      CHECK(hk_g17p_vdm_compact(&f.cmd, addr) == addr - AGX_G17P_VDM_USER_BASE);
      CHECK(hk_g17p_vdm_alias(&f.cmd, addr) == addr);
   }
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == NULL);

   /* High-VA BO outside direct aperture still translates via alias + caches BO. */
   const uint64_t hi_addr = high_bo.addr + 0x180;
   CHECK(hk_g17p_vdm_compact(&f.cmd, hi_addr) ==
         (high_bo.g17p_vdm_alias + 0x180) - AGX_G17P_VDM_USER_BASE);
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == &high_bo);
   CHECK(hk_g17p_vdm_alias(&f.cmd, hi_addr + 0x40) ==
         high_bo.g17p_vdm_alias + 0x1c0);

   /* Unaligned address inside direct aperture MUST fail the compact-inline
    * 4-byte alignment check and return 0 (never falsely bypass alignment). */
   const uint64_t unaligned = low_bo.addr + 0x101;
   CHECK(hk_g17p_vdm_alias(&f.cmd, unaligned) == 0);

   /* SIMULTANEOUS_USE keeps bind=false lookups strictly read-only on BO caches. */
   memset(f.cmd.g17p_vdm_recent_bos, 0, sizeof(f.cmd.g17p_vdm_recent_bos));
   f.cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   CHECK(hk_g17p_vdm_alias(&f.cmd, hi_addr + 0x80) ==
         high_bo.g17p_vdm_alias + 0x200);
   CHECK(f.cmd.g17p_vdm_recent_bos[0] == NULL);

   printf("PASS test_vdm_lookup_compact_first\n");
}

static void
seed_fast_link_variant(struct hk_shader *shader,
                       struct hk_linked_shader *linked, const void *key,
                       size_t key_size)
{
   const uint8_t idx = shader->linked.fast_count;
   CHECK(idx < HK_SHADER_FAST_LINK_SLOTS);
   memcpy(&linked->fast_key, key, key_size);
   linked->fast_key_hash = hk_shader_fast_link_key_hash(key, key_size);
   shader->linked.fast[idx] = linked;
   shader->linked.fast_hash[idx] = linked->fast_key_hash;
   shader->linked.fast_count = idx + 1;
}

static void
test_fast_link_mru(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* 5 VS pipelines (0..3 fit in MRU; 4 tests eviction) plus a 2nd variant on
    * vs[0] to exercise same-shader multi-variant MRU lookup. */
   struct hk_shader vs[5];
   struct hk_linked_shader vs_linked[6];
   struct hk_fast_link_key_vs vs_keys[6];
   memset(vs, 0, sizeof(vs));
   memset(vs_linked, 0, sizeof(vs_linked));
   memset(vs_keys, 0, sizeof(vs_keys));

   for (unsigned i = 0; i < 5; ++i) {
      vs[i].info.stage = MESA_SHADER_VERTEX;
      vs_keys[i].prolog.hw = true;
      vs_keys[i].prolog.uniform_base = (uint8_t)(i * 2);
      vs_keys[i].uvs_flat = UINT64_C(1) << i;
      seed_fast_link_variant(&vs[i], &vs_linked[i], &vs_keys[i],
                             sizeof(vs_keys[i]));
   }
   vs_keys[5] = vs_keys[0];
   vs_keys[5].prolog.sw_index_size_B = 4;
   seed_fast_link_variant(&vs[0], &vs_linked[5], &vs_keys[5],
                          sizeof(vs_keys[5]));

   /* Warm the 4-entry VS MRU with vs[0..3]. */
   for (unsigned i = 0; i < 4; ++i) {
      f.cmd.state.gfx.linked_dirty = 0;
      CHECK(hk_update_fast_linked(&f.cmd, &vs[i], &vs_keys[i]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[i]);
      CHECK(f.cmd.state.gfx.linked_dirty == BITFIELD_BIT(MESA_SHADER_VERTEX));
      CHECK(f.cmd.state.gfx.fast_link_vs.valid);
      CHECK(f.cmd.state.gfx.fast_link_vs.shader == &vs[i]);
   }
   CHECK(f.cmd.state.gfx.fast_link_vs.recent_count == 4);

   /* Hide shader->linked.fast[] for vs[0..3] to prove subsequent alternating
    * switches are served strictly from the command-buffer 4-entry MRU with
    * zero lock-free table lookups. */
   uint8_t saved_vs_counts[4];
   for (unsigned i = 0; i < 4; ++i) {
      saved_vs_counts[i] = vs[i].linked.fast_count;
      vs[i].linked.fast_count = 0;
   }

   const unsigned order[] = {0, 2, 1, 3, 0, 1, 2, 3, 3, 1, 0};
   for (unsigned step = 0; step < ARRAY_SIZE(order); ++step) {
      const unsigned idx = order[step];
      struct hk_linked_shader *prev = f.cmd.state.gfx.linked[MESA_SHADER_VERTEX];
      f.cmd.state.gfx.linked_dirty = 0;
      CHECK(hk_update_fast_linked(&f.cmd, &vs[idx], &vs_keys[idx]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[idx]);
      CHECK(f.cmd.state.gfx.linked_dirty ==
            (prev != &vs_linked[idx] ? BITFIELD_BIT(MESA_SHADER_VERTEX) : 0));
      CHECK(f.cmd.state.gfx.fast_link_vs.recent[0].linked == &vs_linked[idx]);
   }

   /* Invalidating .valid (e.g. mesh pipeline switch) still hits recent[0]. */
   f.cmd.state.gfx.fast_link_vs.valid = false;
   f.cmd.state.gfx.linked_dirty = 0;
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[0]));
   CHECK(f.cmd.state.gfx.fast_link_vs.valid);
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[0]);
   CHECK(f.cmd.state.gfx.linked_dirty == 0);

   /* Restore fast_count on vs[0], pull in a 2nd variant of vs[0] (vs_linked[5])
    * and vs[4], then hide fast_count again and alternate between both variants
    * of vs[0] strictly from MRU (skipping redundant slot-0 memcmp). */
   for (unsigned i = 0; i < 4; ++i)
      vs[i].linked.fast_count = saved_vs_counts[i];
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[5]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[5]);
   CHECK(hk_update_fast_linked(&f.cmd, &vs[4], &vs_keys[4]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[4]);
   CHECK(f.cmd.state.gfx.fast_link_vs.recent_count == 4);

   vs[0].linked.fast_count = 0;
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[0]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[0]);
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[5]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[5]);
   CHECK(hk_update_fast_linked(&f.cmd, &vs[0], &vs_keys[0]));
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[0]);

   /* 4 FS pipelines: same MRU proof + pass-merge .valid=false recovery. */
   struct hk_shader fs[4];
   struct hk_linked_shader fs_linked[4];
   struct hk_fast_link_key_fs fs_keys[4];
   memset(fs, 0, sizeof(fs));
   memset(fs_linked, 0, sizeof(fs_linked));
   memset(fs_keys, 0, sizeof(fs_keys));

   for (unsigned i = 0; i < 4; ++i) {
      fs[i].info.stage = MESA_SHADER_FRAGMENT;
      fs_keys[i].nr_samples_shaded = i + 1;
      fs_keys[i].prolog.api_sample_mask = (uint8_t)(0xf0 | i);
      fs_keys[i].epilog.nr_samples = 1;
      seed_fast_link_variant(&fs[i], &fs_linked[i], &fs_keys[i],
                             sizeof(fs_keys[i]));
      CHECK(hk_update_fast_linked(&f.cmd, &fs[i], &fs_keys[i]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[i]);
   }
   CHECK(f.cmd.state.gfx.fast_link_fs.recent_count == 4);

   for (unsigned i = 0; i < 4; ++i)
      fs[i].linked.fast_count = 0;

   for (unsigned iter = 0; iter < 8; ++iter) {
      const unsigned idx = iter & 3;
      CHECK(hk_update_fast_linked(&f.cmd, &fs[idx], &fs_keys[idx]));
      CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[idx]);
   }

   f.cmd.state.gfx.fast_link_fs.valid = false;
   CHECK(hk_update_fast_linked(&f.cmd, &fs[2], &fs_keys[2]));
   CHECK(f.cmd.state.gfx.fast_link_fs.valid);
   CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[2]);

   /* Graphics state invalidation must clear both MRU caches. */
   f.cmd.used_gfx = true;
   hk_cmd_invalidate_graphics_state(&f.cmd);
   CHECK(!f.cmd.state.gfx.fast_link_vs.valid);
   CHECK(f.cmd.state.gfx.fast_link_vs.recent_count == 0);
   CHECK(!f.cmd.state.gfx.fast_link_fs.valid);
   CHECK(f.cmd.state.gfx.fast_link_fs.recent_count == 0);

   printf("PASS test_fast_link_mru\n");
}

/* Reference implementation of the original multi-loop hk_vs_link_key_build()
 * prolog attribute section to assert bit-for-bit key equivalence. */
static void
reference_vs_link_key_build(struct hk_device *dev, struct hk_shader *sw_vs,
                            bool hw, enum mesa_prim prim, bool flatshade_first,
                            bool indexed, enum agx_index_size index_size,
                            bool restart,
                            const struct vk_vertex_input_state *vi,
                            const uint16_t *vi_binding_strides,
                            const struct hk_addr_range *vb,
                            VkPipelineRobustnessBufferBehaviorEXT vi_robustness,
                            struct hk_fast_link_key_vs *key)
{
   *key = (struct hk_fast_link_key_vs){
      .prolog.hw = hw,
      .prolog.robustness.level =
         hk_vertex_robustness_level(dev, sw_vs, vi_robustness),
      .prolog.robustness.soft_fault = agx_has_soft_fault(&dev->dev),
      .prolog.static_vi = !sw_vs->info.vs.use_prolog,
   };

   if (mesa_prim_has_adjacency(prim)) {
      if (restart)
         prim = u_decomposed_prim(prim);
      if (hk_vs_link_key_uses_topology(dev)) {
         key->prolog.adjacency = prim;
         key->prolog.flatshade_first =
            prim == MESA_PRIM_TRIANGLE_STRIP_ADJACENCY && flatshade_first;
      }
   }

   if (key->prolog.adjacency || !key->prolog.hw) {
      key->prolog.sw_index_size_B =
         indexed ? agx_index_size_to_B(index_size) : 0;
   }

   if (sw_vs->info.vs.use_prolog || !hw || key->prolog.adjacency) {
      key->prolog.uniform_base =
         (sw_vs->info.agx3_indexed_sampler_valid
             ? AGX_ABI_G17P_TEXTURE_POINTER_HALFS : 0) +
         (sw_vs->info.agx3_gen1_fragment_rq ? HK_NATIVE_QUERY_STATE_HALFS : 0);
      BITSET_COPY(key->prolog.component_mask,
                  sw_vs->info.vs.attrib_components_read);
   }

   if (sw_vs->info.vs.use_prolog) {
      agx_fill_velem_keys(vi, sw_vs->info.vs.attribs_read,
                          key->prolog.attribs);

      u_foreach_bit(a, vi->attributes_valid) {
         if (!(sw_vs->info.vs.attribs_read & BITFIELD64_BIT(a)))
            continue;
         unsigned slot = util_bitcount64(sw_vs->info.vs.attribs_read &
                                         BITFIELD64_MASK(a));
         key->prolog.attribs[slot].stride =
            vi_binding_strides[vi->attributes[a].binding];
      }

      if (vb) {
         u_foreach_bit(slot, hk_vi_unaligned_slots(vi, vi_binding_strides, vb,
                                                   sw_vs->info.vs.attribs_read))
            key->prolog.attribs[slot].unaligned = true;
      }

      const bool legacy_va = dev->vk.enabled_features.legacyVertexAttributes;
      const bool runtime_bounds =
         key->prolog.robustness.level != AGX_ROBUSTNESS_DISABLED ||
         !key->prolog.robustness.soft_fault;
      uint32_t binding_align4_mask = 0;
      if (!legacy_va) {
         u_foreach_bit(a, vi->attributes_valid) {
            const struct vk_vertex_attribute_state attr = vi->attributes[a];
            if (attr.binding >= 32 || (attr.offset & 3u) != 0)
               continue;
            const enum pipe_format pfmt = hk_format_to_pipe_format(attr.format);
            const enum pipe_format ifmt = agx_vbo_internal_format(pfmt);
            if (ifmt != PIPE_FORMAT_NONE &&
                util_format_get_blocksize(ifmt) >= 4)
               binding_align4_mask |= BITFIELD_BIT(attr.binding);
         }
      }
      u_foreach_bit(a, vi->attributes_valid) {
         if (!(sw_vs->info.vs.attribs_read & BITFIELD64_BIT(a)))
            continue;
         unsigned slot = util_bitcount64(sw_vs->info.vs.attribs_read &
                                         BITFIELD64_MASK(a));
         const unsigned b = vi->attributes[a].binding;
         if (b >= 32)
            key->prolog.attribs[slot].has_offset = false;
         if (key->prolog.attribs[slot].has_offset) {
            key->prolog.attribs[slot].coalesce_runtime_bounds = runtime_bounds;
            key->prolog.attribs[slot].coalesce_runtime_align =
               legacy_va || !(binding_align4_mask & BITFIELD_BIT(b));
         }
      }
   }
}

static void
check_vs_key_equiv(struct hk_device *dev, struct hk_shader *vs, bool hw,
                   const struct vk_vertex_input_state *vi,
                   const uint16_t *strides, const struct hk_addr_range *vb,
                   VkPipelineRobustnessBufferBehaviorEXT rob)
{
   struct hk_fast_link_key_vs got, ref;
   memset(&got, 0xa5, sizeof(got));
   memset(&ref, 0x5a, sizeof(ref));

   hk_vs_link_key_build(dev, vs, hw, MESA_PRIM_TRIANGLES, true, true,
                        AGX_INDEX_SIZE_U32, false, vi, strides, vb, rob, &got);
   reference_vs_link_key_build(dev, vs, hw, MESA_PRIM_TRIANGLES, true, true,
                               AGX_INDEX_SIZE_U32, false, vi, strides, vb, rob,
                               &ref);
   CHECK(memcmp(&got, &ref, sizeof(got)) == 0);
}

static void
test_vs_link_key_build_equivalence(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   struct hk_shader vs;
   memset(&vs, 0, sizeof(vs));
   vs.info.stage = MESA_SHADER_VERTEX;
   vs.info.vs.use_prolog = true;
   vs.info.agx3_indexed_sampler_valid = true;
   BITSET_SET(vs.info.vs.attrib_components_read, 0);
   BITSET_SET(vs.info.vs.attrib_components_read, 4);

   /* Case 1: Mixed bindings:
    *  - binding 0: 2-byte attr BEFORE 4-byte attr (align4 set later in pass)
    *  - binding 1: ONLY 1-byte / 2-byte attrs (keeps has_offset + runtime align)
    *  - binding 2: read 2-byte attr + UNREAD 4-byte attr (static 4B align)
    *  - binding 3: offset > UINT16_MAX (must have has_offset=false)
    *  - binding 31: instanced with divisor=3, 4-byte aligned. */
   struct vk_vertex_input_state vi;
   memset(&vi, 0, sizeof(vi));
   vi.bindings_valid = BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(2) |
                       BITFIELD_BIT(3) | BITFIELD_BIT(31);
   vi.bindings[0] = (struct vk_vertex_binding_state){.stride = 24, .divisor = 1};
   vi.bindings[1] = (struct vk_vertex_binding_state){.stride = 6, .divisor = 1};
   vi.bindings[2] = (struct vk_vertex_binding_state){.stride = 12, .divisor = 1};
   vi.bindings[3] = (struct vk_vertex_binding_state){.stride = 16, .divisor = 1};
   vi.bindings[31] = (struct vk_vertex_binding_state){
      .stride = 32,
      .divisor = 3,
      .input_rate = VK_VERTEX_INPUT_RATE_INSTANCE,
   };

   vi.attributes_valid = BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(2) |
                         BITFIELD_BIT(3) | BITFIELD_BIT(4) | BITFIELD_BIT(5) |
                         BITFIELD_BIT(6) | BITFIELD_BIT(10);
   vi.attributes[0] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R8G8_UNORM, .offset = 0,
   };
   vi.attributes[1] = (struct vk_vertex_attribute_state){
      .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = 4,
   };
   vi.attributes[2] = (struct vk_vertex_attribute_state){
      .binding = 1, .format = VK_FORMAT_R8_UNORM, .offset = 0,
   };
   vi.attributes[3] = (struct vk_vertex_attribute_state){
      .binding = 1, .format = VK_FORMAT_R8G8_UNORM, .offset = 2,
   };
   vi.attributes[4] = (struct vk_vertex_attribute_state){
      .binding = 2, .format = VK_FORMAT_R8G8_UNORM, .offset = 0,
   };
   vi.attributes[5] = (struct vk_vertex_attribute_state){
      .binding = 2, .format = VK_FORMAT_R32G32_SFLOAT, .offset = 4,
   };
   vi.attributes[6] = (struct vk_vertex_attribute_state){
      .binding = 3, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 70000,
   };
   vi.attributes[10] = (struct vk_vertex_attribute_state){
      .binding = 31, .format = VK_FORMAT_R32G32B32A32_SFLOAT, .offset = 16,
   };

   uint16_t strides[MESA_VK_MAX_VERTEX_BINDINGS];
   memset(strides, 0, sizeof(strides));
   strides[0] = 28;
   strides[1] = 6;
   strides[2] = 16;
   strides[3] = 16;
   strides[31] = 48;

   /* Sparse attribs_read omitting attr 5 (unread 4-byte attr on binding 2) and
    * including bit 7 (absent from attributes_valid) to test slot numbering. */
   vs.info.vs.attribs_read = BITFIELD64_BIT(0) | BITFIELD64_BIT(1) |
                             BITFIELD64_BIT(2) | BITFIELD64_BIT(3) |
                             BITFIELD64_BIT(4) | BITFIELD64_BIT(6) |
                             BITFIELD64_BIT(7) | BITFIELD64_BIT(10);

   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   check_vs_key_equiv(&f.dev, &vs, false, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);

   /* Verify specific expected has_offset and runtime-guard decisions explicitly.
    * Default fixture has no soft-fault feature bit, so runtime_bounds is set. */
   struct hk_fast_link_key_vs key;
   hk_vs_link_key_build(&f.dev, &vs, true, MESA_PRIM_TRIANGLES, true, false,
                        AGX_INDEX_SIZE_U32, false, &vi, strides, NULL,
                        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT,
                        &key);
   CHECK(key.prolog.attribs[0].has_offset);  /* binding 0: 2B before 4B */
   CHECK(key.prolog.attribs[0].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[0].coalesce_runtime_align);
   CHECK(key.prolog.attribs[0].stride == 28);
   CHECK(key.prolog.attribs[1].has_offset);  /* binding 0: 4B */
   CHECK(key.prolog.attribs[1].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[1].coalesce_runtime_align);
   CHECK(key.prolog.attribs[2].has_offset);  /* binding 1: 1B/2B only */
   CHECK(key.prolog.attribs[2].coalesce_runtime_bounds);
   CHECK(key.prolog.attribs[2].coalesce_runtime_align);
   CHECK(key.prolog.attribs[3].has_offset);  /* binding 1: 1B/2B only */
   CHECK(key.prolog.attribs[3].coalesce_runtime_bounds);
   CHECK(key.prolog.attribs[3].coalesce_runtime_align);
   CHECK(key.prolog.attribs[4].has_offset);  /* binding 2: unread 4B attr 5 */
   CHECK(key.prolog.attribs[4].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[4].coalesce_runtime_align);
   CHECK(!key.prolog.attribs[5].has_offset); /* binding 3: offset > UINT16_MAX */
   CHECK(!key.prolog.attribs[5].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[5].coalesce_runtime_align);
   /* Slot 6 is attr 7 (not in attributes_valid), slot 7 is attr 10 (binding 31). */
   CHECK(key.prolog.attribs[6].format == PIPE_FORMAT_NONE);
   CHECK(key.prolog.attribs[7].binding == 31);
   CHECK(key.prolog.attribs[7].has_offset);
   CHECK(key.prolog.attribs[7].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[7].coalesce_runtime_align);
   CHECK(key.prolog.attribs[7].instanced);
   CHECK(key.prolog.attribs[7].divisor == 3);
   CHECK(key.prolog.attribs[7].stride == 48);

   /* With soft faults available and robustness disabled, runtime_bounds stays 0. */
   f.dev.dev.params.features |= DRM_ASAHI_FEATURE_SOFT_FAULTS;
   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   hk_vs_link_key_build(&f.dev, &vs, true, MESA_PRIM_TRIANGLES, true, false,
                        AGX_INDEX_SIZE_U32, false, &vi, strides, NULL,
                        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT,
                        &key);
   CHECK(key.prolog.attribs[0].has_offset);
   CHECK(!key.prolog.attribs[0].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[0].coalesce_runtime_align);
   CHECK(key.prolog.attribs[2].has_offset);
   CHECK(!key.prolog.attribs[2].coalesce_runtime_bounds);
   CHECK(key.prolog.attribs[2].coalesce_runtime_align);

   /* Robust buffer access mode keeps has_offset and sets runtime_bounds. */
   f.dev.vk.enabled_features.robustBufferAccess = true;
   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, NULL,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   hk_vs_link_key_build(&f.dev, &vs, true, MESA_PRIM_TRIANGLES, true, false,
                        AGX_INDEX_SIZE_U32, false, &vi, strides, NULL,
                        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT,
                        &key);
   CHECK(key.prolog.attribs[0].has_offset);
   CHECK(key.prolog.attribs[0].coalesce_runtime_bounds);
   CHECK(!key.prolog.attribs[0].coalesce_runtime_align);
   CHECK(key.prolog.attribs[2].has_offset);
   CHECK(key.prolog.attribs[2].coalesce_runtime_bounds);
   CHECK(key.prolog.attribs[2].coalesce_runtime_align);
   CHECK(!key.prolog.attribs[5].has_offset);
   CHECK(!key.prolog.attribs[5].coalesce_runtime_bounds);
   f.dev.vk.enabled_features.robustBufferAccess = false;

   /* Legacy vertex attributes with aligned and unaligned VBs/strides. */
   struct hk_addr_range vb[AGX_MAX_VBUFS];
   memset(vb, 0, sizeof(vb));
   vb[0].addr = 0x10002; /* 2-byte aligned: unaligned for R32G32B32_SFLOAT! */
   vb[1].addr = 0x20001; /* 1-byte aligned: unaligned for R8G8_UNORM! */
   vb[2].addr = 0x30000; /* 4-byte aligned */
   vb[3].addr = 0x40000;
   vb[31].addr = 0x50000;
   strides[2] = 14; /* 2-byte aligned stride */

   f.dev.vk.enabled_features.legacyVertexAttributes = true;
   check_vs_key_equiv(&f.dev, &vs, true, &vi, strides, vb,
                      VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT);
   hk_vs_link_key_build(&f.dev, &vs, true, MESA_PRIM_TRIANGLES, true, false,
                        AGX_INDEX_SIZE_U32, false, &vi, strides, vb,
                        VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT,
                        &key);
   CHECK(key.prolog.attribs[0].has_offset);
   CHECK(!key.prolog.attribs[0].coalesce_runtime_bounds);
   CHECK(key.prolog.attribs[0].coalesce_runtime_align);
   CHECK(!key.prolog.attribs[5].has_offset);
   CHECK(!key.prolog.attribs[5].coalesce_runtime_align);
   f.dev.vk.enabled_features.legacyVertexAttributes = false;
   f.dev.dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;

   printf("PASS test_vs_link_key_build_equivalence\n");
}

/* A vertex shader compiled alone also writes gl_Layer, which is always flat. */
static void
test_uvs_fs_masks(void)
{
   struct hk_shader vs, fs;
   memset(&vs, 0, sizeof(vs));
   memset(&fs, 0, sizeof(fs));
   vs.info.stage = MESA_SHADER_VERTEX;
   vs.info.uvs.written =
      VARYING_BIT_LAYER | VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1);
   vs.info.uvs.components[VARYING_SLOT_LAYER] = 1;
   vs.info.uvs.components[VARYING_SLOT_VAR0] = 4;
   vs.info.uvs.components[VARYING_SLOT_VAR1] = 4;
   vs.info.uvs.relocatable = true;
   fs.info.stage = MESA_SHADER_FRAGMENT;

   /* Reads both smooth: the program linked without a fragment shader. */
   uint64_t flat = 1, linear = 1;
   hk_uvs_fs_masks(&vs, NULL, &flat, &linear);
   CHECK(!flat && !linear);
   fs.info.fs.interp.flat = ~(VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1));
   hk_uvs_fs_masks(&vs, &fs, &flat, &linear);
   CHECK(!flat && !linear);

   /* VAR1 flat or not read: it moves behind gl_Layer, so another program. */
   fs.info.fs.interp.flat = ~VARYING_BIT_VAR(0);
   hk_uvs_fs_masks(&vs, &fs, &flat, &linear);
   CHECK(flat || linear);

   /* VAR1 noperspective: it is behind gl_Layer too, so the same program. */
   uint64_t flat2 = 0, linear2 = 0;
   fs.info.fs.interp.flat = ~(VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1));
   fs.info.fs.interp.linear = VARYING_BIT_VAR(1);
   hk_uvs_fs_masks(&vs, &fs, &flat2, &linear2);
   CHECK(flat2 == flat && linear2 == linear);

   vs.info.uvs.relocatable = false;
   hk_uvs_fs_masks(&vs, &fs, &flat, &linear);
   CHECK(!flat && !linear);

   printf("PASS test_uvs_fs_masks\n");
}

/* Compare the check with masks worked out for the bound shaders right now. */
static void
check_uvs_stale(struct hk_cmd_buffer *cmd, struct hk_shader *vs)
{
   struct hk_fast_link_key_vs *key = &cmd->state.gfx.fast_link_vs.key;
   uint64_t flat, linear;
   hk_uvs_fs_masks(vs, hk_bound_fs(cmd), &flat, &linear);

   key->uvs_flat = flat;
   key->uvs_linear = linear;
   CHECK(!hk_fast_link_vs_uvs_stale(cmd, vs));
   key->uvs_flat = ~flat;
   CHECK(hk_fast_link_vs_uvs_stale(cmd, vs));
   key->uvs_flat = flat;
   key->uvs_linear = ~linear;
   CHECK(hk_fast_link_vs_uvs_stale(cmd, vs));
   key->uvs_linear = linear;
}

/* The steps change the inputs of the masks and mark nothing dirty. For each
 * input there is one that changes no other input, but changes the masks. */
static void
test_uvs_stale(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);
   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f.cmd.vk.dynamic_graphics_state;

   struct hk_shader vs;
   memset(&vs, 0, sizeof(vs));
   vs.info.stage = MESA_SHADER_VERTEX;
   vs.info.uvs.relocatable = true;

   /* Three forms of one fragment shader, picked by the sample count. */
   struct hk_api_shader *fs =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 3));
   CHECK(fs);
   fs->vk.stage = MESA_SHADER_FRAGMENT;
   fs->g17p_sample_variants = 3;
   const uint64_t both = VARYING_BIT_VAR(0) | VARYING_BIT_VAR(1);
   fs->variants[0].info.fs.interp.flat = ~both;
   fs->variants[1].info.fs.interp.flat = ~VARYING_BIT_VAR(1);
   fs->variants[2].info.fs.interp.flat = ~both;
   fs->variants[2].info.fs.interp.linear = VARYING_BIT_VAR(0);

   /* New command buffer, no outputs and no fragment shader. */
   check_uvs_stale(&f.cmd, &vs);

   vs.info.uvs.written = VARYING_BIT_LAYER | both;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs;
   static const VkSampleCountFlagBits order[] = {
      VK_SAMPLE_COUNT_1_BIT, VK_SAMPLE_COUNT_2_BIT, VK_SAMPLE_COUNT_1_BIT,
      VK_SAMPLE_COUNT_4_BIT, VK_SAMPLE_COUNT_1_BIT, VK_SAMPLE_COUNT_2_BIT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(order); ++i) {
      dyn->ms.rasterization_samples = order[i];
      check_uvs_stale(&f.cmd, &vs);
   }

   /* No fragment shader, and back. */
   gfx->shaders[MESA_SHADER_FRAGMENT] = NULL;
   check_uvs_stale(&f.cmd, &vs);
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs;
   check_uvs_stale(&f.cmd, &vs);

   /* Another vertex shader at the same address. */
   vs.info.uvs.written = VARYING_BIT_VAR(0);
   check_uvs_stale(&f.cmd, &vs);
   vs.info.uvs.written |= BITFIELD64_BIT(AGX_MESH_PRIMITIVE_PAGE_SLOT);
   check_uvs_stale(&f.cmd, &vs);
   vs.info.uvs.mesh_primitive_page = true;
   check_uvs_stale(&f.cmd, &vs);

   /* One that is not relocatable is never stale and leaves nothing behind. */
   vs.info.uvs.mesh_primitive_page = false;
   vs.info.uvs.written = VARYING_BIT_LAYER | both;
   vs.info.uvs.relocatable = false;
   gfx->fast_link_vs.key.uvs_flat = UINT64_MAX;
   CHECK(!hk_fast_link_vs_uvs_stale(&f.cmd, &vs));
   vs.info.uvs.relocatable = true;
   check_uvs_stale(&f.cmd, &vs);

   /* With the same inputs, the masks are not worked out again. */
   gfx->uvs_masks_memo.flat = ~gfx->uvs_masks_memo.flat;
   CHECK(hk_fast_link_vs_uvs_stale(&f.cmd, &vs));
   dyn->ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
   check_uvs_stale(&f.cmd, &vs);

   free(fs);
   printf("PASS test_uvs_stale\n");
}

static void
test_fast_link_l2_and_ordered_hazard_and_pass_merge(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* 1. 64-entry direct-mapped L2 fast_link_{vs,fs} cache: cycle 16 VS and 16
    * FS shaders (> 4-entry recent[] MRU), then hide shader->linked.fast_count
    * to prove all 16 are served from the L2 cache without table lookups. */
   struct hk_shader vs[16], fs[16];
   struct hk_linked_shader vs_linked[16], fs_linked[16];
   struct hk_fast_link_key_vs vs_keys[16];
   struct hk_fast_link_key_fs fs_keys[16];
   memset(vs, 0, sizeof(vs));
   memset(fs, 0, sizeof(fs));
   memset(vs_linked, 0, sizeof(vs_linked));
   memset(fs_linked, 0, sizeof(fs_linked));
   memset(vs_keys, 0, sizeof(vs_keys));
   memset(fs_keys, 0, sizeof(fs_keys));

   for (unsigned i = 0; i < 16; ++i) {
      vs[i].info.stage = MESA_SHADER_VERTEX;
      vs_keys[i].prolog.hw = true;
      vs_keys[i].prolog.uniform_base = i + 1;
      seed_fast_link_variant(&vs[i], &vs_linked[i], &vs_keys[i],
                             sizeof(vs_keys[i]));
      CHECK(hk_update_fast_linked(&f.cmd, &vs[i], &vs_keys[i]));

      fs[i].info.stage = MESA_SHADER_FRAGMENT;
      fs_keys[i].nr_samples_shaded = 1;
      fs_keys[i].prolog.api_sample_mask = (uint8_t)(0xe0 | i);
      fs_keys[i].epilog.nr_samples = 1;
      seed_fast_link_variant(&fs[i], &fs_linked[i], &fs_keys[i],
                             sizeof(fs_keys[i]));
      CHECK(hk_update_fast_linked(&f.cmd, &fs[i], &fs_keys[i]));
   }

   for (unsigned i = 0; i < 16; ++i) {
      vs[i].linked.fast_count = 0;
      fs[i].linked.fast_count = 0;
   }

   for (unsigned pass = 0; pass < 2; ++pass) {
      for (unsigned i = 0; i < 16; ++i) {
         CHECK(hk_update_fast_linked(&f.cmd, &vs[i], &vs_keys[i]));
         CHECK(f.cmd.state.gfx.linked[MESA_SHADER_VERTEX] == &vs_linked[i]);
         CHECK(hk_update_fast_linked(&f.cmd, &fs[i], &fs_keys[i]));
         CHECK(f.cmd.state.gfx.linked[MESA_SHADER_FRAGMENT] == &fs_linked[i]);
      }
   }

   /* Negative: graphics state invalidation bumps L2 cache_gen so stale entries
    * are ignored until repopulated. */
   const uint32_t vs_gen_before = f.cmd.state.gfx.fast_link_vs.cache_gen;
   const uint32_t fs_gen_before = f.cmd.state.gfx.fast_link_fs.cache_gen;
   f.cmd.used_gfx = true;
   hk_cmd_invalidate_graphics_state(&f.cmd);
   CHECK(f.cmd.state.gfx.fast_link_vs.cache_gen != vs_gen_before);
   CHECK(f.cmd.state.gfx.fast_link_fs.cache_gen != fs_gen_before);

   /* 2. O(1) hk_m5_ordered_draw_hazard() fast path (positive + negative). */
   struct hk_graphics_state *gfx = &f.cmd.state.gfx;
   CHECK(hk_m5_ordered_draw_hazard(&f.cmd) == NULL);

   gfx->shaders_write_memory = true;
   CHECK(hk_m5_ordered_draw_hazard(&f.cmd) != NULL);
   gfx->shaders_write_memory = false;
   CHECK(hk_m5_ordered_draw_hazard(&f.cmd) == NULL);

   /* Direct untracked FS bind fallback (variant_flags_valid == false). */
   struct hk_api_shader *direct_fs =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 1));
   CHECK(direct_fs != NULL);
   direct_fs->vk.stage = MESA_SHADER_FRAGMENT;
   direct_fs->variants[0].info.writes_external_memory = true;
   gfx->shaders[MESA_SHADER_FRAGMENT] = direct_fs;
   CHECK(hk_m5_ordered_draw_hazard(&f.cmd) != NULL);
   gfx->shaders[MESA_SHADER_FRAGMENT] = NULL;
   free(direct_fs);

   f.cmd.state.m5_ordered_split = true;
   CHECK(hk_m5_ordered_draw_hazard(&f.cmd) != NULL);
   f.cmd.state.m5_ordered_split = false;

   /* 3. hk_pass_merge_buf_reads_add() containment fast path (positive +
    * negative). */
   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x1000, 0x2000));
   CHECK(cs.pass_merge_buf_read_count == 1);
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x1200, 0x1800));
   CHECK(cs.pass_merge_buf_read_count == 1);
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x3000, 0x4000));
   CHECK(cs.pass_merge_buf_read_count == 2);

   printf("PASS test_fast_link_l2_and_ordered_hazard_and_pass_merge\n");
}

static void
check_pass_merge_buf_reads_invariants(const struct hk_cs *cs)
{
   CHECK(cs->pass_merge_buf_read_count <= HK_PASS_MERGE_BUF_READS_MAX);
   for (unsigned i = 0; i < cs->pass_merge_buf_read_count; ++i) {
      CHECK(cs->pass_merge_buf_reads[i].lo < cs->pass_merge_buf_reads[i].hi);
      if (i > 0)
         CHECK(cs->pass_merge_buf_reads[i - 1].hi <
               cs->pass_merge_buf_reads[i].lo);
   }
}

static void
test_pass_merge_buf_reads_and_seen_sets(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   /* 1. Sorted non-adjacent pass_merge_buf_reads[]: MRU containment, forward
    * & backward streaming extend, out-of-order insertion, bridge merge across
    * multiple ranges, and 64-entry overflow fail-closed. */
   struct hk_cs cs;
   memset(&cs, 0, sizeof(cs));

   /* Initial insert + MRU containment + forward/backward extend. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x2000, 0x3000));
   CHECK(cs.pass_merge_buf_read_count == 1 && cs.pass_merge_buf_last_idx == 0);
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x2100, 0x2900));
   CHECK(cs.pass_merge_buf_read_count == 1 && cs.pass_merge_buf_last_idx == 0);
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x3000, 0x3400));
   CHECK(cs.pass_merge_buf_read_count == 1 &&
         cs.pass_merge_buf_reads[0].lo == 0x2000 &&
         cs.pass_merge_buf_reads[0].hi == 0x3400);
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x1800, 0x2000));
   CHECK(cs.pass_merge_buf_read_count == 1 &&
         cs.pass_merge_buf_reads[0].lo == 0x1800 &&
         cs.pass_merge_buf_reads[0].hi == 0x3400);

   /* Out-of-order disjoint inserts remain strictly sorted. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x6000, 0x6800));
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x0400, 0x0800));
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x4000, 0x4800));
   CHECK(cs.pass_merge_buf_read_count == 4);
   check_pass_merge_buf_reads_invariants(&cs);
   CHECK(cs.pass_merge_buf_reads[0].lo == 0x0400);
   CHECK(cs.pass_merge_buf_reads[1].lo == 0x1800);
   CHECK(cs.pass_merge_buf_reads[2].lo == 0x4000);
   CHECK(cs.pass_merge_buf_reads[3].lo == 0x6000);

   /* MRU is at idx 2 ([0x4000, 0x4800)); extending past idx 3 ([0x6000, 0x6800))
    * must fall through to binary-search merge and coalesce indices 2..3. */
   CHECK(cs.pass_merge_buf_last_idx == 2);
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x4400, 0x6200));
   CHECK(cs.pass_merge_buf_read_count == 3);
   check_pass_merge_buf_reads_invariants(&cs);
   CHECK(cs.pass_merge_buf_reads[2].lo == 0x4000 &&
         cs.pass_merge_buf_reads[2].hi == 0x6800);

   /* Bridge all remaining ranges into one. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x0800, 0x4000));
   CHECK(cs.pass_merge_buf_read_count == 1);
   CHECK(cs.pass_merge_buf_reads[0].lo == 0x0400 &&
         cs.pass_merge_buf_reads[0].hi == 0x6800);
   CHECK(cs.pass_merge_buf_last_idx == 0 && cs.pass_merge_buf_prev_idx == 0);

   /* 2-slot MRU (last + prev): alternating containment and streaming extends
    * across two disjoint ranges (VB + dynamic UBO pattern) swap last/prev
    * in O(1) and maintain valid indices across inserts and merges. */
   memset(&cs, 0, sizeof(cs));
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x1000, 0x2000));
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x5000, 0x6000));
   CHECK(cs.pass_merge_buf_read_count == 2);
   CHECK(cs.pass_merge_buf_last_idx == 1 && cs.pass_merge_buf_prev_idx == 0);
   /* Containment hit on prev_idx (0) swaps last/prev. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x1200, 0x1800));
   CHECK(cs.pass_merge_buf_last_idx == 0 && cs.pass_merge_buf_prev_idx == 1);
   /* Forward extend on prev_idx (1) extends [0x5000, 0x6400) and swaps. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x6000, 0x6400));
   CHECK(cs.pass_merge_buf_last_idx == 1 && cs.pass_merge_buf_prev_idx == 0);
   CHECK(cs.pass_merge_buf_reads[1].hi == 0x6400);
   /* Backward extend on prev_idx (0) extends [0x0c00, 0x2000) and swaps. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x0c00, 0x1000));
   CHECK(cs.pass_merge_buf_last_idx == 0 && cs.pass_merge_buf_prev_idx == 1);
   CHECK(cs.pass_merge_buf_reads[0].lo == 0x0c00);
   /* Inserting a lower range shifts prev_idx up cleanly. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x0100, 0x0200));
   CHECK(cs.pass_merge_buf_read_count == 3);
   CHECK(cs.pass_merge_buf_last_idx == 0 && cs.pass_merge_buf_prev_idx == 1);
   /* Merging indices 0..1 keeps prev_idx < count and invariants intact. */
   CHECK(hk_pass_merge_buf_reads_add(&cs, 0x0200, 0x0c00));
   CHECK(cs.pass_merge_buf_read_count == 2);
   CHECK(cs.pass_merge_buf_last_idx < cs.pass_merge_buf_read_count &&
         cs.pass_merge_buf_prev_idx < cs.pass_merge_buf_read_count);
   check_pass_merge_buf_reads_invariants(&cs);

   /* Overflow past HK_PASS_MERGE_BUF_READS_MAX fails closed. */
   memset(&cs, 0, sizeof(cs));
   for (unsigned i = 0; i < HK_PASS_MERGE_BUF_READS_MAX; ++i) {
      const uint64_t base = UINT64_C(0x10000) + (uint64_t)i * 0x200;
      CHECK(hk_pass_merge_buf_reads_add(&cs, base, base + 0x100));
   }
   CHECK(cs.pass_merge_buf_read_count == HK_PASS_MERGE_BUF_READS_MAX);
   CHECK(!cs.pass_merge_buf_reads_unsafe);
   CHECK(!hk_pass_merge_buf_reads_add(&cs, UINT64_C(0x900000),
                                      UINT64_C(0x900100)));
   CHECK(cs.pass_merge_buf_reads_unsafe);

   /* 2. Shared 64-entry direct-mapped pass_merge_buf_seen_sets[] across
    * hk_note_pass_merge_buf_reads_slow(), hk_note_gfx_read_image_views(), and
    * hk_note_gfx_read_images(). */
   memset(&cs, 0, sizeof(cs));
   struct {
      struct hk_descriptor_set_layout hdr;
      struct hk_descriptor_set_binding_layout bindings[2];
   } layout_storage;
   memset(&layout_storage, 0, sizeof(layout_storage));
   struct hk_descriptor_set_layout *layout = &layout_storage.hdr;
   layout->descriptor_generation = agx_chip_descriptor_generation(AGX_CHIP_G17P);
   layout->binding_count = 2;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      .stage_flags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .array_size = 1,
      .offset = 0,
      .stride = sizeof(struct hk_buffer_address),
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .stage_flags = VK_SHADER_STAGE_ALL_GRAPHICS,
      .array_size = 1,
      .dynamic_buffer_index = 0,
   };

   struct hk_buffer_address static_ubo = {
      .base_addr = UINT64_C(0x100000),
      .size = 0x400,
   };
   struct hk_descriptor_set set;
   memset(&set, 0, sizeof(set));
   set.layout = layout;
   set.mapped_ptr = &static_ubo;
   set.size = sizeof(static_ubo);
   set.alloc_id = 42;
   set.update_seq = 1;
   set.gfx_img_view_bloom = UINT64_C(1) << 5;
   set.gfx_img_bloom = UINT64_C(1) << 9;

   struct hk_api_shader *vs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_VERTEX, 1));
   struct hk_api_shader *fs_api =
      calloc(1, hk_api_shader_size(MESA_SHADER_FRAGMENT, 1));
   CHECK(vs_api && fs_api);
   vs_api->vk.stage = MESA_SHADER_VERTEX;
   vs_api->variants[0].info.stage = MESA_SHADER_VERTEX;
   vs_api->variants[0].info.reads_ubo = true;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   fs_api->variants[0].info.stage = MESA_SHADER_FRAGMENT;
   fs_api->variants[0].info.reads_images = true;

   f.cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f.cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

   struct hk_descriptor_state *desc = &f.cmd.state.gfx.descriptors;
   desc->bound_sets_mask = BITFIELD_BIT(0);
   desc->sets[0] = &set;
   desc->dynbuf_valid_mask = BITFIELD_BIT(0);
   desc->root.set_dynamic_buffer_start[0] = 0;
   desc->dynamic_buffer_end = 1;
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x200000),
      .size = 0x100,
   };
   desc->root.dynamic_buffer_sizes[0] = 0x100;
   desc->non_push_generation = 1;
   desc->non_dynbuf_generation = 1;

   /* First pass: scans static UBO + dynbuf and inserts HK_PASS_MERGE_SEEN_BUF. */
   hk_note_pass_merge_buf_reads_slow(&f.cmd, &cs, false);
   CHECK(!cs.pass_merge_buf_reads_unsafe);
   CHECK(cs.pass_merge_buf_read_count == 2);
   CHECK(cs.pass_merge_buf_reads[0].lo == UINT64_C(0x100000));
   CHECK(cs.pass_merge_buf_reads[1].lo == UINT64_C(0x200000));
   const unsigned slot = hk_pass_merge_seen_set_slot(&set);
   CHECK(cs.pass_merge_buf_seen_sets_valid & BITFIELD64_BIT(slot));
   CHECK(cs.pass_merge_buf_seen_sets[slot].flags == HK_PASS_MERGE_SEEN_BUF);

   /* Re-bind with same (set, alloc_id, update_seq), bumped desc generations,
    * poisoned static UBO (proves static scan was skipped), and a new dynbuf
    * address (proves dynbuf replay still runs on seen-set hit). */
   static_ubo.base_addr = UINT64_C(0x500000);
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x300000);
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;
   hk_note_pass_merge_buf_reads_slow(&f.cmd, &cs, false);
   CHECK(!cs.pass_merge_buf_reads_unsafe);
   CHECK(cs.pass_merge_buf_read_count == 3);
   CHECK(cs.pass_merge_buf_reads[2].lo == UINT64_C(0x300000));

   /* Advancing update_seq invalidates the seen-set entry and re-scans static UBO. */
   set.update_seq++;
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;
   hk_note_pass_merge_buf_reads_slow(&f.cmd, &cs, false);
   CHECK(!cs.pass_merge_buf_reads_unsafe);
   CHECK(cs.pass_merge_buf_read_count == 4);
   CHECK(cs.pass_merge_buf_reads[3].lo == UINT64_C(0x500000));

   /* Image-view and image bloom folding share the same seen-set slot and skip
    * revisiting already-folded sets when non_dynbuf_generation advances. */
   hk_note_gfx_read_images(&f.cmd, &cs, &vs_api->variants[0],
                           &fs_api->variants[0], false);
   CHECK(cs.m5_read_img_view_bloom == (UINT64_C(1) << 5));
   CHECK(cs.sync.read_img_bloom == (UINT64_C(1) << 9));
   CHECK(cs.pass_merge_buf_seen_sets[slot].flags ==
         (HK_PASS_MERGE_SEEN_BUF | HK_PASS_MERGE_SEEN_IMG_VIEW |
          HK_PASS_MERGE_SEEN_IMG));

   /* Mutating blooms without advancing update_seq must NOT be re-read on hit. */
   set.gfx_img_view_bloom = UINT64_C(1) << 11;
   set.gfx_img_bloom = UINT64_C(1) << 12;
   desc->non_dynbuf_generation++;
   hk_note_gfx_read_images(&f.cmd, &cs, &vs_api->variants[0],
                           &fs_api->variants[0], false);
   CHECK(cs.m5_read_img_view_bloom == (UINT64_C(1) << 5));
   CHECK(cs.sync.read_img_bloom == (UINT64_C(1) << 9));

   /* Advancing update_seq re-reads the updated blooms. */
   set.update_seq++;
   desc->non_dynbuf_generation++;
   hk_note_gfx_read_images(&f.cmd, &cs, &vs_api->variants[0],
                           &fs_api->variants[0], false);
   CHECK(cs.m5_read_img_view_bloom ==
         ((UINT64_C(1) << 5) | (UINT64_C(1) << 11)));
   CHECK(cs.sync.read_img_bloom ==
         ((UINT64_C(1) << 9) | (UINT64_C(1) << 12)));

   /* alloc_id == 0 is never cached, and gfx_img_unsafe sets are never cached for
    * HK_PASS_MERGE_SEEN_IMG. */
   struct hk_descriptor_set uncached_set = set;
   uncached_set.alloc_id = 0;
   const unsigned uncached_slot = hk_pass_merge_seen_set_slot(&uncached_set);
   desc->sets[0] = &uncached_set;
   desc->non_push_generation++;
   desc->non_dynbuf_generation++;
   cs.pass_merge_buf_seen_sets_valid = 0;
   hk_note_pass_merge_buf_reads_slow(&f.cmd, &cs, false);
   hk_note_gfx_read_images(&f.cmd, &cs, &vs_api->variants[0],
                           &fs_api->variants[0], false);
   CHECK((cs.pass_merge_buf_seen_sets_valid & BITFIELD64_BIT(uncached_slot)) == 0);

   set.gfx_img_unsafe = true;
   set.gfx_img_alias_state = 1; /* image_va_alias_gen == 0 -> matches */
   set.gfx_img_alias_bloom = UINT64_C(1) << 20;
   set.update_seq++;
   desc->sets[0] = &set;
   desc->non_dynbuf_generation++;
   cs.pass_merge_buf_seen_sets_valid = 0;
   hk_note_gfx_read_images(&f.cmd, &cs, &vs_api->variants[0],
                           &fs_api->variants[0], false);
   CHECK(cs.sync.read_img_bloom & (UINT64_C(1) << 20));
   CHECK(!(cs.pass_merge_buf_seen_sets[slot].flags & HK_PASS_MERGE_SEEN_IMG));

   /* Graphics invalidation clears pass_merge_buf_seen_sets_valid. */
   f.cmd.used_gfx = true;
   f.cmd.current_cs.gfx = &cs;
   cs.pass_merge_buf_seen_sets_valid = UINT64_MAX;
   hk_cmd_invalidate_graphics_state(&f.cmd);
   CHECK(cs.pass_merge_buf_seen_sets_valid == 0);
   f.cmd.current_cs.gfx = NULL;

   free(vs_api);
   free(fs_api);
   printf("PASS test_pass_merge_buf_reads_and_seen_sets\n");
}

static void
test_pass_merge_copy_hoist_disqualifier_gating(void)
{
   struct submit_cpu_fixture f;
   fixture_init(&f);

   struct hk_api_shader *vs_api =
      calloc(1, sizeof(*vs_api) + sizeof(vs_api->variants[0]));
   struct hk_api_shader *fs_api =
      calloc(1, sizeof(*fs_api) + sizeof(fs_api->variants[0]));
   CHECK(vs_api && fs_api);
   vs_api->vk.stage = MESA_SHADER_VERTEX;
   vs_api->variants[0].info.stage = MESA_SHADER_VERTEX;
   vs_api->variants[0].info.reads_ubo = true;
   fs_api->vk.stage = MESA_SHADER_FRAGMENT;
   fs_api->variants[0].info.stage = MESA_SHADER_FRAGMENT;

   f.cmd.state.gfx.shaders[MESA_SHADER_VERTEX] = vs_api;
   f.cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;
   f.cmd.state.gfx.bound_vb_mask = BITFIELD_BIT(0);
   f.cmd.state.gfx.vb[0] = (struct hk_addr_range){
      .addr = UINT64_C(0x100000),
      .range = 0x400,
   };
   f.cmd.state.gfx.vertex_buffer_generation = 1;
   f.cmd.state.gfx.descriptors.non_push_generation = 1;
   f.cmd.state.gfx.descriptors.non_dynbuf_generation = 1;

   /* 1. Eligible pass (and passes with detachable/migrating start or vtx_end
    *    timestamps) MUST still track buffer reads for copy hoisting. */
   for (unsigned mode = 0; mode < 3; ++mode) {
      struct hk_cs cs = {0};
      f.cmd.current_cs.gfx = &cs;
      f.cmd.state.gfx.render.m5_attachments_reach_memory = false;
      f.cmd.state.gfx.render.m5_attachments_alias_image = false;
      if (mode == 1)
         cs.timestamp.start.handle = 1;
      else if (mode == 2)
         cs.timestamp.vtx_end.handle = 1;

      CHECK(hk_note_pass_merge_buf_reads_needs_slow(&f.cmd, &cs, false));
      hk_note_pass_merge_buf_reads_fast(&f.cmd, &cs, false, 1);
      CHECK(!cs.pass_merge_buf_reads_unsafe);
      CHECK(cs.pass_merge_buf_tracked_cmds == 1);
      CHECK(cs.pass_merge_buf_read_count == 1);
      CHECK(cs.pass_merge_buf_reads[0].lo == UINT64_C(0x100000));
      CHECK(cs.pass_merge_buf_reads[0].hi == UINT64_C(0x100400));
      CHECK(!hk_note_pass_merge_buf_reads_needs_slow(&f.cmd, &cs, false));
   }

   /* 2. Render-state attachment flags must not disqualify a non-current cs. */
   {
      struct hk_cs other_cs = {0};
      struct hk_cs cs = {0};
      f.cmd.current_cs.gfx = &other_cs;
      f.cmd.state.gfx.render.m5_attachments_reach_memory = true;
      f.cmd.state.gfx.render.m5_attachments_alias_image = true;
      hk_note_pass_merge_buf_reads_fast(&f.cmd, &cs, false, 1);
      CHECK(!cs.pass_merge_buf_reads_unsafe);
      CHECK(cs.pass_merge_buf_read_count == 1);
      f.cmd.state.gfx.render.m5_attachments_reach_memory = false;
      f.cmd.state.gfx.render.m5_attachments_alias_image = false;
   }

   /* 3. Every permanent monotonic disqualifier latches pass_merge_buf_reads_unsafe
    *    on the first slow call, skips buffer crawling, and short-circuits
    *    subsequent fast/needs_slow checks while keeping tracked_cmds exact. */
   for (unsigned d = 0; d < 12; ++d) {
      struct hk_cs cs = {0};
      f.cmd.current_cs.gfx = &cs;
      f.cmd.state.gfx.render.m5_attachments_reach_memory = false;
      f.cmd.state.gfx.render.m5_attachments_alias_image = false;
      switch (d) {
      case 0:
         cs.sync.pre_count = 1;
         break;
      case 1:
         cs.timestamp.end.handle = 1;
         break;
      case 2:
         cs.timestamp.end_alias_inline_count = 1;
         break;
      case 3:
         cs.timestamp_end_aliases.size = sizeof(struct agx_timestamp_req);
         break;
      case 4:
         cs.oq_stamps.size = 8;
         break;
      case 5:
         cs.query_access = true;
         break;
      case 6:
         cs.query_access_untracked = true;
         break;
      case 7:
         cs.query_access_ranges.size = 16;
         break;
      case 8:
         cs.m5_shader_writes_memory = true;
         break;
      case 9:
         cs.sync.kind = HK_SYNC_GFX_MEM;
         break;
      case 10:
         f.cmd.state.gfx.render.m5_attachments_reach_memory = true;
         break;
      case 11:
         f.cmd.state.gfx.render.m5_attachments_alias_image = true;
         break;
      }

      hk_note_pass_merge_buf_reads_fast(&f.cmd, &cs, false, 1);
      CHECK(cs.pass_merge_buf_reads_unsafe);
      CHECK(cs.pass_merge_buf_read_count == 0);
      CHECK(cs.pass_merge_buf_tracked_cmds == 1);

      /* Next draw with new VB generation exits without calling slow path. */
      f.cmd.state.gfx.vertex_buffer_generation++;
      CHECK(!hk_note_pass_merge_buf_reads_needs_slow(&f.cmd, &cs, false));
      hk_note_pass_merge_buf_reads_fast(&f.cmd, &cs, false, 2);
      CHECK(cs.pass_merge_buf_reads_unsafe);
      CHECK(cs.pass_merge_buf_read_count == 0);
      CHECK(cs.pass_merge_buf_tracked_cmds == 3);
   }

   f.cmd.current_cs.gfx = NULL;
   free(vs_api);
   free(fs_api);
   printf("PASS test_pass_merge_copy_hoist_disqualifier_gating\n");
}

static void
test_copy_small_inline_simd(void)
{
   uint8_t src_buf[256];
   uint8_t dst_buf[256];
   for (unsigned i = 0; i < sizeof(src_buf); ++i)
      src_buf[i] = (uint8_t)((i * 73u + 19u) & 0xffu);

   for (unsigned len = 0; len <= 160; ++len) {
      for (unsigned src_off = 0; src_off < 16; ++src_off) {
         for (unsigned dst_off = 0; dst_off < 16; ++dst_off) {
            memset(dst_buf, 0xa5, sizeof(dst_buf));
            const unsigned guard_lo = 16 + dst_off;
            hk_copy_small_inline(dst_buf + guard_lo, src_buf + src_off, len);
            for (unsigned i = 0; i < guard_lo; ++i)
               CHECK(dst_buf[i] == 0xa5);
            if (len)
               CHECK(memcmp(dst_buf + guard_lo, src_buf + src_off, len) == 0);
            for (unsigned i = guard_lo + len; i < sizeof(dst_buf); ++i)
               CHECK(dst_buf[i] == 0xa5);
         }
      }
   }

   printf("PASS test_copy_small_inline_simd\n");
}

int
main(void)
{
   test_vdm_lookup_caches();
   test_vdm_lookup_compact_first();
   test_fast_link_mru();
   test_vs_link_key_build_equivalence();
   test_uvs_fs_masks();
   test_uvs_stale();
   test_fast_link_l2_and_ordered_hazard_and_pass_merge();
   test_pass_merge_buf_reads_and_seen_sets();
   test_pass_merge_copy_hoist_disqualifier_gating();
   test_copy_small_inline_simd();
   return 0;
}
