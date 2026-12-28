/* SPDX-License-Identifier: MIT
 * Intra-command-buffer independent VDM pass hoisting and continuation packing
 * (hk_render_pack_reorder_vdm() + hk_sync_hoist_vdm_before()) with the real
 * hk_sync recorder and resolver; no GPU, DRM or Vulkan device.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "util/ralloc.h"
#include "util/u_math.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3c_va.h"
#include "aurora/lib/agx_helpers.h"
#include "aurora/lib/agx_vdm_stream_link_core.h"
#include "aurora/lib/agx_vdm_stream_terminate_core.h"
#include "hk_cmd_buffer.h"
#include "hk_device.h"
#include "hk_image.h"
#include "hk_image_view.h"
#include "hk_queue.h"
#include "hk_render_pack.h"

static unsigned tests, failures;
static void *test_ctx;

static void *
talloc(size_t size)
{
   void *p = rzalloc_size(test_ctx, size);
   if (!p) {
      fputs("OOM in test-hk-vdm-hoist-pack\n", stderr);
      exit(EXIT_FAILURE);
   }
   return p;
}

/* Standalone stubs for helper hooks referenced from hk_sync.c /
 * hk_cmd_buffer.h in this CPU-only test executable. */
uint32_t hk_zclear_stats[HK_ZCLEAR_STAT_COUNT];
bool hk_zclear_stats_enabled;

struct agx_ptr
hk_pool_cs_alloc(struct hk_cmd_buffer *cmd, uint32_t size, uint32_t alignment)
{
   (void)cmd;
   (void)alignment;
   void *p = talloc(size);
   return (struct agx_ptr){.cpu = p, .gpu = (uintptr_t)p};
}

struct agx_ptr
hk_pool_alloc_from_slow(struct hk_cmd_buffer *cmd, struct hk_uploader *uploader,
                        uint32_t size, uint32_t alignment,
                        enum hk_cmd_bo_type type)
{
   (void)cmd;
   (void)uploader;
   (void)alignment;
   (void)type;
   void *p = talloc(size);
   return (struct agx_ptr){.cpu = p, .gpu = (uintptr_t)p};
}

void
hk_g17p_meta_fill_addr(struct hk_cmd_buffer *cmd, struct hk_cs **target,
                       uint64_t address, uint64_t size, uint32_t value)
{
   (void)cmd;
   (void)target;
   (void)address;
   (void)size;
   (void)value;
   abort();
}

void
hk_cdm_end_stream_flush(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
}

void
hk_flush_query_resets(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   if (cs->query_reset_pending)
      abort();
}

void
hk_dispatch_imm_writes(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_tess_batch_flush(struct hk_cmd_buffer *cmd)
{
   (void)cmd;
   abort();
}

void
hk_flush_robust_index_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_g17p_mesh_skip_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_dgc_patch_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_vdm_truncate_pending(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_pending_indirect(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

bool
hk_defer_oq_available(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   (void)cs;
   abort();
}

void
hk_flush_deferred_clears_why(struct hk_cmd_buffer *cmd, const char *why)
{
   (void)cmd;
   (void)why;
   abort();
}

#define T(name, cond)                                                          \
   do {                                                                        \
      tests++;                                                                 \
      if (!(cond)) {                                                           \
         failures++;                                                           \
         printf("FAIL [%s] %s line %d\n", agx_chip_name(cur_chip), name,       \
                __LINE__);                                                     \
      }                                                                        \
   } while (0)

static enum agx_chip cur_chip = AGX_CHIP_G17P;

struct mock_ops_state {
   unsigned mark_linked_calls;
   unsigned upload_calls;
   unsigned recycle_calls;
   const void *last_marked[16];
   const struct hk_cs *recycled[8];
   uint64_t next_table_gpu;
   bool fail_upload;
};

static struct mock_ops_state g_ops;

static void
mock_mark_linked(struct hk_cmd_buffer *cmd, const void *ptr)
{
   (void)cmd;
   if (g_ops.mark_linked_calls < ARRAY_SIZE(g_ops.last_marked))
      g_ops.last_marked[g_ops.mark_linked_calls] = ptr;
   g_ops.mark_linked_calls++;
}

static uint64_t
mock_link_target(struct hk_cmd_buffer *cmd, uint64_t addr)
{
   (void)cmd;
   if (agx_chip_hal300_path(cur_chip)) {
      uint64_t compact = 0;
      return agx_m5_vdm_compact(addr, &compact) ? compact : 0;
   }
   return addr;
}

static uint64_t
mock_upload_table(struct hk_cmd_buffer *cmd, const void *data, size_t size,
                  size_t align, bool usc)
{
   (void)cmd;
   (void)data;
   (void)size;
   (void)align;
   (void)usc;
   g_ops.upload_calls++;
   if (g_ops.fail_upload)
      return 0;
   uint64_t gpu = g_ops.next_table_gpu;
   g_ops.next_table_gpu += 0x1000;
   return gpu;
}

static void
mock_recycle_cs(struct hk_cmd_buffer *cmd, struct hk_cs *cs)
{
   (void)cmd;
   if (g_ops.recycle_calls < ARRAY_SIZE(g_ops.recycled))
      g_ops.recycled[g_ops.recycle_calls] = cs;
   g_ops.recycle_calls++;
}

static const struct hk_vdm_hoist_ops test_hoist_ops = {
   .mark_linked = mock_mark_linked,
   .link_target = mock_link_target,
   .upload_table = mock_upload_table,
   .recycle_cs = mock_recycle_cs,
};

static void
reset_ops(void)
{
   memset(&g_ops, 0, sizeof(g_ops));
   g_ops.next_table_gpu = UINT64_C(0x1005000000);
}

struct img_bundle {
   struct hk_image img;
   struct hk_image_view iview;
   uint64_t p0_addr;
   uint64_t p1_addr;
};

static struct img_bundle *
make_image(VkFormat fmt, uint64_t p0_addr, uint64_t p1_addr)
{
   struct img_bundle *b = talloc(sizeof(*b));
   b->img.vk.format = fmt;
   b->img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   b->img.va_bind_tracked = true;
   b->img.has_va_alias = 0;
   b->img.plane_count = p1_addr ? 2 : 1;
   b->img.planes[0].addr = p0_addr;
   b->img.planes[0].layout.size_B = 0x100000;
   if (p1_addr) {
      b->img.planes[1].addr = p1_addr;
      b->img.planes[1].layout.size_B = 0x40000;
   }
   b->p0_addr = p0_addr;
   b->p1_addr = p1_addr;
   b->iview.vk.image = &b->img.vk;
   return b;
}

static struct hk_cmd_buffer *
new_cmd(void)
{
   struct hk_cmd_buffer *cmd = talloc(sizeof(*cmd));
   struct hk_device *dev = talloc(sizeof(*dev));
   dev->dev.chip = cur_chip;
   dev->dev.params.features = DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS;
   cmd->vk.base.device = &dev->vk;
   cmd->vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   list_inithead(&cmd->control_streams);
   util_dynarray_init(&cmd->sync_pass_records, test_ctx);
   util_dynarray_init(&cmd->g17p_storage.dormant_intra_cb, test_ctx);
   return cmd;
}

static uint64_t next_vdm_addr;

static void
reset_vdm_addrs(void)
{
   next_vdm_addr = agx_chip_hal300_path(cur_chip) ? UINT64_C(0x6f00010000)
                                                  : UINT64_C(0x100010000);
}

static size_t
write_vdm_terminate(enum agx_chip chip, uint8_t *dst)
{
   if (agx_chip_is_agx2(chip)) {
      uint32_t term[AGX_VDM_STREAM_TERMINATE_LENGTH / 4];
      agx_vdm_terminate(term);
      memcpy(dst, term, sizeof(term));
      return sizeof(term);
   }
   struct agx_vdm_stream_terminate_core t;
   agx_vdm_stream_terminate_core_pack(chip, &t);
   memcpy(dst, t.bytes, t.length);
   return t.length;
}

static bool
check_vdm_link(enum agx_chip chip, const uint8_t *at, uint64_t raw_target)
{
   uint64_t target = mock_link_target(NULL, raw_target);
   if (agx_chip_is_agx2(chip)) {
      uint32_t expected[AGX_VDM_STREAM_LINK_LENGTH / 4];
      agx_vdm_jump(expected, target);
      return memcmp(at, expected, sizeof(expected)) == 0;
   }
   uint64_t got = 0;
   return agx_vdm_stream_link_core_unpack(chip, at,
                                          AGX_VDM_STREAM_LINK_CORE_LENGTH,
                                          &got) &&
          got == target;
}

static bool
check_vdm_terminate(enum agx_chip chip, const uint8_t *at)
{
   uint8_t expected[32];
   size_t len = write_vdm_terminate(chip, expected);
   return memcmp(at, expected, len) == 0;
}

struct vdm_spec {
   struct img_bundle *color;
   struct img_bundle *ds;
   bool has_depth;
   bool has_stencil;
   VkAttachmentLoadOp color_load;
   VkAttachmentStoreOp color_store;
   VkAttachmentLoadOp z_load;
   VkAttachmentStoreOp z_store;
   VkAttachmentLoadOp s_load;
   VkAttachmentStoreOp s_store;
   uint8_t zls_modified;
   uint32_t width;
   uint32_t height;
   uint32_t draws;
   bool non_translucent;
   uint64_t read_img_bloom;
   uint32_t fence_epoch;
   uint8_t sc_tag;
   uint8_t db_tag;
};

static struct hk_cs *
add_vdm(struct hk_cmd_buffer *cmd, const struct vdm_spec *sp,
        uint8_t **term_out, uint32_t **dbs_word_out)
{
   struct hk_cs *cs = talloc(sizeof(*cs));
   cs->type = HK_CS_VDM;
   cs->cmd = cmd;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, false);
   cs->sync.kind = HK_SYNC_GFX;
   cs->sync.atts_exact = true;

   util_dynarray_init(&cs->scissor, test_ctx);
   util_dynarray_init(&cs->depth_bias, test_ctx);
   util_dynarray_init(&cs->dbias_scissor_sites, test_ctx);
   util_dynarray_init(&cs->render_resources, test_ctx);
   util_dynarray_init(&cs->imm_writes, test_ctx);
   util_dynarray_init(&cs->oq_stamps, test_ctx);

   uint8_t *buf = talloc(256 + HK_CS_SPACE_PADDING);
   uint32_t *dbs_word = (uint32_t *)(buf + 16);
   *dbs_word = 0;
   size_t tlen = write_vdm_terminate(cur_chip, buf + 64);
   cs->start = buf;
   cs->current = buf + 64 + tlen;
   cs->end = buf + 64 + HK_CS_SPACE_PADDING;
   cs->addr = next_vdm_addr;
   next_vdm_addr += 0x10000;
   if (term_out)
      *term_out = buf + 64;
   if (dbs_word_out)
      *dbs_word_out = dbs_word;

   /* Scissor & depth_bias tables + 1 tracked site if draws > 0. */
   uint8_t *sc = util_dynarray_grow_bytes(&cs->scissor, 1, AGX_SCISSOR_LENGTH);
   memset(sc, sp->sc_tag ? sp->sc_tag : 0x11, AGX_SCISSOR_LENGTH);
   cs->uploaded_scissor = UINT64_C(0x1001000000) + (uint64_t)sp->sc_tag * 0x100;
   cs->uploaded_scissor_size = cs->scissor.size;

   uint8_t *db =
      util_dynarray_grow_bytes(&cs->depth_bias, 1, AGX_DEPTH_BIAS_LENGTH);
   memset(db, sp->db_tag ? sp->db_tag : 0x22, AGX_DEPTH_BIAS_LENGTH);
   cs->uploaded_zbias = UINT64_C(0x1002000000) + (uint64_t)sp->db_tag * 0x100;
   cs->uploaded_zbias_size = cs->depth_bias.size;

   if (sp->draws > 0) {
      struct hk_dbias_scissor_site site = {
         .word = dbs_word,
         .scissor = 0,
         .depth_bias = 0,
      };
      util_dynarray_append(&cs->dbias_scissor_sites, site);
   }

   cs->stats.cmds = sp->draws;
   cs->stats.calls = sp->draws;
   cs->g17p_pass_begins = true;
   cs->g17p_pass_ends = true;
   cs->vdm_has_non_translucent = sp->non_translucent;
   cs->m5_read_img_view_bloom = sp->read_img_bloom;
   cs->reorder_fence_epoch = sp->fence_epoch;

   const uint32_t w = sp->width ? sp->width : 3840;
   const uint32_t h = sp->height ? sp->height : 2160;
   cs->cr.width = w;
   cs->cr.height = h;
   cs->cr.layers = 1;
   cs->cr.whole_attachments = true;
   cs->cr.process_empty_tiles =
      sp->color_load == VK_ATTACHMENT_LOAD_OP_CLEAR ||
      sp->z_load == VK_ATTACHMENT_LOAD_OP_CLEAR ||
      sp->s_load == VK_ATTACHMENT_LOAD_OP_CLEAR;
   cs->cr.dbias_is_int = U_TRISTATE_UNSET;
   cs->area_x1 = w;
   cs->area_y1 = h;
   cs->tib.nr_samples = 1;
   cs->tib.sample_size_B = sp->color ? 8 : 0;
   cs->tile_resources.stage = 1;
   cs->tile_resources.imageblock_bytes = sp->color ? 8192 : 0;
   cs->tile_resources.primary_bytes = 64;

   struct hk_render_pack_pass pass = {0};
   pass.area = (VkRect2D){.extent = {w, h}};
   pass.layer_count = 1;
   hk_drm_attachment_set_init(&cs->fragment_attachments);

   if (sp->color) {
      pass.color_count = 1;
      pass.att[0] = (struct hk_render_pack_att){
         .iview = &sp->color->iview,
         .image = &sp->color->img.vk,
         .load_op = sp->color_load,
         .store_op = sp->color_store,
         .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
         .resolve_mode = VK_RESOLVE_MODE_NONE,
         .samples = 1,
         .whole_attachment = true,
      };
      cs->intra_pack.color_att_bloom = hk_sync_image_bloom(sp->color->p0_addr);
      cs->intra_pack.written_atts |= BITFIELD_BIT(0);
      hk_drm_attachment_set_add(&cs->fragment_attachments, sp->color->p0_addr,
                                0x100000);
   }

   struct agx_zls zls = {0};
   if (sp->ds && sp->has_depth) {
      pass.att[HK_RENDER_PACK_DEPTH] = (struct hk_render_pack_att){
         .iview = &sp->ds->iview,
         .image = &sp->ds->img.vk,
         .load_op = sp->z_load,
         .store_op = sp->z_store,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
         .resolve_mode = VK_RESOLVE_MODE_NONE,
         .samples = 1,
         .whole_attachment = true,
      };
      cs->cr.depth.buffer = sp->ds->p0_addr;
      cs->cr.zls_width = w;
      cs->cr.zls_height = h;
      zls.z_load = sp->z_load == VK_ATTACHMENT_LOAD_OP_LOAD;
      zls.z_store = sp->z_store == VK_ATTACHMENT_STORE_OP_STORE;
      cs->intra_pack.depth_att_bloom = hk_sync_image_bloom(sp->ds->p0_addr);
      hk_drm_attachment_set_add(&cs->fragment_attachments, sp->ds->p0_addr,
                                0x100000);
   }
   if (sp->ds && sp->has_stencil) {
      uint64_t s_addr = sp->ds->p1_addr ? sp->ds->p1_addr : sp->ds->p0_addr;
      pass.att[HK_RENDER_PACK_STENCIL] = (struct hk_render_pack_att){
         .iview = &sp->ds->iview,
         .image = &sp->ds->img.vk,
         .load_op = sp->s_load,
         .store_op = sp->s_store,
         .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
         .resolve_mode = VK_RESOLVE_MODE_NONE,
         .samples = 1,
         .whole_attachment = true,
      };
      cs->cr.stencil.buffer = s_addr;
      cs->cr.zls_width = w;
      cs->cr.zls_height = h;
      zls.s_load = sp->s_load == VK_ATTACHMENT_LOAD_OP_LOAD;
      zls.s_store = sp->s_store == VK_ATTACHMENT_STORE_OP_STORE;
      cs->intra_pack.stencil_att_bloom = hk_sync_image_bloom(s_addr);
      hk_drm_attachment_set_add(&cs->fragment_attachments, s_addr, 0x40000);
   }
   if (sp->ds && (sp->has_depth || sp->has_stencil)) {
      agx_pack(&cs->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg.z_load = zls.z_load;
         cfg.z_store = zls.z_store;
         cfg.s_load = zls.s_load;
         cfg.s_store = zls.s_store;
      }
      agx_pack(&cs->cr.zls_control_partial, ZLS_CONTROL, cfg) {
         cfg.z_load = sp->has_depth;
         cfg.z_store = sp->has_depth;
         cfg.s_load = sp->has_stencil;
         cfg.s_store = sp->has_stencil;
      }
   }

   cs->sync.att_bloom = cs->intra_pack.color_att_bloom |
                        cs->intra_pack.depth_att_bloom |
                        cs->intra_pack.stencil_att_bloom;
   cs->intra_pack.first_pass = pass;
   cs->intra_pack.last_pass = pass;
   cs->intra_pack.zls_modified = sp->zls_modified;
   cs->intra_pack.all_atts_non_aliased = true;
   cs->intra_pack_has_first = true;
   cs->intra_pack_valid = true;
   return cs;
}

static struct hk_cs *
add_cdm(struct hk_cmd_buffer *cmd)
{
   struct hk_cs *cs = talloc(sizeof(*cs));
   cs->type = HK_CS_CDM;
   cs->cmd = cmd;
   list_addtail(&cs->node, &cmd->control_streams);
   hk_sync_stream_created(cmd, cs, &cs, true);
   cs->sync.kind = HK_SYNC_COMPUTE;
   return cs;
}

static unsigned
count_streams(const struct hk_cmd_buffer *cmd)
{
   unsigned n = 0;
   list_for_each_entry(const struct hk_cs, it, &cmd->control_streams, node)
      n++;
   return n;
}

static void
test_tr_four_pass_chain(void)
{
   /* Material(SceneColor + RO Z32F + S8) -> HalfVolFog(HalfFog + Z32F_half)
    * -> FogUpsample(SceneColor only, blended, samples HalfFog + Z32F plane 0)
    * -> Transparents(SceneColor + RO Z32F + S8).
    * Collapses to: HalfVolFog -> (Material + FogUpsample + Transparents). */
   reset_ops();
   struct hk_cmd_buffer *cmd = new_cmd();
   struct img_bundle *scene =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2000100000), 0);
   struct img_bundle *ds4k =
      make_image(VK_FORMAT_D32_SFLOAT_S8_UINT, UINT64_C(0x2001000000),
                 UINT64_C(0x2002000000));
   struct img_bundle *halffog =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2003000000), 0);
   struct img_bundle *dshalf =
      make_image(VK_FORMAT_D32_SFLOAT, UINT64_C(0x2004000000), 0);

   uint8_t *t_a = NULL, *t_b = NULL, *t_c = NULL, *t_d = NULL;
   struct vdm_spec sp_a = {
      .color = scene,
      .ds = ds4k,
      .has_depth = true,
      .has_stencil = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .s_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .s_store = VK_ATTACHMENT_STORE_OP_STORE,
      .zls_modified = VK_IMAGE_ASPECT_STENCIL_BIT,
      .draws = 115,
      .non_translucent = true,
   };
   struct hk_cs *a = add_vdm(cmd, &sp_a, &t_a, NULL);

   struct vdm_spec sp_b = {
      .color = halffog,
      .ds = dshalf,
      .has_depth = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .width = 1920,
      .height = 1080,
      .draws = 1,
      .non_translucent = true,
   };
   struct hk_cs *b = add_vdm(cmd, &sp_b, &t_b, NULL);
   /* Global memory barrier made B appear to depend on A in recording order. */
   b->sync.dep[HK_SYNC_VDM].cut = a;

   struct vdm_spec sp_c = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 1,
      .non_translucent = false,
      /* Samples HalfFog AND Z32F plane 0 (unmodified depth of A!). */
      .read_img_bloom = hk_sync_image_bloom(halffog->p0_addr) |
                        hk_sync_image_bloom(ds4k->p0_addr),
   };
   struct hk_cs *c = add_vdm(cmd, &sp_c, &t_c, NULL);
   c->sync.dep[HK_SYNC_VDM].cut = b;

   struct vdm_spec sp_d = {
      .color = scene,
      .ds = ds4k,
      .has_depth = true,
      .has_stencil = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .s_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .s_store = VK_ATTACHMENT_STORE_OP_STORE,
      .zls_modified = VK_IMAGE_ASPECT_STENCIL_BIT,
      .draws = 6,
      .non_translucent = false,
      .read_img_bloom = hk_sync_image_bloom(ds4k->p0_addr),
   };
   struct hk_cs *d = add_vdm(cmd, &sp_d, &t_d, NULL);
   d->sync.dep[HK_SYNC_VDM].cut = c;

   const uint64_t c_addr = c->addr, d_addr = d->addr;
   const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
   T("TR 4-pass chain merges 2 passes (B -> ACD)", merged == 2);
   T("2 streams remain after collapse", count_streams(cmd) == 2);

   struct hk_cs *s0 = list_first_entry(&cmd->control_streams, struct hk_cs, node);
   struct hk_cs *s1 = list_last_entry(&cmd->control_streams, struct hk_cs, node);
   T("Hoisted order is B then ACD", s0 == b && s1 == a);
   T("Monotonic sync.seq after hoist", s0->sync.seq < s1->sync.seq);
   T("B no longer waits on A", s0->sync.dep[HK_SYNC_VDM].cut == NULL);
   T("ACD waits on B (for HalfFog)", s1->sync.dep[HK_SYNC_VDM].cut == b);
   T("A linked to C", check_vdm_link(cur_chip, t_a, c_addr));
   T("C linked to D", check_vdm_link(cur_chip, t_c, d_addr));
   T("D keeps terminate", check_vdm_terminate(cur_chip, t_d));
   T("B keeps terminate", check_vdm_terminate(cur_chip, t_b));
   T("ACD sums draws 115+1+6=122", a->stats.cmds == 122 && a->stats.merged == 2);
   T("ACD preserves depth & stencil buffers",
     a->cr.depth.buffer == ds4k->p0_addr &&
        a->cr.stencil.buffer == ds4k->p1_addr);
   T("ACD marks stream_linked & clears chunk_only_linked",
     a->stream_linked && !a->chunk_only_linked);
   T("recycle_cs invoked for C and D",
     g_ops.recycle_calls == 2 && g_ops.recycled[0] == c &&
        g_ops.recycled[1] == d);
   T("mark_linked invoked for linked BOs", g_ops.mark_linked_calls >= 6);

   /* Resolve through real hk_sync_resolve_submit(). */
   struct hk_queue *q = talloc(sizeof(*q));
   q->sync.exact_prior = true;
   struct hk_cmd_buffer *cbs[1] = {cmd};
   T("hk_sync_resolve_submit succeeds after hoist",
     hk_sync_resolve_submit(q, cbs, 1, false, false, 0, NULL));
   T("Resolved B has no VDM wait",
     s0->sync.resolved.barrier[HK_SYNC_VDM] == DRM_ASAHI_BARRIER_NONE);
   T("Resolved ACD waits on B's VDM slot",
     s1->sync.resolved.barrier[HK_SYNC_VDM] == s0->sync.resolved.index &&
        s0->sync.resolved.index != DRM_ASAHI_BARRIER_NONE);
}

static void
test_shared_ro_zs_orders_a_after_b(void)
{
   /* A reads Z32F (RO), B also samples Z32F (RO), C does NOT depend on B.
    * Hoisting B ahead of A must order A's fragment half after B so partial
    * renders of A cannot spill Z32F concurrently with B sampling it. */
   reset_ops();
   struct hk_cmd_buffer *cmd = new_cmd();
   struct img_bundle *scene =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2100100000), 0);
   struct img_bundle *ds4k =
      make_image(VK_FORMAT_D32_SFLOAT_S8_UINT, UINT64_C(0x2101000000),
                 UINT64_C(0x2102000000));
   struct img_bundle *aux =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2103000000), 0);

   struct vdm_spec sp_a = {
      .color = scene,
      .ds = ds4k,
      .has_depth = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .zls_modified = 0,
      .draws = 10,
      .non_translucent = true,
   };
   struct hk_cs *a = add_vdm(cmd, &sp_a, NULL, NULL);

   struct vdm_spec sp_b = {
      .color = aux,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .width = 1920,
      .height = 1080,
      .draws = 1,
      .non_translucent = true,
      .read_img_bloom = hk_sync_image_bloom(ds4k->p0_addr),
   };
   struct hk_cs *b = add_vdm(cmd, &sp_b, NULL, NULL);

   struct vdm_spec sp_c = {
      .color = scene,
      .ds = ds4k,
      .has_depth = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .zls_modified = 0,
      .draws = 2,
      .non_translucent = false,
   };
   struct hk_cs *c = add_vdm(cmd, &sp_c, NULL, NULL);
   c->sync.dep[HK_SYNC_VDM].cut = a;

   const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
   T("Shared RO depth still hoists & merges", merged == 1);
   T("AC orders fragment half after B for partial-render Z safety",
     a->sync.dep[HK_SYNC_VDM].cut == b);
}

static void
test_empty_clear_hoist(void)
{
   /* 0-draw DepthClearOnly on disjoint depth target hoists past A;
    * 0-draw DepthClearOnly on A's depth target is refused. */
   reset_ops();
   struct hk_cmd_buffer *cmd = new_cmd();
   struct img_bundle *scene =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2200100000), 0);
   struct img_bundle *other_z =
      make_image(VK_FORMAT_D32_SFLOAT, UINT64_C(0x2201000000), 0);

   struct vdm_spec sp_a = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 4,
   };
   struct hk_cs *a = add_vdm(cmd, &sp_a, NULL, NULL);

   struct vdm_spec sp_b = {
      .ds = other_z,
      .has_depth = true,
      .z_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .z_store = VK_ATTACHMENT_STORE_OP_STORE,
      .zls_modified = VK_IMAGE_ASPECT_DEPTH_BIT,
      .draws = 0,
   };
   struct hk_cs *b = add_vdm(cmd, &sp_b, NULL, NULL);

   struct vdm_spec sp_c = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 1,
   };
   add_vdm(cmd, &sp_c, NULL, NULL);

   T("0-draw disjoint DepthClearOnly hoists",
     hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 1);
   T("Order is DepthClearOnly then AC",
     list_first_entry(&cmd->control_streams, struct hk_cs, node) == b &&
        list_last_entry(&cmd->control_streams, struct hk_cs, node) == a);

   /* Same depth image as A -> WAR refusal! */
   struct hk_cmd_buffer *cmd2 = new_cmd();
   struct vdm_spec sp_a2 = {
      .color = scene,
      .ds = other_z,
      .has_depth = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .draws = 4,
   };
   add_vdm(cmd2, &sp_a2, NULL, NULL);
   add_vdm(cmd2, &sp_b, NULL, NULL);
   struct vdm_spec sp_c2 = sp_a2;
   sp_c2.color_load = VK_ATTACHMENT_LOAD_OP_LOAD;
   add_vdm(cmd2, &sp_c2, NULL, NULL);
   T("0-draw DepthClearOnly overwriting A's depth refuses (WAR)",
     hk_render_pack_reorder_vdm(cmd2, &test_hoist_ops) == 0);
}

static void
test_scissor_dbias_rebase_and_prefix(void)
{
   /* Non-prefix scissor and depth_bias tables: concatenate, re-upload, and
    * rebase C's dbias_scissor_sites words in place. */
   reset_ops();
   struct hk_cmd_buffer *cmd = new_cmd();
   struct img_bundle *scene =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2300100000), 0);
   struct img_bundle *aux =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2301000000), 0);

   struct vdm_spec sp_a = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 2,
      .sc_tag = 0x31,
      .db_tag = 0x41,
   };
   uint32_t *w_a = NULL, *w_c = NULL;
   struct hk_cs *a = add_vdm(cmd, &sp_a, NULL, &w_a);

   struct vdm_spec sp_b = {
      .color = aux,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 1,
   };
   add_vdm(cmd, &sp_b, NULL, NULL);

   struct vdm_spec sp_c = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 1,
      .sc_tag = 0x39,
      .db_tag = 0x49,
   };
   add_vdm(cmd, &sp_c, NULL, &w_c);

   const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
   const bool inline_tables = hk_render_pack_inline_scissor_dbias(cur_chip);
   T("Non-prefix scissor/dbias merges", merged == 1);
   if (inline_tables) {
      T("HAL300 inline tables skip upload_table and word patching",
        g_ops.upload_calls == 0 && a->scissor.size == AGX_SCISSOR_LENGTH &&
           a->depth_bias.size == AGX_DEPTH_BIAS_LENGTH && *w_c == 0 &&
           *w_a == 0);
      /* Even with empty dbias_scissor_sites and failing uploads, HAL300 merges. */
      reset_ops();
      g_ops.fail_upload = true;
      struct hk_cmd_buffer *cmd_h3 = new_cmd();
      add_vdm(cmd_h3, &sp_a, NULL, NULL);
      add_vdm(cmd_h3, &sp_b, NULL, NULL);
      struct hk_cs *c_h3 = add_vdm(cmd_h3, &sp_c, NULL, NULL);
      c_h3->dbias_scissor_sites.size = 0;
      T("HAL300 merges differing scissor arrays without dbias_scissor_sites",
        hk_render_pack_reorder_vdm(cmd_h3, &test_hoist_ops) == 1 &&
           g_ops.upload_calls == 0);
   } else {
      T("upload_table called twice (scissor + depth_bias)",
        g_ops.upload_calls == 2);
      T("Concatenated scissor & depth_bias sizes doubled",
        a->scissor.size == 2 * AGX_SCISSOR_LENGTH &&
           a->depth_bias.size == 2 * AGX_DEPTH_BIAS_LENGTH);
      T("C's packed DEPTH_BIAS_SCISSOR word rebased to (sc=1, db=1)",
        *w_c == (1u | (1u << 16)));
      T("A's packed DEPTH_BIAS_SCISSOR word untouched (0, 0)", *w_a == 0);
      T("A tracks both dbias_scissor_sites with updated indices",
        util_dynarray_num_elements(&a->dbias_scissor_sites,
                                   struct hk_dbias_scissor_site) == 2 &&
           util_dynarray_element(&a->dbias_scissor_sites,
                                 struct hk_dbias_scissor_site, 1)
                 ->scissor == 1 &&
           util_dynarray_element(&a->dbias_scissor_sites,
                                 struct hk_dbias_scissor_site, 1)
                 ->depth_bias == 1);

      /* Failed upload leaves A untouched and refuses merge. */
      reset_ops();
      g_ops.fail_upload = true;
      struct hk_cmd_buffer *cmd_oom = new_cmd();
      struct hk_cs *a2 = add_vdm(cmd_oom, &sp_a, NULL, NULL);
      add_vdm(cmd_oom, &sp_b, NULL, NULL);
      add_vdm(cmd_oom, &sp_c, NULL, NULL);
      T("upload_table OOM aborts merge cleanly",
        hk_render_pack_reorder_vdm(cmd_oom, &test_hoist_ops) == 0 &&
           count_streams(cmd_oom) == 3 &&
           a2->scissor.size == AGX_SCISSOR_LENGTH &&
           a2->depth_bias.size == AGX_DEPTH_BIAS_LENGTH);
   }
}

static void
test_refusals_and_sync_invariants(void)
{
   struct img_bundle *scene =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2400100000), 0);
   struct img_bundle *ds4k =
      make_image(VK_FORMAT_D32_SFLOAT_S8_UINT, UINT64_C(0x2401000000),
                 UINT64_C(0x2402000000));
   struct img_bundle *aux =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2403000000), 0);

   struct vdm_spec base_a = {
      .color = scene,
      .ds = ds4k,
      .has_depth = true,
      .has_stencil = true,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .z_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE,
      .s_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .s_store = VK_ATTACHMENT_STORE_OP_STORE,
      .zls_modified = VK_IMAGE_ASPECT_STENCIL_BIT,
      .draws = 5,
      .non_translucent = true,
   };
   struct vdm_spec base_b = {
      .color = aux,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .width = 1920,
      .height = 1080,
      .draws = 1,
      .non_translucent = true,
   };
   struct vdm_spec base_c = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 1,
      .non_translucent = false,
   };

   /* 1. RAW: B reads A's color attachment -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec b = base_b;
      b.read_img_bloom = hk_sync_image_bloom(scene->p0_addr);
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &b, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse RAW (B samples A's color att)",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 2. WAR: A reads B's color attachment -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec a = base_a;
      a.read_img_bloom = hk_sync_image_bloom(aux->p0_addr);
      add_vdm(cmd, &a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse WAR (A samples B's color att)",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 3. WAW: B writes A's color attachment -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec b = base_b;
      b.color = scene;
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &b, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse WAW (B writes A's color att)",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 4. C samples A's written color attachment -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec c = base_c;
      c.read_img_bloom = hk_sync_image_bloom(scene->p0_addr);
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &c, NULL, NULL);
      T("Refuse C sampling A's color attachment",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 5. Split-plane D/S precision: C reads modified stencil plane 1 -> refuse;
    * A modifies depth & C reads depth plane 0 -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec c = base_c;
      c.read_img_bloom = hk_sync_image_bloom(ds4k->p1_addr);
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &c, NULL, NULL);
      T("Refuse C sampling A's modified stencil plane 1",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec a = base_a;
      a.zls_modified |= VK_IMAGE_ASPECT_DEPTH_BIT;
      struct vdm_spec c = base_c;
      c.read_img_bloom = hk_sync_image_bloom(ds4k->p0_addr);
      add_vdm(cmd, &a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &c, NULL, NULL);
      T("Refuse C sampling A's modified depth plane 0",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 6. Case 2 with non-translucent C -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec c = base_c;
      c.non_translucent = true;
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &c, NULL, NULL);
      T("Refuse Case 2 when C has non-translucent draw",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 7. Unknown descriptor reads (UINT64_MAX) -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec b = base_b;
      b.read_img_bloom = UINT64_MAX;
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &b, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse unknown read_img_view_bloom == UINT64_MAX",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 8. Live has_va_alias set after recording -> refuse (both on A/C's
    * attachment and on an intervening pass's attachment, even when
    * m5_read_img_view_bloom is 0 because a sampled non-attachment image or
    * buffer shares memory with the attachment). */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      scene->img.has_va_alias = 1;
      T("Refuse live has_va_alias set post-recording",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
      scene->img.has_va_alias = 0;

      aux->img.has_va_alias = 1;
      T("Refuse intervening attachment with live has_va_alias and zero bloom",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
      aux->img.has_va_alias = 0;
   }

   /* 9. reorder_fence_epoch mismatch -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec b = base_b;
      b.fence_epoch = 1;
      struct vdm_spec c = base_c;
      c.fence_epoch = 1;
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &b, NULL, NULL);
      add_vdm(cmd, &c, NULL, NULL);
      T("Refuse across reorder_fence_epoch boundary",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 10. Intervening CDM stream -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      add_vdm(cmd, &base_a, NULL, NULL);
      add_cdm(cmd);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse across intervening CDM stream",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 11. Shader writes memory -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *a = add_vdm(cmd, &base_a, NULL, NULL);
      a->m5_shader_writes_memory = true;
      add_vdm(cmd, &base_b, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse when A writes memory",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 12. Max intervening cap: 4 succeeds, 5 refuses. */
   {
      struct hk_cmd_buffer *cmd4 = new_cmd();
      add_vdm(cmd4, &base_a, NULL, NULL);
      for (unsigned i = 0; i < HK_VDM_HOIST_MAX_INTERVENING; ++i) {
         struct img_bundle *bi = make_image(
            VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2500000000) + i * 0x1000000, 0);
         struct vdm_spec sp = base_b;
         sp.color = bi;
         add_vdm(cmd4, &sp, NULL, NULL);
      }
      add_vdm(cmd4, &base_c, NULL, NULL);
      T("Hoists up to HK_VDM_HOIST_MAX_INTERVENING (4) disjoint passes",
        hk_render_pack_reorder_vdm(cmd4, &test_hoist_ops) == 1);

      struct hk_cmd_buffer *cmd5 = new_cmd();
      add_vdm(cmd5, &base_a, NULL, NULL);
      for (unsigned i = 0; i < HK_VDM_HOIST_MAX_INTERVENING + 1; ++i) {
         struct img_bundle *bi = make_image(
            VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2600000000) + i * 0x1000000, 0);
         struct vdm_spec sp = base_b;
         sp.color = bi;
         add_vdm(cmd5, &sp, NULL, NULL);
      }
      add_vdm(cmd5, &base_c, NULL, NULL);
      T("Refuses > HK_VDM_HOIST_MAX_INTERVENING (5) intervening passes",
        hk_render_pack_reorder_vdm(cmd5, &test_hoist_ops) == 0);
   }

   /* 13. Prefix preservation (P -> A -> B -> C -> X), USC-inval restoration,
    * downstream pointer upgrade (X waiting on B -> AC), and untouched head/tail
    * render-pack edge preservation! */
   {
      reset_ops();
      struct hk_cmd_buffer *cmd = new_cmd();
      struct img_bundle *img_p =
         make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2700100000), 0);
      struct img_bundle *img_x =
         make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2701100000), 0);

      struct hk_cs *cdm0 = add_cdm(cmd);
      struct vdm_spec sp_p = base_b;
      sp_p.color = img_p;
      struct hk_cs *p = add_vdm(cmd, &sp_p, NULL, NULL);

      struct hk_cs *a = add_vdm(cmd, &base_a, NULL, NULL);
      a->sync.dep[HK_SYNC_CDM].cut = cdm0;
      a->sync.dep[HK_SYNC_VDM].prior = HK_SYNC_XFER;

      struct hk_cs *b = add_vdm(cmd, &base_b, NULL, NULL);
      b->sync.dep[HK_SYNC_VDM].cut = a;

      struct hk_cs *c = add_vdm(cmd, &base_c, NULL, NULL);
      c->sync.dep[HK_SYNC_VDM].cut = a;
      c->sync.att_barrier_fallback = a;
      c->sync.skip_fallback[HK_SYNC_VDM] = a;

      struct vdm_spec sp_x = base_b;
      sp_x.color = img_x;
      struct hk_cs *x = add_vdm(cmd, &sp_x, NULL, NULL);
      x->sync.dep[HK_SYNC_VDM].cut = b;

      /* Simulate elided USC invalidation on A, B, and X. */
      uint32_t w_a = 0, w_b = 0, w_x = 0;
      a->agx3_vdm_barrier_ptr = &w_a;
      a->sync.usc_inval_elided = true;
      b->agx3_vdm_barrier_ptr = &w_b;
      b->sync.usc_inval_elided = true;
      x->agx3_vdm_barrier_ptr = &w_x;
      x->sync.usc_inval_elided = true;
      cmd->sync.has_usc_inval_elided = true;

      /* Mark untouched P (head) and X (tail) render-pack edges. */
      cmd->render_pack.head = true;
      cmd->render_pack.head_stream = p;
      cmd->render_pack.tail_open = true;
      cmd->render_pack.tail_stream = x;

      const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
      T("P->A->B->C->X merges A+C", merged == 1);
      T("B preserves prefix wait on P (not NULL)",
        b->sync.dep[HK_SYNC_VDM].cut == p);
      T("B inherits A's transitive CDM & prior waits",
        b->sync.dep[HK_SYNC_CDM].cut == cdm0 &&
           (b->sync.dep[HK_SYNC_VDM].prior & HK_SYNC_XFER));
      T("AC does not spuriously wait on B when C only waited on A",
        a->sync.dep[HK_SYNC_VDM].cut == p &&
           a->sync.att_barrier_fallback == p &&
           a->sync.skip_fallback[HK_SYNC_VDM] == p);
      T("Downstream X wait on B upgraded to AC",
        x->sync.dep[HK_SYNC_VDM].cut == a);
      T("USC invalidation restored on A, B, and downstream X",
        !a->sync.usc_inval_elided && !b->sync.usc_inval_elided &&
           !x->sync.usc_inval_elided);
      T("Untouched head (P) and tail (X) render-pack edges preserved",
        cmd->render_pack.head && cmd->render_pack.tail_open);
   }

   /* 14. Touched head/tail edges invalidated cleanly. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *a = add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &base_b, NULL, NULL);
      struct hk_cs *c = add_vdm(cmd, &base_c, NULL, NULL);
      cmd->render_pack.head = true;
      cmd->render_pack.head_stream = a;
      cmd->render_pack.tail_open = true;
      cmd->render_pack.tail_stream = c;

      T("Touched head/tail merge succeeds and invalidates both edges",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 1 &&
           !cmd->render_pack.head && !cmd->render_pack.tail_open);
   }

   /* 15. Cross-tile WAR in vdm_can_link: A (RO Z32F) samples Z32F, C writes
    * Z32F -> must refuse merging C into A even without intervening passes. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec a_sp = base_a;
      a_sp.zls_modified = 0;
      a_sp.read_img_bloom = hk_sync_image_bloom(ds4k->p0_addr);
      struct vdm_spec c_sp = base_a;
      c_sp.color_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      c_sp.z_store = VK_ATTACHMENT_STORE_OP_STORE;
      c_sp.zls_modified = VK_IMAGE_ASPECT_DEPTH_BIT;
      add_vdm(cmd, &a_sp, NULL, NULL);
      add_vdm(cmd, &c_sp, NULL, NULL);
      T("Refuse cross-tile WAR (A samples Z32F, C writes Z32F)",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 16. Spilled tilebuffer (eMRT) -> refuse. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *a = add_vdm(cmd, &base_a, NULL, NULL);
      struct hk_cs *c = add_vdm(cmd, &base_c, NULL, NULL);
      a->tib.spilled[0] = true;
      c->tib.spilled[0] = true;
      T("Refuse spilled tilebuffer (eMRT) merge",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);
   }

   /* 17. MSAA width/chip gate (hk_msaa_pass_merge_supported). */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_device *dev = hk_cmd_buffer_device(cmd);
      struct hk_cs *a = add_vdm(cmd, &base_a, NULL, NULL);
      struct hk_cs *c = add_vdm(cmd, &base_c, NULL, NULL);
      a->tib.nr_samples = 4;
      a->tib.sample_size_B = 16;
      c->tib.nr_samples = 4;
      c->tib.sample_size_B = 16;
      a->intra_pack.first_pass.att[0].samples = 4;
      a->intra_pack.last_pass.att[0].samples = 4;
      a->intra_pack.first_pass.att[HK_RENDER_PACK_DEPTH].samples = 4;
      a->intra_pack.last_pass.att[HK_RENDER_PACK_DEPTH].samples = 4;
      a->intra_pack.first_pass.att[HK_RENDER_PACK_STENCIL].samples = 4;
      a->intra_pack.last_pass.att[HK_RENDER_PACK_STENCIL].samples = 4;
      c->intra_pack.first_pass.att[0].samples = 4;
      c->intra_pack.last_pass.att[0].samples = 4;
      const bool expect_ok = hk_msaa_pass_merge_supported(
         dev->dev.chip, dev->dev.params.chip_id, 4, 16);
      T("MSAA merge respects hk_msaa_pass_merge_supported",
        (hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 1) == expect_ok);
   }

   /* 18. 3-pass chain with differing render_pack_elided must clear stale
    * render_pack_has_full_programs and track cover_draw reset cleanly. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct vdm_spec sp1 = {
         .color = scene,
         .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .color_store = VK_ATTACHMENT_STORE_OP_STORE,
         .draws = 2,
      };
      struct vdm_spec sp2 = sp1;
      sp2.color_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      struct hk_cs *a = add_vdm(cmd, &sp1, NULL, NULL);
      struct hk_cs *c = add_vdm(cmd, &sp2, NULL, NULL);
      struct hk_cs *d = add_vdm(cmd, &sp2, NULL, NULL);
      a->cr.eot.main.usc = 0x1110;
      a->render_pack_elided = 1;
      a->render_pack_has_full_programs = true;
      a->render_pack_full_bg_main.usc = 0x2220;
      a->render_pack_full_eot_main.usc = 0x3330;
      a->render_pack_full_eot_partial.usc = 0x4440;
      a->cover_draw.mask = 1;
      a->cover_draw.depth = true;
      a->anatomy_covered = 1;
      /* C has full EOT matching A's full EOT (0x3330), elided = 0. */
      c->cr.eot.main.usc = 0x3330;
      c->cr.eot.partial.usc = 0x4440;
      /* D has elided = 1, full EOT matching 0x3330. */
      d->cr.eot.main.usc = 0x5550;
      d->render_pack_elided = 1;
      d->render_pack_has_full_programs = true;
      d->render_pack_full_eot_main.usc = 0x3330;
      d->render_pack_full_eot_partial.usc = 0x4440;

      const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
      T("3-pass chain with differing render_pack_elided merges cleanly",
        merged == 2 && a->render_pack_elided == 0 &&
           !a->render_pack_has_full_programs && a->cr.eot.main.usc == 0x3330 &&
           a->cr.bg.main.usc == 0x2220 && a->cover_draw.mask == 0 &&
           !a->cover_draw.depth && a->anatomy_covered == 0);
   }

   /* 19. Transitive TA CDM wait preserved when hoisting B ahead of A. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *cdm_ta = add_cdm(cmd);
      struct hk_cs *a = add_vdm(cmd, &base_a, NULL, NULL);
      a->sync.dep_ta[HK_SYNC_CDM].cut = cdm_ta;
      struct hk_cs *b = add_vdm(cmd, &base_b, NULL, NULL);
      b->sync.dep[HK_SYNC_VDM].cut = a;
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Hoisting B ahead of A preserves A's transitive TA CDM wait",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 1 &&
           b->sync.dep[HK_SYNC_CDM].cut == cdm_ta);
   }

   /* 20. Virtio device and unsafe attachment (ax03 / external / linear / sparse)
    * refused. */
   {
      struct hk_cmd_buffer *cmd = new_cmd();
      hk_cmd_buffer_device(cmd)->dev.is_virtio = true;
      add_vdm(cmd, &base_a, NULL, NULL);
      add_vdm(cmd, &base_c, NULL, NULL);
      T("Refuse on virtio device",
        hk_render_pack_reorder_vdm(cmd, &test_hoist_ops) == 0);

      struct hk_cmd_buffer *cmd2 = new_cmd();
      add_vdm(cmd2, &base_a, NULL, NULL);
      add_vdm(cmd2, &base_c, NULL, NULL);
      scene->img.ax03 = true;
      T("Refuse ax03 attachment",
        hk_render_pack_reorder_vdm(cmd2, &test_hoist_ops) == 0);
      scene->img.ax03 = false;

      scene->img.vk.external_handle_types =
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      T("Refuse external memory attachment",
        hk_render_pack_reorder_vdm(cmd2, &test_hoist_ops) == 0);
      scene->img.vk.external_handle_types = 0;

      scene->img.vk.tiling = VK_IMAGE_TILING_LINEAR;
      T("Refuse linear tiling attachment",
        hk_render_pack_reorder_vdm(cmd2, &test_hoist_ops) == 0);
      scene->img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;

      scene->img.vk.create_flags = VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT;
      T("Refuse sparse residency attachment",
        hk_render_pack_reorder_vdm(cmd2, &test_hoist_ops) == 0);
      scene->img.vk.create_flags = 0;
   }

   /* 21. Case 1 depth/stencil STORE -> DONT_CARE and STORE -> NONE with
    * intervening disjoint pass hoisting. */
   {
      struct vdm_spec zs_a = {
         .color = scene,
         .ds = ds4k,
         .has_depth = true,
         .has_stencil = true,
         .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .color_store = VK_ATTACHMENT_STORE_OP_STORE,
         .z_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .z_store = VK_ATTACHMENT_STORE_OP_STORE,
         .s_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .s_store = VK_ATTACHMENT_STORE_OP_STORE,
         .zls_modified = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
         .draws = 4,
      };
      struct vdm_spec zs_c_drop = zs_a;
      zs_c_drop.color_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_c_drop.z_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_c_drop.z_store = VK_ATTACHMENT_STORE_OP_DONT_CARE;
      zs_c_drop.s_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_c_drop.s_store = VK_ATTACHMENT_STORE_OP_NONE;
      zs_c_drop.zls_modified = VK_IMAGE_ASPECT_DEPTH_BIT;

      struct vdm_spec disjoint_b = {
         .color = aux,
         .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
         .color_store = VK_ATTACHMENT_STORE_OP_STORE,
         .draws = 2,
      };

      /* (a) Hoist B, merge A(STORE/STORE) + C(DONT_CARE/NONE): drops z_store,
       * preserves s_store, preserves partial Z/S store. */
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *a = add_vdm(cmd, &zs_a, NULL, NULL);
      add_vdm(cmd, &disjoint_b, NULL, NULL);
      add_vdm(cmd, &zs_c_drop, NULL, NULL);
      const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
      agx_unpack(NULL, &a->cr.zls_control, ZLS_CONTROL, zc);
      agx_unpack(NULL, &a->cr.zls_control_partial, ZLS_CONTROL, zp);
      T("Case 1 hoist: depth STORE->DONT_CARE drops z_store, stencil STORE->NONE keeps s_store",
        merged == 1 && !zc.z_load && !zc.z_store && !zc.s_load && zc.s_store &&
           zp.z_store && zp.s_store);

      /* (b) Subsequent STORE after DONT_CARE must not merge into A+C. */
      struct hk_cmd_buffer *cmd2 = new_cmd();
      struct hk_cs *a2 = add_vdm(cmd2, &zs_a, NULL, NULL);
      add_vdm(cmd2, &zs_c_drop, NULL, NULL);
      struct vdm_spec zs_d_store = zs_a;
      zs_d_store.color_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_d_store.z_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_d_store.s_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      add_vdm(cmd2, &zs_d_store, NULL, NULL);
      const unsigned merged2 = hk_render_pack_reorder_vdm(cmd2, &test_hoist_ops);
      agx_unpack(NULL, &a2->cr.zls_control, ZLS_CONTROL, zc2);
      T("Case 1 chain: STORE -> DONT_CARE -> STORE merges only first pair",
        merged2 == 1 && !zc2.z_store && zc2.s_store);

      /* (c) Negative: DONT_CARE -> STORE and NONE -> DONT_CARE refuse. */
      struct hk_cmd_buffer *cmd3 = new_cmd();
      add_vdm(cmd3, &zs_c_drop, NULL, NULL);
      add_vdm(cmd3, &zs_d_store, NULL, NULL);
      T("Case 1 negative: DONT_CARE -> STORE refuses",
        hk_render_pack_reorder_vdm(cmd3, &test_hoist_ops) == 0);

      struct hk_cmd_buffer *cmd4 = new_cmd();
      struct vdm_spec zs_none = zs_a;
      zs_none.z_store = VK_ATTACHMENT_STORE_OP_NONE;
      zs_none.s_store = VK_ATTACHMENT_STORE_OP_NONE;
      add_vdm(cmd4, &zs_none, NULL, NULL);
      add_vdm(cmd4, &zs_c_drop, NULL, NULL);
      T("Case 1 negative: NONE -> DONT_CARE refuses",
        hk_render_pack_reorder_vdm(cmd4, &test_hoist_ops) == 0);

      /* (d) 3-pass chains: STORE -> NONE -> NONE merges all 3 keeping store;
       * STORE -> NONE -> DONT_CARE merges only first pair; STORE -> DONT_CARE
       * -> DONT_CARE merges all 3 dropping store. */
      struct vdm_spec zs_c_none = zs_a;
      zs_c_none.color_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_c_none.z_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_c_none.z_store = VK_ATTACHMENT_STORE_OP_NONE;
      zs_c_none.s_load = VK_ATTACHMENT_LOAD_OP_LOAD;
      zs_c_none.s_store = VK_ATTACHMENT_STORE_OP_NONE;
      zs_c_none.zls_modified = 0;

      struct hk_cmd_buffer *cmd5 = new_cmd();
      struct hk_cs *a5 = add_vdm(cmd5, &zs_a, NULL, NULL);
      add_vdm(cmd5, &zs_c_none, NULL, NULL);
      add_vdm(cmd5, &zs_c_none, NULL, NULL);
      const unsigned m5 = hk_render_pack_reorder_vdm(cmd5, &test_hoist_ops);
      agx_unpack(NULL, &a5->cr.zls_control, ZLS_CONTROL, zc5);
      T("Case 1 3-pass: STORE -> NONE -> NONE merges all 3 keeping Z/S store",
        m5 == 2 && zc5.z_store && zc5.s_store);

      struct hk_cmd_buffer *cmd6 = new_cmd();
      struct hk_cs *a6 = add_vdm(cmd6, &zs_a, NULL, NULL);
      add_vdm(cmd6, &zs_c_none, NULL, NULL);
      add_vdm(cmd6, &zs_c_drop, NULL, NULL);
      const unsigned m6 = hk_render_pack_reorder_vdm(cmd6, &test_hoist_ops);
      agx_unpack(NULL, &a6->cr.zls_control, ZLS_CONTROL, zc6);
      T("Case 1 3-pass: STORE -> NONE -> DONT_CARE refuses 3rd merge and keeps store",
        m6 == 1 && zc6.z_store && zc6.s_store);

      struct hk_cmd_buffer *cmd7 = new_cmd();
      struct hk_cs *a7 = add_vdm(cmd7, &zs_a, NULL, NULL);
      add_vdm(cmd7, &zs_c_drop, NULL, NULL);
      add_vdm(cmd7, &zs_c_drop, NULL, NULL);
      const unsigned m7 = hk_render_pack_reorder_vdm(cmd7, &test_hoist_ops);
      agx_unpack(NULL, &a7->cr.zls_control, ZLS_CONTROL, zc7);
      T("Case 1 3-pass: STORE -> DONT_CARE -> DONT_CARE merges all 3 dropping z_store",
        m7 == 2 && !zc7.z_store && zc7.s_store);

      /* (e) Dead-store elision (render_pack_zls_elided_store) and untouched ZLS
       * plane elision (render_pack_zls_elided_aspects) with STORE -> DONT_CARE. */
      struct hk_cmd_buffer *cmd8 = new_cmd();
      struct hk_cs *a8 = add_vdm(cmd8, &zs_a, NULL, NULL);
      struct hk_cs *c8 = add_vdm(cmd8, &zs_c_drop, NULL, NULL);
      a8->render_pack_zls_elided_store = VK_IMAGE_ASPECT_DEPTH_BIT;
      agx_unpack(NULL, &a8->cr.zls_control, ZLS_CONTROL, za8);
      za8.z_store = false;
      agx_pack(&a8->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg = za8;
      }
      c8->render_pack_zls_elided_aspects = VK_IMAGE_ASPECT_DEPTH_BIT;
      c8->render_pack_full_zls_control = c8->cr.zls_control;
      c8->render_pack_full_depth = c8->cr.depth;
      memset(&c8->cr.depth, 0, sizeof(c8->cr.depth));
      agx_unpack(NULL, &c8->cr.zls_control, ZLS_CONTROL, zc8_raw);
      zc8_raw.z_load = zc8_raw.z_store = false;
      agx_pack(&c8->cr.zls_control, ZLS_CONTROL, cfg) {
         cfg = zc8_raw;
      }
      const unsigned m8 = hk_render_pack_reorder_vdm(cmd8, &test_hoist_ops);
      agx_unpack(NULL, &a8->cr.zls_control, ZLS_CONTROL, zc8);
      T("Case 1 elision: elided_store A + elided_aspects DONT_CARE C clears elided_store and z_store",
        m8 == 1 && !zc8.z_store && zc8.s_store &&
           (a8->render_pack_zls_elided_store & VK_IMAGE_ASPECT_DEPTH_BIT) == 0);
   }
}

static void
test_lazy_twin_remap_and_bda_propagation(void)
{
   struct img_bundle *scene =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2800100000), 0);
   struct img_bundle *aux =
      make_image(VK_FORMAT_R8G8B8A8_UNORM, UINT64_C(0x2801100000), 0);

   struct vdm_spec sp_a = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 2,
   };
   struct vdm_spec sp_b = {
      .color = aux,
      .color_load = VK_ATTACHMENT_LOAD_OP_CLEAR,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 1,
   };
   struct vdm_spec sp_c = {
      .color = scene,
      .color_load = VK_ATTACHMENT_LOAD_OP_LOAD,
      .color_store = VK_ATTACHMENT_STORE_OP_STORE,
      .draws = 2,
   };

   /* 1. Multi-step merge (A -> B -> C -> D) remaps lazy_twin_sites pointing to
    * recycled streams C and D onto A, leaves sites on A and hoisted B intact,
    * clears stale render_pack edge pointers, and merges BDA metadata. */
   {
      reset_ops();
      struct hk_cmd_buffer *cmd = new_cmd();
      cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){0};

      struct hk_cs *a = add_vdm(cmd, &sp_a, NULL, NULL);
      struct hk_cs *b = add_vdm(cmd, &sp_b, NULL, NULL);
      struct hk_cs *c = add_vdm(cmd, &sp_c, NULL, NULL);
      struct hk_cs *d = add_vdm(cmd, &sp_c, NULL, NULL);

      c->uses_bda = true;
      c->bda_mem_barrier_gen = 3;
      d->uses_bda = true;
      d->writes_bda = true;
      d->bda_mem_barrier_gen = 7;
      d->bda_exec_barrier_gen = 5;

      struct hk_lazy_twin_site sites[5] = {
         {.kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS, .cs = a},
         {.kind = HK_LAZY_TWIN_SITE_HAL300_PPP_FS, .cs = b},
         {.kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS, .cs = c},
         {.kind = HK_LAZY_TWIN_SITE_HAL300_PPP_FS, .cs = c},
         {.kind = HK_LAZY_TWIN_SITE_HAL200_PPP_FS, .cs = d},
      };
      struct hk_lazy_twin_site *chunk_ptrs[1] = {sites};
      cmd->lazy_twin_sites = (struct hk_lazy_twin_site_store){
         .chunks = chunk_ptrs,
         .chunk_count = 1,
         .chunk_cap = 1,
         .count = ARRAY_SIZE(sites),
      };

      cmd->render_pack.head = false;
      cmd->render_pack.head_stream = c;
      cmd->render_pack.tail_open = true;
      cmd->render_pack.tail_stream = d;

      const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
      struct hk_lazy_twin_site *out =
         hk_lazy_twin_site_at(&cmd->lazy_twin_sites, 0);
      T("Hoist/merge collapses C and D into A with lazy_twin_sites present",
        merged == 2 && g_ops.recycle_calls == 2 && g_ops.recycled[0] == c &&
           g_ops.recycled[1] == d);
      T("lazy_twin_sites on recycled C and D remap to A while A and B stay intact",
        out[0].cs == a && out[1].cs == b && out[2].cs == a && out[3].cs == a &&
           out[4].cs == a);
      T("Merged stream A inherits BDA flags and max barrier generations",
        a->uses_bda && a->writes_bda && a->bda_mem_barrier_gen == 7 &&
           a->bda_exec_barrier_gen == 5);
      T("Stale render_pack head_stream/tail_stream cleared on recycle",
        cmd->render_pack.head_stream == NULL && !cmd->render_pack.tail_open &&
           cmd->render_pack.tail_stream == NULL);
   }

   /* 2. MAX2 preservation when A already carries higher BDA barrier gens. */
   {
      reset_ops();
      struct hk_cmd_buffer *cmd = new_cmd();
      struct hk_cs *a = add_vdm(cmd, &sp_a, NULL, NULL);
      add_vdm(cmd, &sp_b, NULL, NULL);
      struct hk_cs *c = add_vdm(cmd, &sp_c, NULL, NULL);

      a->uses_bda = true;
      a->writes_bda = true;
      a->bda_mem_barrier_gen = 9;
      a->bda_exec_barrier_gen = 6;
      c->uses_bda = true;
      c->writes_bda = false;
      c->bda_mem_barrier_gen = 2;
      c->bda_exec_barrier_gen = 1;

      const unsigned merged = hk_render_pack_reorder_vdm(cmd, &test_hoist_ops);
      T("Higher BDA barrier generations on A survive merge with lower C",
        merged == 1 && a->uses_bda && a->writes_bda &&
           a->bda_mem_barrier_gen == 9 && a->bda_exec_barrier_gen == 6);
   }
}

int
main(void)
{
   static const enum agx_chip chips[] = {
      AGX_CHIP_G13G, AGX_CHIP_G13X, AGX_CHIP_G14G, AGX_CHIP_G14X,
      AGX_CHIP_G15S, AGX_CHIP_G16G, AGX_CHIP_G17P, AGX_CHIP_G17G,
      AGX_CHIP_G17S, AGX_CHIP_G18G,
   };

   for (unsigned i = 0; i < ARRAY_SIZE(chips); ++i) {
      cur_chip = chips[i];
      test_ctx = ralloc_context(NULL);
      reset_vdm_addrs();

      test_tr_four_pass_chain();
      test_shared_ro_zs_orders_a_after_b();
      test_empty_clear_hoist();
      test_scissor_dbias_rebase_and_prefix();
      test_refusals_and_sync_invariants();
      test_lazy_twin_remap_and_bda_propagation();

      ralloc_free(test_ctx);
      test_ctx = NULL;
   }

   printf("test-hk-vdm-hoist-pack: %u/%u passed (%u chips)\n",
          tests - failures, tests, (unsigned)ARRAY_SIZE(chips));
   return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}
