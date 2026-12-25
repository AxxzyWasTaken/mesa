/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify Gallium G15G native compute and graphics preambles, inline blend
 * retention, and HAL200 spill-carrying compute launches key on
 * DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH (agx_dev_native_compute_preamble /
 * agx_dev_native_graphics_preamble / agx_dev_g15_spill_launch), while keeping
 * legacy G15 launches without preambles unchanged. */
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <xf86drm.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx3b_draw_state_upload.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_vdm_hal200_bind_tail_core.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/lib/agx_vdm_state_update_core.h"
#include "compiler/nir/nir_builder.h"
#include "drm-uapi/asahi_drm.h"
#include "drm-uapi/drm_fourcc.h"
#include "frontend/winsys_handle.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/format/u_format.h"
#include "util/hash_table.h"
#include "util/u_inlines.h"
#include "util/u_sampler.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* Observe submitted DRM_IOCTL_ASAHI_SUBMIT render packets across agx_flush(). */
static uint64_t test_submits_ok = 0;
static uint64_t test_submits_err = 0;
static uint64_t test_render_cmds = 0;
static uint32_t test_last_render_layers = 0;
static uint64_t test_last_render_depth_comp = 0;
static uint64_t test_last_render_stencil_comp = 0;

int
drmIoctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   if (request == DRM_IOCTL_ASAHI_SUBMIT && arg) {
      if (ret == 0) {
         test_submits_ok++;
         const struct drm_asahi_submit *sub = arg;
         const uint8_t *cmdbuf = (const void *)(uintptr_t)sub->cmdbuf;
         size_t cur = 0;
         while (cur + sizeof(struct drm_asahi_cmd_header) <= sub->cmdbuf_size) {
            const struct drm_asahi_cmd_header *hdr =
               (const void *)(cmdbuf + cur);
            const size_t step = sizeof(*hdr) + hdr->size;
            if (step > sub->cmdbuf_size - cur)
               break;
            if (hdr->cmd_type == DRM_ASAHI_CMD_RENDER) {
               struct drm_asahi_cmd_render r = {0};
               memcpy(&r, hdr + 1, MIN2(sizeof(r), hdr->size));
               test_render_cmds++;
               test_last_render_layers = r.layers;
               test_last_render_depth_comp = r.depth.comp_base;
               test_last_render_stencil_comp = r.stencil.comp_base;
            }
            cur += step;
         }
      } else {
         test_submits_err++;
      }
   }
   return ret;
}

static int test_prime_fd = -1;
static uint32_t test_prime_handle = 0;

int
drmPrimeFDToHandle(int fd, int prime_fd, uint32_t *handle)
{
   (void)fd;
   if (prime_fd >= 0 && prime_fd == test_prime_fd && test_prime_handle) {
      *handle = test_prime_handle;
      return 0;
   }
   errno = ENOENT;
   return -1;
}

static nir_shader *
build_ubo_ssbo_cs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g15_cs_preamble");
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;
   b.shader->info.num_ssbos = 1;

   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 16), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *prod = nir_fmul(&b, u0, u1);
   nir_def *sum = nir_fadd(&b, prod, u0);

   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *gid_f = nir_u2f32(&b, gid);
   nir_def *val = nir_fadd(&b, sum, gid_f);
   nir_def *off = nir_ishl_imm(&b, gid, 4);
   nir_store_ssbo(&b, val, nir_imm_int(&b, 0), off, .write_mask = 0xf,
                  .align_mul = 16);
   return b.shader;
}

static nir_shader *
build_ubo_fs(bool fetch)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "g15_fs_preamble");
   b.shader->info.internal = false;
   b.shader->info.num_ubos = 1;

   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 16), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *color = nir_fadd(&b, nir_fmul(&b, u0, u1), u0);
   /* Keep the same non-inline literal live in the main program with and
    * without asynchronous staging. */
   nir_def *pixel = nir_load_frag_coord(&b);
   nir_def *value = nir_channel(&b, pixel, 0);
   if (fetch) {
      b.shader->info.num_textures = 1;
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      nir_def *xy = nir_channels(&b, pixel, 3);
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_f2i32(&b, xy));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      value = &tex->def;
   }
   color = nir_fadd(&b, color, nir_fmul_imm(&b, value, 0.1234567f));
   nir_store_output(&b, color, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_large_cprog_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "g15_fs_large_cprog");
   b.shader->info.internal = false;
   b.shader->info.num_ubos = 1;

   /* Start with a UBO load (so preamble hoisting triggers) plus a single
    * 16-bit uniform from AGX_SYSVAL_TABLE_FS (sampler_handle[0], laid out
    * before AGX_SYSVAL_TABLE_ROOT) so every following 32-bit uniform from
    * AGX_SYSVAL_TABLE_ROOT lands at an odd TPS half and emits two 16-bit COPY
    * instructions. Importing all 32 VBO bases (64 dwords), 32 attrib clamps
    * (32 dwords), and 11 stat query addresses (22 dwords) pushes the
    * generated Ioto graphics program past bound + 512. */
   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *h0 = nir_u2f32(&b, nir_load_sampler_handle_agx(&b, nir_imm_int(&b, 0)));
   nir_def *acc = nir_fadd(&b, u0, nir_vec4(&b, h0, h0, h0, nir_imm_float(&b, 1.0f)));
   for (unsigned i = 0; i < PIPE_MAX_ATTRIBS; ++i) {
      nir_def *vb = nir_load_vbo_base_agx(&b, nir_imm_int(&b, i));
      nir_def *lo = nir_u2f32(&b, nir_unpack_64_2x32_split_x(&b, vb));
      nir_def *hi = nir_u2f32(&b, nir_unpack_64_2x32_split_y(&b, vb));
      nir_def *cl = nir_u2f32(&b, nir_load_attrib_clamp_agx(&b, nir_imm_int(&b, i)));
      acc = nir_fadd(&b, acc, nir_vec4(&b, lo, hi, cl, nir_imm_float(&b, 0.0f)));
   }
   for (unsigned i = 0; i < 11; ++i) {
      nir_def *st = nir_load_stat_query_address_poly(&b, .base = i);
      nir_def *lo = nir_u2f32(&b, nir_unpack_64_2x32_split_x(&b, st));
      nir_def *hi = nir_u2f32(&b, nir_unpack_64_2x32_split_y(&b, st));
      acc = nir_fadd(&b, acc, nir_vec4(&b, lo, hi, lo, hi));
   }

   nir_store_output(&b, acc, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = FRAG_RESULT_DATA0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static bool
find_hal200_fs_record(struct agx_device *dev, struct agx_batch *batch,
                      const uint8_t *vdm_start, const uint8_t *vdm_end,
                      struct agx_ppp_hal200_graphics_fields *out)
{
   struct agx_vdm_hal200_bind_pair pairs[AGX_VDM_HAL200_BIND_COUNT];
   bool found_tail = false;

   for (const uint8_t *p = vdm_start;
        p + AGX_VDM_HAL200_BIND_TAIL_LENGTH <= vdm_end; p += 4) {
      struct agx_vdm_hal200_bind_pair candidate[AGX_VDM_HAL200_BIND_COUNT];
      if (agx_vdm_hal200_bind_tail_unpack(
             dev->chip, p, AGX_VDM_HAL200_BIND_TAIL_LENGTH, candidate)) {
         memcpy(pairs, candidate, sizeof(pairs));
         found_tail = true;
      }
   }
   if (!found_tail)
      return false;

   const uint32_t fs_compact = pairs[1].context_offset;
   struct agx_bo *const *bos = batch->pool.bos.data;
   const size_t n_bos =
      util_dynarray_num_elements(&batch->pool.bos, struct agx_bo *);
   for (size_t i = 0; i < n_bos; ++i) {
      struct agx_bo *bo = bos[i];
      if (!bo || !bo->va)
         continue;
      const uint64_t alias =
         agx_batch_get_g17p_vdm_alias(batch, bo, bo->va->addr);
      uint64_t base_compact = 0;
      if (!alias || !agx_g17p_vdm_payload_compact(alias, &base_compact))
         continue;
      if (fs_compact < base_compact)
         continue;
      const uint64_t off = fs_compact - base_compact;
      if (off + AGX_PPP_HAL200_FS_LENGTH > bo->size)
         continue;
      const uint8_t *map = agx_bo_map(bo);
      if (!map)
         continue;
      return agx_ppp_hal200_graphics_core_unpack(
         dev->chip, AGX_PPP_HAL200_GRAPHICS_FS, map + off,
         AGX_PPP_HAL200_FS_LENGTH, out);
   }
   return false;
}

static void
check_hal200_fs_ti_resources(struct agx_device *dev, struct agx_batch *batch,
                             const uint8_t *vdm_start, const uint8_t *vdm_end,
                             const struct agx_compiled_shader *launched_fs,
                             bool expect_ti_nonzero)
{
   struct agx_ppp_hal200_graphics_fields fs_fields = {0};
   CHECK(find_hal200_fs_record(dev, batch, vdm_start, vdm_end, &fs_fields));

   uint8_t pair_bytes[8];
   memcpy(pair_bytes, &fs_fields.words[3], 4);
   memcpy(pair_bytes + 4, &fs_fields.words[4], 4);
   uint64_t stage_program = 0;
   uint32_t stage_template = 0;
   CHECK(agx_vdm_state_vertex_pipeline_pair_unpack(
      dev->chip, pair_bytes, sizeof(pair_bytes), &stage_program,
      &stage_template));
   CHECK(stage_program != 0);

   const uint32_t actual_ipr_quads = fs_fields.words[2] & 0xfffu;
   const uint32_t actual_spill_quads = (stage_template >> 3) & 0x3ffffu;

   const uint32_t expected_spill_quads =
      launched_fs->b.info.has_preamble
         ? ((launched_fs->b.info.preamble_scratch_size + 3u) >> 2)
         : 0u;
   const uint32_t expected_ipr_quads =
      launched_fs->b.info.has_preamble
         ? ((((uint32_t)launched_fs->b.info.agx3_preamble_staging_halfs * 2u +
              3u) >>
             2) +
            1u) &
              ~1u
         : 0u;

   if (expect_ti_nonzero)
      CHECK(expected_spill_quads > 0 || expected_ipr_quads > 0);
   CHECK(actual_ipr_quads == expected_ipr_quads);
   CHECK(actual_spill_quads == expected_spill_quads);
}

static nir_shader *
build_simple_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "g15_vs");
   b.shader->info.internal = false;
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_ubo_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "g15_vs_preamble");
   b.shader->info.internal = false;
   b.shader->info.next_stage = MESA_SHADER_FRAGMENT;
   b.shader->info.num_ubos = 1;

   nir_def *u0 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 0), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *u1 = nir_load_ubo(&b, 4, 32, nir_imm_int(&b, 0),
                              nir_imm_int(&b, 16), .align_mul = 16,
                              .range_base = 0, .range = 64);
   nir_def *uniform_pos = nir_fadd(&b, nir_fmul(&b, u0, u1), u0);
   nir_def *vid = nir_u2f32(&b, nir_load_vertex_id(&b));
   nir_def *pos = nir_vec4(&b, nir_fadd(&b, nir_channel(&b, uniform_pos, 0), vid),
                           nir_channel(&b, uniform_pos, 1),
                           nir_channel(&b, uniform_pos, 2),
                           nir_channel(&b, uniform_pos, 3));
   nir_store_output(&b, pos, nir_imm_int(&b, 0), .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static void
check_hal200_vs_ti_resources(struct agx_device *dev, const uint8_t *vdm_start,
                             const uint8_t *vdm_end,
                             const struct agx_compiled_shader *launched_vs,
                             bool expect_ti_nonzero)
{
   struct agx_vdm_state_update_info update = {0};
   bool found = false;

   for (const uint8_t *p = vdm_start;
        p + AGX_VDM_STATE_UPDATE_LENGTH <= vdm_end; p += 4) {
      struct agx_vdm_state_update_info candidate;
      if (agx_vdm_state_update_unpack(dev->chip, p, AGX_VDM_STATE_UPDATE_LENGTH,
                                      &candidate)) {
         update = candidate;
         found = true;
      }
   }
   CHECK(found);
   CHECK(update.pipeline != 0);

   const uint32_t expected_spill_quads =
      launched_vs->b.info.has_preamble
         ? ((launched_vs->b.info.preamble_scratch_size + 3u) >> 2)
         : 0u;
   const uint32_t expected_ipr_quads =
      launched_vs->b.info.has_preamble
         ? ((((uint32_t)launched_vs->b.info.agx3_preamble_staging_halfs * 2u +
              3u) >>
             2) +
            1u) &
              ~1u
         : 0u;

   if (expect_ti_nonzero)
      CHECK(expected_spill_quads > 0 || expected_ipr_quads > 0);
   if (launched_vs->b.info.has_preamble) {
      CHECK(update.raw_vertex_shader_word0 == (expected_ipr_quads << 8));
      CHECK(update.raw_pipeline_template == (expected_spill_quads << 3));
   } else {
      CHECK(update.raw_pipeline_template == 0);
   }
}

static uint32_t
load_le32(const uint8_t *p)
{
   uint32_t v;
   memcpy(&v, p, sizeof(v));
   return v;
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   static const driOptionDescription options[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct agx_device *dev = agx_device(screen);
   CHECK(dev->chip == AGX_CHIP_G15G);

   const char *env = getenv("ASAHI_SHIM_G15G_TI_SPILL_LAUNCH");
   const bool expect_spill = env && env[0] && strcmp(env, "0") != 0;
   CHECK(agx_dev_g15_spill_launch(dev) == expect_spill);
   CHECK(agx_dev_native_compute_preamble(dev) == expect_spill);
   CHECK(agx_dev_native_graphics_preamble(dev) == expect_spill);
   CHECK(!agx_chip_native_preamble(dev->chip));

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource ubo_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 256,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_CONSTANT_BUFFER,
   };
   struct pipe_resource *ubo = screen->resource_create(screen, &ubo_templ);
   CHECK(ubo);

   struct pipe_resource ssbo_templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = 4096,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_SHADER_BUFFER,
   };
   struct pipe_resource *ssbo = screen->resource_create(screen, &ssbo_templ);
   CHECK(ssbo);

   struct pipe_constant_buffer cb = {
      .buffer = ubo,
      .buffer_offset = 0,
      .buffer_size = 256,
   };
   struct pipe_shader_buffer sb = {
      .buffer = ssbo,
      .buffer_offset = 0,
      .buffer_size = 4096,
   };
   pctx->set_constant_buffer(pctx, MESA_SHADER_COMPUTE, 0, &cb);
   pctx->set_shader_buffers(pctx, MESA_SHADER_COMPUTE, 0, 1, &sb, 1u);

   struct pipe_compute_state cs_templ = {
      .ir_type = PIPE_SHADER_IR_NIR,
      .prog = build_ubo_ssbo_cs(),
   };
   void *cso = pctx->create_compute_state(pctx, &cs_templ);
   CHECK(cso);
   pctx->bind_compute_state(pctx, cso);

   const struct pipe_grid_info grid = {
      .block = {64, 1, 1},
      .grid = {4, 1, 1},
   };
   pctx->launch_grid(pctx, &grid);

   struct agx_uncompiled_shader *so = cso;
   CHECK(so->variants && _mesa_hash_table_num_entries(so->variants) == 1);
   struct hash_entry *entry = _mesa_hash_table_next_entry(so->variants, NULL);
   CHECK(entry);
   struct agx_compiled_shader *cs = entry->data;
   CHECK(cs && !cs->failed);
   CHECK(cs->b.info.has_preamble == expect_spill);

   struct agx_batch *batch = ctx->batch;
   CHECK(batch && !batch->native_rejected && batch->cdm.bo);
   const uint8_t *cdm_base = agx_bo_map(batch->cdm.bo);
   CHECK(cdm_base && batch->cdm.current > cdm_base);
   const size_t cdm_len = (size_t)(batch->cdm.current - cdm_base);
   CHECK(cdm_len >= 40);

   /* Word 3 of the packed direct CDM launch carries 0x40000000 | VA[47:40]
    * under the HAL200 spill-carrying layout, and bare 0x40 under the legacy
    * G15 layout. */
   const uint32_t word3 = load_le32(cdm_base + 12);
   if (expect_spill)
      CHECK((word3 & UINT32_C(0x40000000)) != 0);
   else
      CHECK(word3 == UINT32_C(0x40));

   pctx->flush(pctx, NULL, 0);
   pctx->bind_compute_state(pctx, NULL);
   pctx->delete_compute_state(pctx, cso);

   /* Verify fragment shader constant program and inline-blend NIR retention
    * also follow agx_dev_native_graphics_preamble(). */
   struct pipe_resource rt_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 16,
      .height0 = 16,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *rt = screen->resource_create(screen, &rt_templ);
   CHECK(rt);
   struct pipe_shader_state vs_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_simple_vs(),
   };
   struct pipe_shader_state fs_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_ubo_fs(false),
   };
   void *vs_cso = pctx->create_vs_state(pctx, &vs_templ);
   void *fs_cso = pctx->create_fs_state(pctx, &fs_templ);
   struct pipe_rasterizer_state rast = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .point_size = 1,
      .line_width = 1,
   };
   struct pipe_blend_state blend = {.rt[0].colormask = 0xf};
   struct pipe_depth_stencil_alpha_state depth = {0};
   void *rast_cso = pctx->create_rasterizer_state(pctx, &rast);
   void *blend_cso = pctx->create_blend_state(pctx, &blend);
   void *depth_cso = pctx->create_depth_stencil_alpha_state(pctx, &depth);
   void *ve_cso = pctx->create_vertex_elements_state(pctx, 0, NULL);
   CHECK(vs_cso && fs_cso && rast_cso && blend_cso && depth_cso && ve_cso);
   pctx->bind_vs_state(pctx, vs_cso);
   pctx->bind_fs_state(pctx, fs_cso);
   pctx->bind_rasterizer_state(pctx, rast_cso);
   pctx->bind_blend_state(pctx, blend_cso);
   pctx->bind_depth_stencil_alpha_state(pctx, depth_cso);
   pctx->bind_vertex_elements_state(pctx, ve_cso);
   struct pipe_framebuffer_state fb = {
      .width = 16,
      .height = 16,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs = {{.texture = rt, .format = rt_templ.format}},
   };
   struct pipe_viewport_state vp = {.scale = {8, 8, 0.5},
                                    .translate = {8, 8, 0.5}};
   pctx->set_framebuffer_state(pctx, &fb);
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_sample_mask(pctx, ~0u);
   pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, 0, &cb);
   struct pipe_draw_info dinfo = {.mode = MESA_PRIM_TRIANGLES, .instance_count = 1};
   struct pipe_draw_start_count_bias dsc = {.count = 3};
   struct agx_batch *gfx_batch = agx_get_batch(ctx);
   const uint8_t *vdm_start = gfx_batch->vdm.current;
   const unsigned draws_before = gfx_batch->draws;
   const unsigned refused_before = ctx->skipped_no_program;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
   CHECK(ctx->batch == gfx_batch && gfx_batch->draws == draws_before + 1);
   CHECK(ctx->skipped_no_program == refused_before);

   struct agx_uncompiled_shader *fs_so = fs_cso;
   CHECK(fs_so->variants && _mesa_hash_table_num_entries(fs_so->variants) == 1);
   struct hash_entry *fentry = _mesa_hash_table_next_entry(fs_so->variants, NULL);
   CHECK(fentry);
   struct agx_compiled_shader *fs = fentry->data;
   CHECK(fs && !fs->failed);
   CHECK(fs->b.info.has_preamble == expect_spill);
   CHECK(fs->b.info.agx3_staging_known && !fs->b.info.agx3_staging_halfs);
   CHECK(!fs->b.info.rodata.size_16);
   CHECK((fs->inline_blend_nir != NULL) == expect_spill);

   check_hal200_fs_ti_resources(dev, gfx_batch, vdm_start,
                                gfx_batch->vdm.current, fs, expect_spill);

   /* Verify inline-blend FS also populates HAL200 fragment TI resources from
    * agx_fs_launch_shader(ctx)->b.info (inline_blend_fs) rather than ctx->fs. */
   struct pipe_blend_state alpha_blend = {
      .rt[0] = {
         .blend_enable = 1,
         .rgb_func = PIPE_BLEND_ADD,
         .rgb_src_factor = PIPE_BLENDFACTOR_SRC_ALPHA,
         .rgb_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
         .alpha_func = PIPE_BLEND_ADD,
         .alpha_src_factor = PIPE_BLENDFACTOR_ONE,
         .alpha_dst_factor = PIPE_BLENDFACTOR_INV_SRC_ALPHA,
         .colormask = 0xf,
      },
   };
   void *alpha_blend_cso = pctx->create_blend_state(pctx, &alpha_blend);
   CHECK(alpha_blend_cso);
   pctx->bind_blend_state(pctx, alpha_blend_cso);

   const uint8_t *blend_vdm_start = gfx_batch->vdm.current;
   const unsigned blend_draws_before = gfx_batch->draws;
   const unsigned blend_refused_before = ctx->skipped_no_program;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
   CHECK(ctx->batch == gfx_batch && gfx_batch->draws == blend_draws_before + 1);
   CHECK(ctx->skipped_no_program == blend_refused_before);
   CHECK(ctx->linked.fs != NULL);
   if (expect_spill)
      CHECK(ctx->linked.fs->inline_blend_fs != NULL);
   else
      CHECK(ctx->linked.fs->inline_blend_fs == NULL);

   struct agx_compiled_shader *blend_launched =
      ctx->linked.fs->inline_blend_fs ? ctx->linked.fs->inline_blend_fs : fs;
   check_hal200_fs_ti_resources(dev, gfx_batch, blend_vdm_start,
                                gfx_batch->vdm.current, blend_launched,
                                expect_spill);

   /* Prove agx_g17p_draw_state() takes TI spill/staging from inline_blend_fs
    * (agx_fs_launch_shader(ctx)->b.info) rather than ctx->fs when they differ. */
   if (expect_spill && ctx->linked.fs->inline_blend_fs) {
      const unsigned saved_scratch = fs->b.info.preamble_scratch_size;
      const uint16_t saved_staging = fs->b.info.agx3_preamble_staging_halfs;
      fs->b.info.preamble_scratch_size = saved_scratch + 64u;
      fs->b.info.agx3_preamble_staging_halfs = saved_staging + 8u;
      ctx->dirty |= AGX_DIRTY_RS;
      const uint8_t *diff_vdm_start = gfx_batch->vdm.current;
      pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
      fs->b.info.preamble_scratch_size = saved_scratch;
      fs->b.info.agx3_preamble_staging_halfs = saved_staging;
      check_hal200_fs_ti_resources(dev, gfx_batch, diff_vdm_start,
                                   gfx_batch->vdm.current,
                                   ctx->linked.fs->inline_blend_fs, true);
   }

   pctx->bind_blend_state(pctx, blend_cso);

   /* A fetch stages coordinates in the main shader. Only firmware that
    * launches the UBO preamble can also take the promoted multiplier. */
   struct pipe_resource tex_templ = rt_templ;
   tex_templ.bind = PIPE_BIND_SAMPLER_VIEW;
   struct pipe_resource *tex = screen->resource_create(screen, &tex_templ);
   CHECK(tex);
   struct pipe_sampler_view view_templ;
   u_sampler_view_default_template(&view_templ, tex, tex->format);
   struct pipe_sampler_view *view =
      pctx->create_sampler_view(pctx, tex, &view_templ);
   CHECK(view);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 1, 0, &view);
   struct pipe_shader_state fetch_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_ubo_fs(true),
   };
   void *fetch_cso = pctx->create_fs_state(pctx, &fetch_templ);
   CHECK(fetch_cso);
   pctx->bind_fs_state(pctx, fetch_cso);
   const unsigned fetch_draws = gfx_batch->draws;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
   CHECK(gfx_batch->draws == fetch_draws + 1);
   CHECK(ctx->skipped_no_program == refused_before);
   const struct agx_shader_info *info_fs = &ctx->fs->b.info;
   CHECK(info_fs->has_preamble == expect_spill);
   CHECK(info_fs->agx3_staging_known && info_fs->agx3_staging_halfs);
   CHECK((info_fs->rodata.size_16 != 0) == expect_spill);
   pctx->bind_fs_state(pctx, fs_cso);
   pctx->delete_fs_state(pctx, fetch_cso);
   pctx->set_sampler_views(pctx, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
   pipe_sampler_view_reference(&view, NULL);
   pipe_resource_reference(&tex, NULL);

   /* Verify an FS constant program importing > 48 uniform dwords into TPS
    * inputs is not dropped due to an under-sized Ioto program allocation. */
   struct pipe_shader_state large_fs_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_large_cprog_fs(),
   };
   void *large_fs_cso = pctx->create_fs_state(pctx, &large_fs_templ);
   CHECK(large_fs_cso);
   pctx->bind_fs_state(pctx, large_fs_cso);
   for (unsigned i = 0; i < 16; ++i)
      pctx->set_constant_buffer(pctx, MESA_SHADER_FRAGMENT, i, &cb);
   struct pipe_shader_buffer sbs[32];
   for (unsigned i = 0; i < 32; ++i)
      sbs[i] = sb;
   pctx->set_shader_buffers(pctx, MESA_SHADER_FRAGMENT, 0, 32, sbs, 0u);

   const uint8_t *large_vdm_start = gfx_batch->vdm.current;
   const unsigned large_draws_before = gfx_batch->draws;
   const unsigned large_refused_before = ctx->skipped_no_program;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);

   struct agx_uncompiled_shader *large_fs_so = large_fs_cso;
   CHECK(large_fs_so->variants &&
         _mesa_hash_table_num_entries(large_fs_so->variants) == 1);
   struct hash_entry *lentry =
      _mesa_hash_table_next_entry(large_fs_so->variants, NULL);
   CHECK(lentry);
   struct agx_compiled_shader *large_fs = lentry->data;
   CHECK(large_fs && !large_fs->failed);
   CHECK(large_fs->b.info.has_preamble == expect_spill);
   if (expect_spill) {
      CHECK(large_fs->b.info.agx3_preamble_tps_inputs);
      CHECK(large_fs->b.info.agx3_preamble_inputs.count >= 200);
   }
   CHECK(ctx->batch == gfx_batch && gfx_batch->draws == large_draws_before + 1);
   CHECK(ctx->skipped_no_program == large_refused_before);
   CHECK(gfx_batch->g17p_fragment_program != 0);
   check_hal200_fs_ti_resources(dev, gfx_batch, large_vdm_start,
                                gfx_batch->vdm.current, large_fs, expect_spill);

   /* Verify vertex shader constant program and VDM state update TI resources
    * also follow agx_dev_native_graphics_preamble(), including cached patch
    * plan replay on a subsequent UBO rebind. */
   struct pipe_shader_state ubo_vs_templ = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = build_ubo_vs(),
   };
   void *ubo_vs_cso = pctx->create_vs_state(pctx, &ubo_vs_templ);
   CHECK(ubo_vs_cso);
   pctx->bind_vs_state(pctx, ubo_vs_cso);
   pctx->bind_fs_state(pctx, fs_cso);
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb);

   const uint8_t *vs_vdm_start = gfx_batch->vdm.current;
   const unsigned vs_draws_before = gfx_batch->draws;
   const unsigned vs_refused_before = ctx->skipped_no_program;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);

   struct agx_uncompiled_shader *ubo_vs_so = ubo_vs_cso;
   CHECK(ubo_vs_so->variants &&
         _mesa_hash_table_num_entries(ubo_vs_so->variants) == 1);
   struct hash_entry *ventry =
      _mesa_hash_table_next_entry(ubo_vs_so->variants, NULL);
   CHECK(ventry);
   struct agx_compiled_shader *ubo_vs = ventry->data;
   CHECK(ubo_vs && !ubo_vs->failed);
   CHECK(ubo_vs->b.info.has_preamble == expect_spill);
   CHECK(ctx->batch == gfx_batch && gfx_batch->draws == vs_draws_before + 1);
   CHECK(ctx->skipped_no_program == vs_refused_before);
   check_hal200_vs_ti_resources(dev, vs_vdm_start, gfx_batch->vdm.current,
                                ubo_vs, expect_spill);

   struct pipe_constant_buffer cb2 = cb;
   cb2.buffer_offset = 64;
   cb2.buffer_size = 64;
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb2);
   const uint8_t *vs_vdm_start2 = gfx_batch->vdm.current;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
   CHECK(ctx->batch == gfx_batch && gfx_batch->draws == vs_draws_before + 2);
   CHECK(ctx->skipped_no_program == vs_refused_before);
   check_hal200_vs_ti_resources(dev, vs_vdm_start2, gfx_batch->vdm.current,
                                ubo_vs, expect_spill);

   /* Third draw exercises agx_draw_vbo_repeat() with a vertex constant
    * program (or without one on legacy G15). */
   struct pipe_constant_buffer cb3 = cb;
   cb3.buffer_offset = 128;
   cb3.buffer_size = 64;
   pctx->set_constant_buffer(pctx, MESA_SHADER_VERTEX, 0, &cb3);
   const uint8_t *vs_vdm_start3 = gfx_batch->vdm.current;
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
   CHECK(ctx->batch == gfx_batch && gfx_batch->draws == vs_draws_before + 3);
   CHECK(ctx->skipped_no_program == vs_refused_before);
   check_hal200_vs_ti_resources(dev, vs_vdm_start3, gfx_batch->vdm.current,
                                ubo_vs, expect_spill);

   pctx->flush(pctx, NULL, 0);

   /* Verify legacy G15 depth compression admission across 1x/2x/4x 2D and
    * 1L/2L 2D-array Z32F/Z16 targets, submitting a real render for each Z32F
    * shape through the drm-shim ZLS gate. */
   CHECK(agx_dev_g15_legacy_zls_compression_restricted(dev) == !expect_spill);
   pctx->bind_fs_state(pctx, fs_cso);
   const struct {
      enum pipe_texture_target target;
      enum pipe_format format;
      unsigned samples;
      unsigned layers;
   } depth_cases[] = {
      {PIPE_TEXTURE_2D, PIPE_FORMAT_Z32_FLOAT, 1, 1},
      {PIPE_TEXTURE_2D, PIPE_FORMAT_Z16_UNORM, 1, 1},
      {PIPE_TEXTURE_2D, PIPE_FORMAT_Z32_FLOAT, 2, 1},
      {PIPE_TEXTURE_2D, PIPE_FORMAT_Z32_FLOAT, 4, 1},
      {PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_Z32_FLOAT, 1, 1},
      {PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_Z32_FLOAT, 1, 2},
      {PIPE_TEXTURE_2D_ARRAY, PIPE_FORMAT_Z16_UNORM, 1, 2},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(depth_cases); ++i) {
      struct pipe_resource dt = {
         .target = depth_cases[i].target,
         .format = depth_cases[i].format,
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = depth_cases[i].layers,
         .nr_samples = depth_cases[i].samples,
         .nr_storage_samples = depth_cases[i].samples,
         .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *dr = screen->resource_create(screen, &dt);
      CHECK(dr);
      const bool single_1x =
         depth_cases[i].samples <= 1 && depth_cases[i].layers <= 1;
      CHECK(agx_resource(dr)->layout.compressed == (single_1x || expect_spill));

      if (depth_cases[i].format == PIPE_FORMAT_Z32_FLOAT) {
         struct pipe_framebuffer_state zfb = {
            .width = 64,
            .height = 64,
            .layers = depth_cases[i].layers,
            .samples = depth_cases[i].samples,
            .zsbuf = {
               .texture = dr,
               .format = PIPE_FORMAT_Z32_FLOAT,
               .first_layer = 0,
               .last_layer = depth_cases[i].layers - 1,
            },
         };
         const uint64_t submits_before = test_submits_ok;
         const uint64_t errors_before = test_submits_err;
         const uint64_t renders_before = test_render_cmds;
         pctx->set_framebuffer_state(pctx, &zfb);
         const union pipe_color_union zero_col = {0};
         pctx->clear(pctx, PIPE_CLEAR_DEPTH, 0, 0, NULL, &zero_col, 1.0, 0);
         pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
         pctx->flush(pctx, NULL, 0);
         CHECK(test_submits_ok > submits_before &&
               test_submits_err == errors_before);
         CHECK(test_render_cmds > renders_before);
         CHECK(test_last_render_layers == depth_cases[i].layers);
         CHECK((test_last_render_depth_comp != 0) ==
               (single_1x || expect_spill));
         CHECK(test_last_render_stencil_comp == 0);
      }
      pipe_resource_reference(&dr, NULL);
   }

   /* Binding a 1-layer compressed Z32F attachment alongside a 2-layer colour
    * attachment must pre-decompress depth on legacy G15 so layers=2 submits
    * cleanly with depth.comp_base == 0. */
   struct pipe_resource z1_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_Z32_FLOAT,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource c2_templ = {
      .target = PIPE_TEXTURE_2D_ARRAY,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 2,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *z1 = screen->resource_create(screen, &z1_templ);
   struct pipe_resource *c2 = screen->resource_create(screen, &c2_templ);
   CHECK(z1 && c2 && agx_resource(z1)->layout.compressed);
   struct pipe_framebuffer_state mixed_fb = {
      .width = 64,
      .height = 64,
      .nr_cbufs = 1,
      .cbufs[0] = {
         .texture = c2,
         .format = PIPE_FORMAT_R8G8B8A8_UNORM,
         .first_layer = 0,
         .last_layer = 1,
      },
      .zsbuf = {
         .texture = z1,
         .format = PIPE_FORMAT_Z32_FLOAT,
         .first_layer = 0,
         .last_layer = 0,
      },
   };
   const uint64_t mix_submits = test_submits_ok;
   const uint64_t mix_errors = test_submits_err;
   const uint64_t mix_renders = test_render_cmds;
   pctx->set_framebuffer_state(pctx, &mixed_fb);
   CHECK(agx_resource(z1)->layout.compressed == expect_spill);
   /* Write depth: a plane that no draw uses isn't attached. */
   struct pipe_depth_stencil_alpha_state z_write = {0};
   z_write.depth_enabled = true;
   z_write.depth_writemask = true;
   z_write.depth_func = PIPE_FUNC_ALWAYS;
   void *z_write_cso = pctx->create_depth_stencil_alpha_state(pctx, &z_write);
   CHECK(z_write_cso);
   pctx->bind_depth_stencil_alpha_state(pctx, z_write_cso);
   pctx->draw_vbo(pctx, &dinfo, 0, NULL, &dsc, 1);
   pctx->flush(pctx, NULL, 0);
   pctx->bind_depth_stencil_alpha_state(pctx, depth_cso);
   pctx->delete_depth_stencil_alpha_state(pctx, z_write_cso);
   CHECK(test_submits_ok > mix_submits && test_submits_err == mix_errors);
   CHECK(test_render_cmds > mix_renders && test_last_render_layers == 2);
   CHECK((test_last_render_depth_comp != 0) == expect_spill);
   struct pipe_framebuffer_state empty_fb = {0};
   pctx->set_framebuffer_state(pctx, &empty_fb);
   pipe_resource_reference(&c2, NULL);
   pipe_resource_reference(&z1, NULL);

   /* On legacy G15, GPU_TILED_COMPRESSED dma-buf imports bound for
    * depth/stencil reject stencil and layered or multisampled depth, while
    * single-sample, single-layer depth and sample-only imports stay
    * compressed; 27.2 G15 stays unchanged. */
   FILE *tmp = tmpfile();
   CHECK(tmp);
   int prime_fd = fileno(tmp);
   CHECK(ftruncate(prime_fd, 65536) == 0);
   const enum pipe_format import_fmts[] = {
      PIPE_FORMAT_S8_UINT,
      PIPE_FORMAT_Z32_FLOAT,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(import_fmts); ++i) {
      const unsigned stride = util_format_get_stride(import_fmts[i], 64);
      struct drm_asahi_gem_create gem_ds = {.size = 65536};
      CHECK(!drmIoctl(dev->fd, DRM_IOCTL_ASAHI_GEM_CREATE, &gem_ds));
      test_prime_fd = prime_fd;
      test_prime_handle = gem_ds.handle;
      struct winsys_handle wh = {
         .type = WINSYS_HANDLE_TYPE_FD,
         .handle = (unsigned)prime_fd,
         .stride = stride,
         .modifier = DRM_FORMAT_MOD_APPLE_GPU_TILED_COMPRESSED,
      };
      struct pipe_resource templ = {
         .target = PIPE_TEXTURE_2D,
         .format = import_fmts[i],
         .width0 = 64,
         .height0 = 64,
         .depth0 = 1,
         .array_size = 1,
         .bind = PIPE_BIND_DEPTH_STENCIL | PIPE_BIND_SAMPLER_VIEW,
      };
      struct pipe_resource *ds_imp =
         screen->resource_from_handle(screen, &templ, &wh, 0);
      if (expect_spill || import_fmts[i] == PIPE_FORMAT_Z32_FLOAT) {
         CHECK(ds_imp && agx_resource(ds_imp)->layout.compressed);
         pipe_resource_reference(&ds_imp, NULL);
      } else {
         CHECK(!ds_imp);
         struct drm_gem_close close_req = {.handle = gem_ds.handle};
         drmIoctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_req);
      }

      if (!expect_spill && import_fmts[i] == PIPE_FORMAT_Z32_FLOAT) {
         struct pipe_resource layered = templ, msaa = templ;
         layered.target = PIPE_TEXTURE_2D_ARRAY;
         layered.array_size = 2;
         msaa.nr_samples = msaa.nr_storage_samples = 4;
         CHECK(!screen->resource_from_handle(screen, &layered, &wh, 0));
         CHECK(!screen->resource_from_handle(screen, &msaa, &wh, 0));
      }

      struct drm_asahi_gem_create gem_s = {.size = 65536};
      CHECK(!drmIoctl(dev->fd, DRM_IOCTL_ASAHI_GEM_CREATE, &gem_s));
      test_prime_handle = gem_s.handle;
      templ.bind = PIPE_BIND_SAMPLER_VIEW;
      struct pipe_resource *sampled =
         screen->resource_from_handle(screen, &templ, &wh, 0);
      CHECK(sampled && agx_resource(sampled)->layout.compressed);
      pipe_resource_reference(&sampled, NULL);
      test_prime_fd = -1;
      test_prime_handle = 0;
   }
   fclose(tmp);

   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->bind_rasterizer_state(pctx, NULL);
   pctx->bind_blend_state(pctx, NULL);
   pctx->bind_depth_stencil_alpha_state(pctx, NULL);
   pctx->bind_vertex_elements_state(pctx, NULL);
   pctx->delete_vs_state(pctx, ubo_vs_cso);
   pctx->delete_vs_state(pctx, vs_cso);
   pctx->delete_fs_state(pctx, large_fs_cso);
   pctx->delete_fs_state(pctx, fs_cso);
   pctx->delete_rasterizer_state(pctx, rast_cso);
   pctx->delete_blend_state(pctx, alpha_blend_cso);
   pctx->delete_blend_state(pctx, blend_cso);
   pctx->delete_depth_stencil_alpha_state(pctx, depth_cso);
   pctx->delete_vertex_elements_state(pctx, ve_cso);
   pipe_resource_reference(&rt, NULL);
   pipe_resource_reference(&ssbo, NULL);
   pipe_resource_reference(&ubo, NULL);
   pctx->destroy(pctx);
   screen->destroy(screen);
   close(fd);

   printf("PASS g15 compute preamble (spill_launch=%d, has_preamble=%d, word3=0x%08x)\n",
          (int)expect_spill, (int)expect_spill, word3);
   return 0;
}
