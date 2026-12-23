/* Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

/* Verify under the no-op DRM shim on AGX2 (G13G, G14G) that agx_encode_state()
 * sets Cull 2 rasterizer_discard and re-emits Cull 2 when rasterizer discard
 * toggles between draws with unchanged varyings.
 * This test does not execute GPU work.
 */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx_pack.h"
#include "compiler/nir/nir_builder.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/u_simple_shaders.h"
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

struct ppp_cull_seen {
   bool has_cull;
   bool cull_discard;
   bool has_cull_2;
   bool cull_2_discard;
};

static const uint8_t *
pool_lookup(struct agx_pool *pool, uint64_t addr, size_t len)
{
   util_dynarray_foreach(&pool->bos, struct agx_bo *, bop) {
      struct agx_bo *bo = *bop;
      if (addr >= bo->va->addr && addr + len <= bo->va->addr + bo->size)
         return (const uint8_t *)agx_bo_map(bo) + (addr - bo->va->addr);
   }
   return NULL;
}

static void
inspect_ppp_record(const uint8_t *rec, size_t len, struct ppp_cull_seen *out)
{
   CHECK(len >= AGX_PPP_HEADER_LENGTH);
   agx_unpack(NULL, rec, PPP_HEADER, hdr);
   size_t off = AGX_PPP_HEADER_LENGTH;

#define SKIP(field, STRUCT)                                                    \
   if (hdr.field)                                                              \
      off += AGX_##STRUCT##_LENGTH;
   SKIP(fragment_control, FRAGMENT_CONTROL);
   SKIP(fragment_control_2, FRAGMENT_CONTROL);
   SKIP(fragment_front_face, FRAGMENT_FACE);
   SKIP(fragment_front_face_2, FRAGMENT_FACE_2);
   SKIP(fragment_front_stencil, FRAGMENT_STENCIL);
   SKIP(fragment_back_face, FRAGMENT_FACE);
   SKIP(fragment_back_face_2, FRAGMENT_FACE_2);
   SKIP(fragment_back_stencil, FRAGMENT_STENCIL);
   SKIP(depth_bias_scissor, DEPTH_BIAS_SCISSOR);
   if (hdr.region_clip)
      off += hdr.viewport_count * AGX_REGION_CLIP_LENGTH;
   if (hdr.viewport)
      off += AGX_VIEWPORT_CONTROL_LENGTH +
             hdr.viewport_count * AGX_VIEWPORT_LENGTH;
   SKIP(w_clamp, W_CLAMP);
   SKIP(output_select, OUTPUT_SELECT);
   SKIP(varying_counts_32, VARYING_COUNTS);
   SKIP(varying_counts_16, VARYING_COUNTS);
#undef SKIP

   if (hdr.cull) {
      CHECK(off + AGX_CULL_LENGTH <= len);
      agx_unpack(NULL, rec + off, CULL, cull);
      out->has_cull = true;
      out->cull_discard = cull.rasterizer_discard;
      off += AGX_CULL_LENGTH;
   }
   if (hdr.cull_2) {
      CHECK(off + AGX_CULL_2_LENGTH <= len);
      agx_unpack(NULL, rec + off, CULL_2, cull2);
      out->has_cull_2 = true;
      out->cull_2_discard = cull2.rasterizer_discard;
      off += AGX_CULL_2_LENGTH;
   }
}

static void
walk_agx2_vdm(struct agx_pool *pool, const uint8_t *begin, const uint8_t *end,
              struct ppp_cull_seen *out)
{
   memset(out, 0, sizeof(*out));
   const uint8_t *p = begin;
   while (p < end) {
      enum agx_vdm_block_type type = p[3] >> 5;
      switch (type) {
      case AGX_VDM_BLOCK_TYPE_BARRIER:
         p += AGX_VDM_BARRIER_LENGTH;
         break;
      case AGX_VDM_BLOCK_TYPE_PPP_STATE_UPDATE: {
         agx_unpack(NULL, p, PPP_STATE, cmd);
         const uint64_t addr = ((uint64_t)cmd.pointer_hi << 32) | cmd.pointer_lo;
         const size_t bytes = cmd.size_words * 4u;
         const uint8_t *rec = pool_lookup(pool, addr, bytes);
         CHECK(rec);
         inspect_ppp_record(rec, bytes, out);
         p += AGX_PPP_STATE_LENGTH;
         break;
      }
      case AGX_VDM_BLOCK_TYPE_VDM_STATE_UPDATE: {
         agx_unpack(NULL, p, VDM_STATE, hdr);
         size_t len = AGX_VDM_STATE_LENGTH;
         if (hdr.restart_index_present)
            len += AGX_VDM_STATE_RESTART_INDEX_LENGTH;
         if (hdr.vertex_shader_word_0_present)
            len += AGX_VDM_STATE_VERTEX_SHADER_WORD_0_LENGTH;
         if (hdr.vertex_shader_word_1_present)
            len += AGX_VDM_STATE_VERTEX_SHADER_WORD_1_LENGTH;
         if (hdr.vertex_outputs_present)
            len += AGX_VDM_STATE_VERTEX_OUTPUTS_LENGTH;
         if (hdr.tessellation_present)
            len += AGX_VDM_STATE_TESSELLATION_LENGTH;
         if (hdr.vertex_unknown_present)
            len += AGX_VDM_STATE_VERTEX_UNKNOWN_LENGTH;
         if (hdr.tessellation_scale_present)
            len += AGX_VDM_STATE_TESSELLATION_SCALE_LENGTH;
         p += hdr.tessellation_scale_present ? len : ALIGN_POT(len, 8);
         break;
      }
      case AGX_VDM_BLOCK_TYPE_INDEX_LIST: {
         agx_unpack(NULL, p, INDEX_LIST, hdr);
         size_t len = AGX_INDEX_LIST_LENGTH;
         if (hdr.index_buffer_present)
            len += AGX_INDEX_LIST_BUFFER_LO_LENGTH;
         if (hdr.index_count_present)
            len += AGX_INDEX_LIST_COUNT_LENGTH;
         if (hdr.instance_count_present)
            len += AGX_INDEX_LIST_INSTANCES_LENGTH;
         if (hdr.start_present)
            len += AGX_INDEX_LIST_START_LENGTH;
         if (hdr.indirect_buffer_present)
            len += AGX_INDEX_LIST_INDIRECT_BUFFER_LENGTH;
         if (hdr.index_buffer_size_present)
            len += AGX_INDEX_LIST_BUFFER_SIZE_LENGTH;
         p += len;
         break;
      }
      default:
         fprintf(stderr, "unexpected AGX2 VDM block type %u\n", type);
         exit(1);
      }
   }
   CHECK(p == end);
}

static void *
create_vs(struct pipe_context *pipe)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "discard cull2 VS");
   nir_store_output(&b, nir_imm_vec4(&b, 0, 0, 0, 1), nir_imm_int(&b, 0),
                    .base = 0, .write_mask = 0xf,
                    .io_semantics.location = VARYING_SLOT_POS);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pipe->create_vs_state(pipe, &state);
   CHECK(vs);
   return vs;
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache dinfo = {0}, doptions = {0};
   driParseOptionInfo(&dinfo, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &doptions,
      .options_info = &dinfo,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);
   struct agx_context *ctx = agx_context(pipe);

   struct pipe_resource tmpl = {
      .target = PIPE_TEXTURE_2D,
      .format = PIPE_FORMAT_R8G8B8A8_UNORM,
      .width0 = 64,
      .height0 = 64,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_RENDER_TARGET,
   };
   struct pipe_resource *color = screen->resource_create(screen, &tmpl);
   CHECK(color);

   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .nr_cbufs = 1,
   };
   fb.cbufs[0].texture = color;
   fb.cbufs[0].format = color->format;
   pipe->set_framebuffer_state(pipe, &fb);

   struct pipe_viewport_state vp = {
      .scale = {32, 32, 0.5f},
      .translate = {32, 32, 0.5f},
   };
   pipe->set_viewport_states(pipe, 0, 1, &vp);

   struct pipe_blend_state blend = {0};
   blend.rt[0].colormask = PIPE_MASK_RGBA;
   void *blend_cso = pipe->create_blend_state(pipe, &blend);
   pipe->bind_blend_state(pipe, blend_cso);

   struct pipe_depth_stencil_alpha_state dsa = {0};
   void *dsa_cso = pipe->create_depth_stencil_alpha_state(pipe, &dsa);
   pipe->bind_depth_stencil_alpha_state(pipe, dsa_cso);

   void *elements = pipe->create_vertex_elements_state(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, elements);
   void *vs = create_vs(pipe);
   void *fs = util_make_fragment_passthrough_shader(
      pipe, TGSI_SEMANTIC_COLOR, TGSI_INTERPOLATE_CONSTANT, true);
   pipe->bind_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, fs);

   struct pipe_rasterizer_state rs_normal = {
      .depth_clip_near = true,
      .depth_clip_far = true,
      .rasterizer_discard = false,
   };
   struct pipe_rasterizer_state rs_discard = rs_normal;
   rs_discard.rasterizer_discard = true;
   void *rast_normal = pipe->create_rasterizer_state(pipe, &rs_normal);
   void *rast_discard = pipe->create_rasterizer_state(pipe, &rs_discard);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias range = {.count = 3};

   /* Draw 1: normal (not discarded). */
   pipe->bind_rasterizer_state(pipe, rast_normal);
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch);
   uint8_t *vdm0 = batch->vdm.current;
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
   CHECK(ctx->batch == batch && batch->vdm.current > vdm0);
   struct ppp_cull_seen seen;
   walk_agx2_vdm(&batch->pool, vdm0, batch->vdm.current, &seen);
   CHECK(seen.has_cull && !seen.cull_discard);
   CHECK(seen.has_cull_2 && !seen.cull_2_discard);

   /* Draw 2: toggle rasterizer_discard on with identical shaders/varyings. */
   pipe->bind_rasterizer_state(pipe, rast_discard);
   uint8_t *vdm1 = batch->vdm.current;
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
   CHECK(ctx->batch == batch && batch->vdm.current > vdm1);
   walk_agx2_vdm(&batch->pool, vdm1, batch->vdm.current, &seen);
   CHECK(seen.has_cull && seen.cull_discard);
   CHECK(seen.has_cull_2 && seen.cull_2_discard);

   /* Draw 3: toggle rasterizer_discard back off with identical shaders/varyings. */
   pipe->bind_rasterizer_state(pipe, rast_normal);
   uint8_t *vdm2 = batch->vdm.current;
   pipe->draw_vbo(pipe, &info, 0, NULL, &range, 1);
   CHECK(ctx->batch == batch && batch->vdm.current > vdm2);
   walk_agx2_vdm(&batch->pool, vdm2, batch->vdm.current, &seen);
   CHECK(seen.has_cull && !seen.cull_discard);
   CHECK(seen.has_cull_2 && !seen.cull_2_discard);

   pipe->flush(pipe, NULL, 0);

   pipe->bind_rasterizer_state(pipe, NULL);
   pipe->delete_rasterizer_state(pipe, rast_normal);
   pipe->delete_rasterizer_state(pipe, rast_discard);
   pipe->bind_vs_state(pipe, NULL);
   pipe->delete_vs_state(pipe, vs);
   pipe->bind_fs_state(pipe, NULL);
   pipe->delete_fs_state(pipe, fs);
   pipe->bind_blend_state(pipe, NULL);
   pipe->delete_blend_state(pipe, blend_cso);
   pipe->bind_depth_stencil_alpha_state(pipe, NULL);
   pipe->delete_depth_stencil_alpha_state(pipe, dsa_cso);
   pipe_resource_reference(&color, NULL);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, elements);
   pipe->destroy(pipe);
   screen->destroy(screen);
   driDestroyOptionCache(&dinfo);
   close(fd);
   return 0;
}
