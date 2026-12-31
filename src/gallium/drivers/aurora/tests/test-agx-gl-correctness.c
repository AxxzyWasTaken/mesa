/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Unit tests for Gallium Aurora OpenGL correctness fixes across DRM-shim chips:
 *  - Gen9 MSAA in-place decompression allocates and duplicates sampler slot 1
 *  - G18G native MSAA tilebuffer spills keep epilog.fs.native_spills enabled
 *  - agx_draw_patches() unbinds internally bound passthrough_tcs on every exit
 *  - agx_delete_shader_state() clears cached shader/linked/batch/repeat pointers
 *    and publishes cross-context shader deletion generation against ABA reuse
 *  - M5 CPU transform feedback executes once for non-resident MRT draws
 *  - M5 CPU vertex/geometry SSBO shadow buffers deduplicate overlapping ranges
 */
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_chip.h"
#include "aurora/lib/agx_linker.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_xfb_info.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "util/driconf.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_native_descriptor.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__,      \
                 #expr);                                                       \
         abort();                                                              \
      }                                                                        \
   } while (0)

static struct pipe_resource *
create_tex2d(struct pipe_screen *screen, enum pipe_format fmt, unsigned w,
             unsigned h, unsigned samples, unsigned layers)
{
   struct pipe_resource templ = {
      .target = layers > 1 ? PIPE_TEXTURE_2D_ARRAY : PIPE_TEXTURE_2D,
      .format = fmt,
      .width0 = w,
      .height0 = h,
      .depth0 = 1,
      .array_size = layers,
      .nr_samples = samples,
      .nr_storage_samples = samples,
      .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW,
   };
   struct pipe_resource *rsrc = screen->resource_create(screen, &templ);
   CHECK(rsrc);
   return rsrc;
}

static struct pipe_resource *
create_buffer(struct pipe_screen *screen, unsigned size, const void *init)
{
   struct pipe_resource templ = {
      .target = PIPE_BUFFER,
      .format = PIPE_FORMAT_R8_UNORM,
      .width0 = size,
      .height0 = 1,
      .depth0 = 1,
      .array_size = 1,
      .bind = PIPE_BIND_VERTEX_BUFFER | PIPE_BIND_SHADER_BUFFER |
              PIPE_BIND_STREAM_OUTPUT | PIPE_BIND_CONSTANT_BUFFER,
   };
   struct pipe_resource *buf = screen->resource_create(screen, &templ);
   CHECK(buf);
   if (init) {
      struct agx_resource *rsrc = agx_resource(buf);
      memcpy(agx_bo_map(rsrc->bo), init, size);
      BITSET_SET(rsrc->data_valid, 0);
      agx_valid_buffer_range_add(rsrc, 0, size);
   }
   return buf;
}

static void *
create_default_rast(struct pipe_context *pctx)
{
   struct pipe_rasterizer_state rs = {
      .front_ccw = true,
      .cull_face = PIPE_FACE_NONE,
      .fill_front = PIPE_POLYGON_MODE_FILL,
      .fill_back = PIPE_POLYGON_MODE_FILL,
      .depth_clip_near = true,
      .depth_clip_far = true,
      .half_pixel_center = true,
      .bottom_edge_rule = true,
      .point_size = 1.0f,
      .line_width = 1.0f,
   };
   void *cso = pctx->create_rasterizer_state(pctx, &rs);
   CHECK(cso);
   return cso;
}

static void *
create_default_blend(struct pipe_context *pctx, unsigned nr_cbufs)
{
   struct pipe_blend_state bs = {0};
   for (unsigned i = 0; i < nr_cbufs && i < PIPE_MAX_COLOR_BUFS; ++i)
      bs.rt[i].colormask = PIPE_MASK_RGBA;
   void *cso = pctx->create_blend_state(pctx, &bs);
   CHECK(cso);
   return cso;
}

static void *
create_default_zsa(struct pipe_context *pctx)
{
   struct pipe_depth_stencil_alpha_state zsa = {0};
   void *cso = pctx->create_depth_stencil_alpha_state(pctx, &zsa);
   CHECK(cso);
   return cso;
}

static void *
create_default_velems(struct pipe_context *pctx)
{
   struct pipe_vertex_element ve = {
      .src_offset = 0,
      .vertex_buffer_index = 0,
      .src_format = PIPE_FORMAT_R32G32B32A32_FLOAT,
      .src_stride = 16,
   };
   void *cso = pctx->create_vertex_elements_state(pctx, 1, &ve);
   CHECK(cso);
   return cso;
}

static void
bind_viewport_scissor(struct pipe_context *pctx, unsigned w, unsigned h)
{
   struct pipe_viewport_state vp = {
      .scale = {w * 0.5f, h * 0.5f, 0.5f},
      .translate = {w * 0.5f, h * 0.5f, 0.5f},
   };
   struct pipe_scissor_state sc = {.maxx = w, .maxy = h};
   pctx->set_viewport_states(pctx, 0, 1, &vp);
   pctx->set_scissor_states(pctx, 0, 1, &sc);
}

static void *
create_simple_vs(struct pipe_context *pctx, float bias_x)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "simple_vs");
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *in = nir_load_input(&b, 4, 32, zero, .base = 0,
                                .io_semantics.location = VERT_ATTRIB_GENERIC0,
                                .io_semantics.num_slots = 1);
   nir_def *pos = nir_vec4(
      &b, nir_fadd_imm(&b, nir_channel(&b, in, 0), bias_x),
      nir_channel(&b, in, 1), nir_channel(&b, in, 2), nir_channel(&b, in, 3));
   nir_store_output(&b, pos, zero, .base = 0, .write_mask = 0xf,
                    .src_type = nir_type_float32,
                    .io_semantics.location = VARYING_SLOT_POS);
   b.shader->info.inputs_read = VERT_BIT_GENERIC0;
   b.shader->info.outputs_written = VARYING_BIT_POS;
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

static void *
create_mrt_fs(struct pipe_context *pctx, unsigned nr_rts, bool sample_tex)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "mrt_fs");
   b.shader->info.io_lowered = true;

   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *col;
   if (sample_tex) {
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->op = nir_texop_txf;
      tex->dest_type = nir_type_float32;
      tex->coord_components = 2;
      tex->texture_index = 0;
      tex->sampler_index = 0;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_imm_ivec2(&b, 0, 0));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      col = &tex->def;
      b.shader->info.textures_used[0] = 1;
   } else {
      col = nir_imm_vec4(&b, 0.25f, 0.5f, 0.75f, 1.0f);
   }

   for (unsigned rt = 0; rt < nr_rts; ++rt) {
      nir_store_output(&b, col, zero, .write_mask = 0xf,
                       .src_type = nir_type_float32,
                       .io_semantics.location = FRAG_RESULT_DATA0 + rt);
      b.shader->info.outputs_written |= BITFIELD64_BIT(FRAG_RESULT_DATA0 + rt);
   }
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *fs = pctx->create_fs_state(pctx, &state);
   CHECK(fs);
   return fs;
}

static void *
create_simple_tes(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TESS_EVAL, &agx_nir_options, "simple_tes");
   b.shader->info.tess._primitive_mode = TESS_PRIMITIVE_TRIANGLES;
   b.shader->info.tess.spacing = TESS_SPACING_EQUAL;

   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());
   nir_def *tc = nir_load_tess_coord(&b);
   nir_store_var(&b, out_pos,
                 nir_vec4(&b, nir_channel(&b, tc, 0), nir_channel(&b, tc, 1),
                          nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *tes = pctx->create_tes_state(pctx, &state);
   CHECK(tes);
   return tes;
}

static void *
create_simple_gs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "simple_gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;

   nir_variable *in_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_POS,
      glsl_array_type(glsl_vec4_type(), 0, 0));
   in_pos->type = glsl_array_type(glsl_vec4_type(), 3, 0);
   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());

   for (unsigned v = 0; v < 3; ++v) {
      nir_store_var(&b, out_pos, nir_load_array_var_imm(&b, in_pos, v), 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *gs = pctx->create_gs_state(pctx, &state);
   CHECK(gs);
   return gs;
}

static void
flush_and_wait(struct pipe_screen *screen, struct pipe_context *pctx)
{
   struct pipe_fence_handle *fence = NULL;
   pctx->flush(pctx, &fence, 0);
   if (fence) {
      CHECK(screen->fence_finish(screen, pctx, fence, OS_TIMEOUT_INFINITE));
      screen->fence_reference(screen, &fence, NULL);
   }
}

/* H64: Gen9 MSAA agx_decompress_inplace() must allocate 2 sampler slots and
 * duplicate the native txf sampler into slot 1 because staged MSAA texel fetch
 * selects sampler index 1 on Gen9 (AGX3B). */
static void
test_h64_msaa_decompress_sampler_slots(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   if (agx_chip_descriptor_generation(dev->chip) != AGX_DESCRIPTOR_GENERATION_9)
      return;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   const unsigned sampler_size = agx_chip_sampler_heap_element_size(dev->chip);
   CHECK(sampler_size == AGX_GALLIUM_SAMPLER_AGX3_SIZE);

   struct agx_gallium_sampler_descriptor expected = {0};
   CHECK(agx_gallium_pack_g17p_txf_sampler(dev->chip, &expected));

   const struct {
      unsigned samples;
      unsigned layers;
   } cases[] = {
      {1, 1},
      {1, 2},
      {2, 1},
      {4, 1},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(cases); ++c) {
      struct pipe_resource *tex =
         create_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64,
                      cases[c].samples, cases[c].layers);
      struct agx_resource *rsrc = agx_resource(tex);
      CHECK(rsrc->layout.compressed);
      CHECK(rsrc->layout.sample_count_sa == cases[c].samples);

      struct agx_batch *batch = agx_get_compute_batch(ctx);
      CHECK(batch);

      /* Prime the transient pool BO and poison the upcoming space so an
       * unallocated or unwritten sampler slot 1 is guaranteed to fail memcmp. */
      struct agx_ptr prime = agx_pool_alloc_aligned(&batch->pool, 64, 64);
      CHECK(prime.cpu && batch->pool.transient_bo);
      const size_t base_off = align64(batch->pool.transient_offset, 64);
      CHECK(base_off + 512 <= batch->pool.transient_bo->size);
      uint8_t *pool_cpu = agx_bo_map(batch->pool.transient_bo);
      CHECK(pool_cpu);
      memset(pool_cpu + base_off, 0xA5, 512);

      struct pipe_surface surf = {
         .texture = tex,
         .format = tex->format,
         .level = 0,
         .first_layer = 0,
         .last_layer = cases[c].layers - 1,
      };
      agx_decompress_inplace(batch, &surf, "H64 MSAA decompress sampler test");
      CHECK(!batch->native_rejected);

      /* agx_decompress_inplace allocates tex_desc (32B, align 64 -> base_off),
       * then sampler (sampler_count * sampler_size, align 64 -> base_off + 64). */
      const uint8_t *sampler_slot0 = pool_cpu + base_off + 64;
      const uint8_t *sampler_slot1 = sampler_slot0 + sampler_size;
      CHECK(memcmp(sampler_slot0, &expected, sampler_size) == 0);
      if (cases[c].samples > 1) {
         CHECK(memcmp(sampler_slot1, &expected, sampler_size) == 0);
      }

      flush_and_wait(screen, pctx);
      pipe_resource_reference(&tex, NULL);
   }

   pctx->destroy(pctx);
}

/* H65: agx_update_fs() must not overwrite link_key.epilog.fs.native_spills
 * back to false on G18G after agx_g18_native_ms_spills() sets it true. */
static void
test_h65_g18g_native_ms_spills(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   const bool g18g = agx_chip_is_agx3d(dev->chip);
   const bool native_agx3 = agx_chip_native_agx3(dev->chip);
   if (!g18g && !native_agx3)
      return;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   /* 4x MSAA with 5 RGBA32F attachments (80 B/sample) exceeds the 64 B/sample
    * tilebuffer limit on both G18G and G17P, forcing tilebuffer spilling while
    * staying within G18G's grounded MSAA storage formats. */
   struct pipe_resource *rts[5];
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 5,
   };
   for (unsigned i = 0; i < 5; ++i) {
      rts[i] = create_tex2d(screen, PIPE_FORMAT_R32G32B32A32_FLOAT, 64, 64, 4, 1);
      fb.cbufs[i] = (struct pipe_surface){
         .texture = rts[i],
         .format = rts[i]->format,
      };
   }
   pctx->set_framebuffer_state(pctx, &fb);
   bind_viewport_scissor(pctx, 64, 64);

   void *rs = create_default_rast(pctx);
   void *bs = create_default_blend(pctx, 5);
   void *zsa = create_default_zsa(pctx);
   void *ve = create_default_velems(pctx);
   void *vs = create_simple_vs(pctx, 0.0f);
   void *fs = create_mrt_fs(pctx, 5, false);

   const float verts[12] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       1.0f, -1.0f, 0.0f, 1.0f,
       0.0f,  1.0f, 0.0f, 1.0f,
   };
   struct pipe_resource *vbo = create_buffer(screen, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};

   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->set_vertex_buffers(pctx, 1, &vb);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_fs_state(pctx, fs);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);

   struct agx_batch *batch = ctx->batch;
   CHECK(batch);
   CHECK(agx_tilebuffer_spills(&batch->tilebuffer_layout));
   CHECK(!batch->native_rejected);
   CHECK(ctx->linked.fs != NULL);

   /* Find the fast_link_key stored for ctx->linked.fs on the fragment CSO. */
   struct agx_uncompiled_shader *fs_so = fs;
   const struct agx_fast_link_key *found_key = NULL;
   hash_table_foreach(fs_so->linked_shaders, ent) {
      if (ent->data == ctx->linked.fs) {
         found_key = ent->key;
         break;
      }
   }
   CHECK(found_key != NULL);
   CHECK(found_key->epilog.fs.native_spills == true);
   if (g18g) {
      CHECK(found_key->epilog.fs.native_spill_generation == 10);
      CHECK(found_key->epilog.fs.emrt_heap_base == 0);
   } else {
      CHECK(found_key->epilog.fs.native_spill_generation == 0);
      CHECK(found_key->epilog.fs.emrt_heap_base != 0);
      CHECK(found_key->epilog.fs.link.rt_spill_base == 0);
   }

   flush_and_wait(screen, pctx);

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_blend_state(pctx, bs);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pipe_resource_reference(&vbo, NULL);
   for (unsigned i = 0; i < 5; ++i)
      pipe_resource_reference(&rts[i], NULL);
   pctx->destroy(pctx);
}

/* H66: agx_draw_patches() must never leave an internally created
 * passthrough_tcs bound when exiting early (in_patches == 0 or !batch /
 * batch alloc failure). */
static void
test_h66_draw_patches_passthrough_tcs_unbind(struct pipe_screen *screen)
{
   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   struct pipe_resource *rt =
      create_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1);
   struct pipe_framebuffer_state fb = {
      .width = 64,
      .height = 64,
      .layers = 1,
      .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pctx->set_framebuffer_state(pctx, &fb);
   bind_viewport_scissor(pctx, 64, 64);

   void *rs = create_default_rast(pctx);
   void *bs = create_default_blend(pctx, 1);
   void *zsa = create_default_zsa(pctx);
   void *ve = create_default_velems(pctx);
   void *vs = create_simple_vs(pctx, 0.0f);
   void *tes = create_simple_tes(pctx);
   void *fs = create_mrt_fs(pctx, 1, false);

   const float verts[12] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       1.0f, -1.0f, 0.0f, 1.0f,
       0.0f,  1.0f, 0.0f, 1.0f,
   };
   struct pipe_resource *vbo = create_buffer(screen, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};

   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->set_vertex_buffers(pctx, 1, &vb);
   pctx->bind_vs_state(pctx, vs);
   pctx->bind_tcs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, tes);
   pctx->bind_fs_state(pctx, fs);
   pctx->set_patch_vertices(pctx, 3);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_PATCHES,
      .instance_count = 1,
   };

   /* 0. patch_vertices == 0 must return early without dividing by zero or
    * leaving passthrough_tcs bound. */
   if (!agx_swtnl_applies(ctx)) {
      pctx->set_patch_vertices(pctx, 0);
      struct pipe_draw_start_count_bias zero_pv_patch = {.count = 3};
      pctx->draw_vbo(pctx, &info, 0, NULL, &zero_pv_patch, 1);
      CHECK(ctx->stage[MESA_SHADER_TESS_CTRL].shader == NULL);
      pctx->set_patch_vertices(pctx, 3);
   }

   /* 1. in_patches == 0 (draws->count = 2 < patch_vertices = 3).
    * Must return early without leaving passthrough_tcs bound. */
   struct pipe_draw_start_count_bias empty_patch = {.count = 2};
   pctx->draw_vbo(pctx, &info, 0, NULL, &empty_patch, 1);
   CHECK(ctx->stage[MESA_SHADER_TESS_CTRL].shader == NULL);

   /* 2. Normal patch draw creates vs->passthrough_tcs[2] and unbinds it. */
   struct pipe_draw_start_count_bias one_patch = {.count = 3};
   pctx->draw_vbo(pctx, &info, 0, NULL, &one_patch, 1);
   CHECK(ctx->stage[MESA_SHADER_TESS_CTRL].shader == NULL);

   /* 3. Batch allocation failure inside agx_draw_patches() must also unbind
    * passthrough_tcs. */
   struct agx_batch *batch = agx_get_batch(ctx);
   CHECK(batch);
   batch->pool.failed = true;
   pctx->draw_vbo(pctx, &info, 0, NULL, &one_patch, 1);
   CHECK(ctx->stage[MESA_SHADER_TESS_CTRL].shader == NULL);
   batch->pool.failed = false;

   /* 4. Deleting VS frees vs->passthrough_tcs[2]; subsequent draw with a fresh
    * VS must see no dangling TCS pointer. */
   void *vs2 = create_simple_vs(pctx, 0.1f);
   pctx->bind_vs_state(pctx, vs2);
   pctx->delete_vs_state(pctx, vs);
   CHECK(ctx->stage[MESA_SHADER_TESS_CTRL].shader == NULL);
   pctx->draw_vbo(pctx, &info, 0, NULL, &one_patch, 1);
   CHECK(ctx->stage[MESA_SHADER_TESS_CTRL].shader == NULL);

   flush_and_wait(screen, pctx);

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pctx->bind_vs_state(pctx, NULL);
   pctx->bind_tes_state(pctx, NULL);
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs2);
   pctx->delete_tes_state(pctx, tes);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_blend_state(pctx, bs);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pipe_resource_reference(&vbo, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
}

/* H67: agx_delete_shader_state() must clear ctx->vs/fs/gs/tcs, ctx->linked.*,
 * and active batch shader/repeat pointers matching the deleted shader, and
 * cross-context deletion must invalidate peer contexts against ABA reuse. */
static void
test_h67_delete_shader_clears_caches_and_no_aba(struct pipe_screen *screen)
{
   struct pipe_context *pctx1 = screen->context_create(screen, NULL, 0);
   struct pipe_context *pctx2 = screen->context_create(screen, NULL, 0);
   CHECK(pctx1 && pctx2);
   struct agx_context *ctx1 = agx_context(pctx1);
   struct agx_context *ctx2 = agx_context(pctx2);

   struct pipe_resource *rt1 =
      create_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1);
   struct pipe_resource *rt2 =
      create_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1);
   struct pipe_resource *sampled =
      create_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 16, 16, 1, 1);

   struct pipe_framebuffer_state fb1 = {
      .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt1, .format = rt1->format},
   };
   struct pipe_framebuffer_state fb2 = {
      .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt2, .format = rt2->format},
   };

   const float verts[12] = {
      -1.0f, -1.0f, 0.0f, 1.0f,
       1.0f, -1.0f, 0.0f, 1.0f,
       0.0f,  1.0f, 0.0f, 1.0f,
   };
   struct pipe_resource *vbo = create_buffer(screen, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};

   void *rs1 = create_default_rast(pctx1);
   void *bs1 = create_default_blend(pctx1, 1);
   void *zsa1 = create_default_zsa(pctx1);
   void *ve1 = create_default_velems(pctx1);
   pctx1->set_framebuffer_state(pctx1, &fb1);
   bind_viewport_scissor(pctx1, 64, 64);
   pctx1->bind_rasterizer_state(pctx1, rs1);
   pctx1->bind_blend_state(pctx1, bs1);
   pctx1->bind_depth_stencil_alpha_state(pctx1, zsa1);
   pctx1->bind_vertex_elements_state(pctx1, ve1);
   pctx1->set_vertex_buffers(pctx1, 1, &vb);

   void *rs2 = create_default_rast(pctx2);
   void *bs2 = create_default_blend(pctx2, 1);
   void *zsa2 = create_default_zsa(pctx2);
   void *ve2 = create_default_velems(pctx2);
   pctx2->set_framebuffer_state(pctx2, &fb2);
   bind_viewport_scissor(pctx2, 64, 64);
   pctx2->bind_rasterizer_state(pctx2, rs2);
   pctx2->bind_blend_state(pctx2, bs2);
   pctx2->bind_depth_stencil_alpha_state(pctx2, zsa2);
   pctx2->bind_vertex_elements_state(pctx2, ve2);
   pctx2->set_vertex_buffers(pctx2, 1, &vb);

   struct pipe_sampler_view sv_templ = {
      .target = PIPE_TEXTURE_2D,
      .format = sampled->format,
      .swizzle_r = PIPE_SWIZZLE_X,
      .swizzle_g = PIPE_SWIZZLE_Y,
      .swizzle_b = PIPE_SWIZZLE_Z,
      .swizzle_a = PIPE_SWIZZLE_W,
   };
   struct pipe_sampler_view *sv1 =
      pctx1->create_sampler_view(pctx1, sampled, &sv_templ);
   struct pipe_sampler_view *sv2 =
      pctx2->create_sampler_view(pctx2, sampled, &sv_templ);
   CHECK(sv1 && sv2);
   pctx1->set_sampler_views(pctx1, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv1);
   pctx2->set_sampler_views(pctx2, MESA_SHADER_FRAGMENT, 0, 1, 0, &sv2);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};

   /* 1. Single-context delete must clear ctx->vs/fs, ctx->linked.*, and active
    * batch shader/repeat pointers matching the deleted shader. */
   void *vs1 = create_simple_vs(pctx1, 0.0f);
   void *fs1 = create_mrt_fs(pctx1, 1, false);
   pctx1->bind_vs_state(pctx1, vs1);
   pctx1->bind_fs_state(pctx1, fs1);
   pctx1->draw_vbo(pctx1, &info, 0, NULL, &draw, 1);

   struct agx_batch *b1 = ctx1->batch;
   CHECK(b1 && !b1->native_rejected);
   CHECK(ctx1->vs != NULL && ctx1->linked.vs != NULL);
   CHECK(ctx1->fs != NULL && ctx1->linked.fs != NULL);
   struct agx_compiled_shader *saved_fs = ctx1->fs;
   struct agx_linked_shader *saved_linked_fs = ctx1->linked.fs;

   /* Also populate ctx2's caches using the same shared shaders before ctx1
    * deletes them. */
   pctx2->bind_vs_state(pctx2, vs1);
   pctx2->bind_fs_state(pctx2, fs1);
   pctx2->draw_vbo(pctx2, &info, 0, NULL, &draw, 1);
   CHECK(ctx2->vs != NULL && ctx2->linked.vs != NULL);
   CHECK(ctx2->fs != NULL && ctx2->linked.fs != NULL);

   /* Unbind on both contexts, then delete vs1 on ctx1. */
   pctx1->bind_vs_state(pctx1, NULL);
   pctx2->bind_vs_state(pctx2, NULL);
   pctx1->delete_vs_state(pctx1, vs1);

   CHECK(ctx1->vs == NULL);
   CHECK(ctx1->linked.vs == NULL);
   CHECK(b1->g17p_latched_vs_shader == NULL);
   CHECK(!b1->g17p_have_latched_vs);
   CHECK(!b1->repeat.valid);
   CHECK(b1->repeat.vs == NULL && b1->repeat.linked_vs == NULL);
   /* Deleting VS must not clobber unrelated FS cache on ctx1. */
   CHECK(ctx1->fs == saved_fs && ctx1->linked.fs == saved_linked_fs);

   /* Unbind and delete fs1 on ctx1. */
   pctx1->bind_fs_state(pctx1, NULL);
   pctx2->bind_fs_state(pctx2, NULL);
   pctx1->delete_fs_state(pctx1, fs1);

   CHECK(ctx1->fs == NULL);
   CHECK(ctx1->linked.fs == NULL);
   CHECK(b1->g17p_fragment_shader == NULL);
   CHECK(b1->g17p_fragment_linked == NULL);
   CHECK(b1->g17p_fragment_program == 0);
   CHECK(b1->repeat.fs == NULL && b1->repeat.linked_fs == NULL);

   /* 2. Cross-context ABA check: ctx1 creates new shaders (potentially reusing
    * freed linked-shader addresses) with a texture read in FS, then ctx2 binds
    * and draws. ctx2 must observe the deletion generation, clear its stale
    * caches, and upload the new FS's texture descriptor. */
   void *vs2 = create_simple_vs(pctx1, 0.2f);
   void *fs2 = create_mrt_fs(pctx1, 1, true);
   pctx2->bind_vs_state(pctx2, vs2);
   pctx2->bind_fs_state(pctx2, fs2);
   pctx2->draw_vbo(pctx2, &info, 0, NULL, &draw, 1);
   CHECK(ctx2->batch && !ctx2->batch->native_rejected);
   CHECK(ctx2->vs != NULL && ctx2->linked.vs != NULL);
   CHECK(ctx2->fs != NULL && ctx2->linked.fs != NULL);
   CHECK(ctx2->batch->texture_count[MESA_SHADER_FRAGMENT] >= 1);

   /* 2b. Mid-draw shader_delete_gen bump with ABA pointer match: simulate a
    * peer context deleting an unbound shader between agx_draw_vbo() entry and
    * asahi_fast_link(), where the new linked shader address equals old. Both
    * agx_update_vs() and agx_update_fs() must return true, advance
    * last_shader_delete_gen, and clear stale shader and active-batch caches
    * without clobbering active stages. */
   {
      struct agx_screen *ascreen = agx_screen(screen);
      struct agx_batch *b2 = ctx2->batch;
      struct agx_compiled_shader *vs2_cs = ctx2->vs;
      struct agx_linked_shader *vs2_linked = ctx2->linked.vs;
      struct agx_compiled_shader *fs2_cs = ctx2->fs;
      struct agx_linked_shader *fs2_linked = ctx2->linked.fs;

      /* Negative control: no gen bump and old == new -> returns false. */
      ctx2->dirty = AGX_DIRTY_VS_PROG;
      CHECK(!agx_update_vs(b2, 0));

      /* Mid-draw gen bump during agx_update_vs() with old == new ABA match. */
      const uint64_t vs_gen = p_atomic_inc_return(&ascreen->shader_delete_gen);
      ctx2->dirty = AGX_DIRTY_VS_PROG;
      ctx2->gs = vs2_cs;
      ctx2->linked.gs_copy = vs2_linked;
      ctx2->tcs = vs2_cs;
      b2->g17p_fragment_shader = fs2_cs;
      b2->g17p_fragment_linked = fs2_linked;
      b2->g17p_fragment_program = 0x1000;
      b2->g17p_latched_vs_shader = vs2_cs;
      b2->g17p_have_latched_vs = true;
      b2->g17p_bind_tail_latched = true;
      b2->repeat.valid = true;
      b2->repeat.program_ok = true;
      b2->repeat.vs = vs2_cs;
      b2->repeat.linked_vs = vs2_linked;
      b2->repeat.fs = fs2_cs;
      b2->repeat.linked_fs = fs2_linked;

      CHECK(agx_update_vs(b2, 0));
      CHECK(ctx2->last_shader_delete_gen == vs_gen);
      CHECK(ctx2->vs == vs2_cs && ctx2->linked.vs == vs2_linked);
      CHECK(ctx2->fs == NULL && ctx2->linked.fs == NULL);
      CHECK((ctx2->dirty & AGX_DIRTY_FS_PROG) != 0);
      CHECK(ctx2->gs == NULL && ctx2->linked.gs_copy == NULL &&
            ctx2->tcs == NULL);
      CHECK(b2->g17p_fragment_shader == NULL &&
            b2->g17p_fragment_linked == NULL &&
            b2->g17p_fragment_program == 0);
      CHECK(b2->g17p_latched_vs_shader == NULL &&
            !b2->g17p_have_latched_vs && !b2->g17p_bind_tail_latched);
      CHECK(!b2->repeat.valid && !b2->repeat.program_ok &&
            b2->repeat.vs == NULL && b2->repeat.linked_vs == NULL &&
            b2->repeat.fs == NULL && b2->repeat.linked_fs == NULL &&
            b2->repeat.plan == NULL);

      /* Repopulate FS using AGX_DIRTY_FS_PROG set by agx_update_vs(). */
      CHECK(agx_update_fs(b2));
      CHECK(ctx2->fs == fs2_cs && ctx2->linked.fs == fs2_linked);

      /* Negative control: no gen bump and old == new -> returns false. */
      ctx2->dirty = AGX_DIRTY_FS_PROG;
      CHECK(!agx_update_fs(b2));

      /* Mid-draw gen bump during agx_update_fs() with old == new ABA match
       * and no GS bound: returns true, preserves VS/FS, clears unbound GS/TCS
       * and active-batch caches. */
      const uint64_t fs_gen = p_atomic_inc_return(&ascreen->shader_delete_gen);
      ctx2->dirty = AGX_DIRTY_FS_PROG;
      ctx2->gs = vs2_cs;
      ctx2->linked.gs_copy = vs2_linked;
      ctx2->tcs = vs2_cs;
      b2->g17p_fragment_shader = fs2_cs;
      b2->g17p_fragment_linked = fs2_linked;
      b2->g17p_fragment_program = 0x2000;
      b2->g17p_latched_vs_shader = vs2_cs;
      b2->g17p_have_latched_vs = true;
      b2->g17p_bind_tail_latched = true;
      b2->repeat.valid = true;
      b2->repeat.program_ok = true;
      b2->repeat.vs = vs2_cs;
      b2->repeat.linked_vs = vs2_linked;
      b2->repeat.fs = fs2_cs;
      b2->repeat.linked_fs = fs2_linked;

      CHECK(agx_update_fs(b2));
      CHECK(ctx2->last_shader_delete_gen == fs_gen);
      CHECK(ctx2->vs == vs2_cs && ctx2->linked.vs == vs2_linked);
      CHECK(ctx2->fs == fs2_cs && ctx2->linked.fs == fs2_linked);
      CHECK(ctx2->gs == NULL && ctx2->linked.gs_copy == NULL &&
            ctx2->tcs == NULL);
      CHECK(b2->g17p_fragment_shader == NULL &&
            b2->g17p_fragment_linked == NULL &&
            b2->g17p_fragment_program == 0);
      CHECK(b2->g17p_latched_vs_shader == NULL &&
            !b2->g17p_have_latched_vs && !b2->g17p_bind_tail_latched);
      CHECK(!b2->repeat.valid && !b2->repeat.program_ok &&
            b2->repeat.vs == NULL && b2->repeat.linked_vs == NULL &&
            b2->repeat.fs == NULL && b2->repeat.linked_fs == NULL &&
            b2->repeat.plan == NULL);

      /* With a GS actively bound, agx_update_fs() on a mid-draw gen bump must
       * preserve ctx->gs and ctx->linked.gs_copy while clearing ctx->tcs and
       * active-batch caches. */
      void *gs_bound = create_simple_gs(pctx2);
      pctx2->bind_gs_state(pctx2, gs_bound);
      const uint64_t fs_gs_gen =
         p_atomic_inc_return(&ascreen->shader_delete_gen);
      ctx2->dirty = AGX_DIRTY_FS_PROG;
      ctx2->gs = vs2_cs;
      ctx2->linked.gs_copy = vs2_linked;
      ctx2->tcs = vs2_cs;
      b2->g17p_fragment_shader = fs2_cs;
      b2->g17p_fragment_linked = fs2_linked;
      b2->g17p_fragment_program = 0x3000;
      b2->g17p_latched_vs_shader = vs2_cs;
      b2->g17p_have_latched_vs = true;
      b2->g17p_bind_tail_latched = true;

      CHECK(agx_update_fs(b2));
      CHECK(ctx2->last_shader_delete_gen == fs_gs_gen);
      CHECK(ctx2->gs == vs2_cs && ctx2->linked.gs_copy == vs2_linked);
      CHECK(ctx2->tcs == NULL);
      CHECK(b2->g17p_fragment_shader == NULL &&
            b2->g17p_fragment_linked == NULL &&
            b2->g17p_fragment_program == 0);
      CHECK(b2->g17p_latched_vs_shader == NULL &&
            !b2->g17p_have_latched_vs && !b2->g17p_bind_tail_latched);

      ctx2->gs = NULL;
      ctx2->linked.gs_copy = NULL;
      pctx2->bind_gs_state(pctx2, NULL);
      pctx2->delete_gs_state(pctx2, gs_bound);

      /* Restore clean draw state on ctx2 after manual agx_update_* checks. */
      ctx2->dirty |= AGX_DIRTY_VS | AGX_DIRTY_VS_PROG | AGX_DIRTY_FS |
                     AGX_DIRTY_FS_PROG;
      pctx2->draw_vbo(pctx2, &info, 0, NULL, &draw, 1);
      CHECK(ctx2->batch && !ctx2->batch->native_rejected);
   }

   /* 3. Rapid delete/recreate churn on ctx1 to exercise allocator ABA reuse. */
   pctx2->bind_vs_state(pctx2, NULL);
   pctx2->bind_fs_state(pctx2, NULL);
   pctx1->delete_vs_state(pctx1, vs2);
   pctx1->delete_fs_state(pctx1, fs2);

   for (unsigned iter = 0; iter < 32; ++iter) {
      const bool with_tex = (iter & 1) != 0;
      void *vs_i = create_simple_vs(pctx1, 0.01f * iter);
      void *fs_i = create_mrt_fs(pctx1, 1, with_tex);
      pctx1->bind_vs_state(pctx1, vs_i);
      pctx1->bind_fs_state(pctx1, fs_i);
      pctx1->draw_vbo(pctx1, &info, 0, NULL, &draw, 1);
      CHECK(ctx1->batch && !ctx1->batch->native_rejected);
      if (with_tex)
         CHECK(ctx1->batch->texture_count[MESA_SHADER_FRAGMENT] >= 1);
      pctx1->bind_vs_state(pctx1, NULL);
      pctx1->bind_fs_state(pctx1, NULL);
      pctx1->delete_vs_state(pctx1, vs_i);
      pctx1->delete_fs_state(pctx1, fs_i);
      CHECK(ctx1->vs == NULL && ctx1->linked.vs == NULL);
      CHECK(ctx1->fs == NULL && ctx1->linked.fs == NULL);
   }

   flush_and_wait(screen, pctx1);
   flush_and_wait(screen, pctx2);

   pctx1->set_sampler_views(pctx1, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
   pctx2->set_sampler_views(pctx2, MESA_SHADER_FRAGMENT, 0, 0, 1, NULL);
   pipe_sampler_view_reference(&sv1, NULL);
   pipe_sampler_view_reference(&sv2, NULL);
   pctx1->set_framebuffer_state(pctx1, &(struct pipe_framebuffer_state){0});
   pctx2->set_framebuffer_state(pctx2, &(struct pipe_framebuffer_state){0});
   pctx1->set_vertex_buffers(pctx1, 0, NULL);
   pctx2->set_vertex_buffers(pctx2, 0, NULL);
   pctx1->delete_vertex_elements_state(pctx1, ve1);
   pctx1->delete_depth_stencil_alpha_state(pctx1, zsa1);
   pctx1->delete_blend_state(pctx1, bs1);
   pctx1->delete_rasterizer_state(pctx1, rs1);
   pctx2->delete_vertex_elements_state(pctx2, ve2);
   pctx2->delete_depth_stencil_alpha_state(pctx2, zsa2);
   pctx2->delete_blend_state(pctx2, bs2);
   pctx2->delete_rasterizer_state(pctx2, rs2);
   pipe_resource_reference(&vbo, NULL);
   pipe_resource_reference(&sampled, NULL);
   pipe_resource_reference(&rt1, NULL);
   pipe_resource_reference(&rt2, NULL);
   pctx1->destroy(pctx1);
   pctx2->destroy(pctx2);
}

static void *
create_xfb_cpu_vs(struct pipe_context *pctx)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "m5_xfb_cpu_vs");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "in_pos");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;
   out_pos->data.explicit_xfb_buffer = 1;
   out_pos->data.xfb.buffer = 0;
   out_pos->data.xfb.stride = 16;
   out_pos->data.explicit_offset = 1;
   out_pos->data.offset = 0;

   nir_store_var(&b, out_pos, nir_load_var(&b, in_pos), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   nir_shader_gather_xfb_info(b.shader);
   b.shader->info.has_transform_feedback_varyings = true;
   b.shader->info.xfb_stride[0] = 4;

   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
      .stream_output = {
         .num_outputs = 1,
         .stride = {4, 0, 0, 0},
         .output = {
            {
               .register_index = 0,
               .start_component = 0,
               .num_components = 4,
               .output_buffer = 0,
               .dst_offset = 0,
               .stream = 0,
            },
         },
      },
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

/* H68: On M5, XFB draws into non-resident MRT framebuffers (both one-pass
 * spilled MRT and split MRT) must execute agx_xfb_cpu_draw() exactly once. */
static void
test_h68_m5_xfb_cpu_nonresident_mrt_single_capture(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   if (!agx_chip_g17_m5(dev->chip))
      return;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);
   struct agx_context *ctx = agx_context(pctx);

   void *rs = create_default_rast(pctx);
   void *zsa = create_default_zsa(pctx);
   void *ve = create_default_velems(pctx);
   void *vs = create_xfb_cpu_vs(pctx);

   const float verts[12] = {
      -0.5f, -0.5f, 0.25f, 1.0f,
       0.5f, -0.5f, 0.50f, 1.0f,
       0.0f,  0.5f, 0.75f, 1.0f,
   };
   struct pipe_resource *vbo = create_buffer(screen, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};

   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->set_vertex_buffers(pctx, 1, &vb);
   pctx->bind_vs_state(pctx, vs);
   bind_viewport_scissor(pctx, 64, 64);

   /* Test both non-resident MRT paths:
    *  - 3x R32G32B32A32_FLOAT (1x): 48 B/px > 32 B/px, non-resident one-pass
    *    spilled MRT (<= 4 attachments)
    *  - 5x R32G32B32A32_FLOAT (1x): 80 B/px > 32 B/px and > 4 attachments,
    *    non-resident split MRT
    *  - 2x R8G8B8A8_UNORM (4x MSAA): non-resident split MRT (MSAA) */
   const struct {
      unsigned nr_cbufs;
      enum pipe_format fmt;
      unsigned samples;
   } configs[] = {
      {3, PIPE_FORMAT_R32G32B32A32_FLOAT, 1},
      {5, PIPE_FORMAT_R32G32B32A32_FLOAT, 1},
      {2, PIPE_FORMAT_R8G8B8A8_UNORM, 4},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(configs); ++c) {
      const unsigned nr = configs[c].nr_cbufs;
      struct pipe_resource *rts[5] = {0};
      struct pipe_framebuffer_state fb = {
         .width = 64, .height = 64, .layers = 1, .nr_cbufs = nr,
      };
      for (unsigned i = 0; i < nr; ++i) {
         struct pipe_resource templ = {
            .target = PIPE_TEXTURE_2D,
            .format = configs[c].fmt,
            .width0 = 64,
            .height0 = 64,
            .depth0 = 1,
            .array_size = 1,
            .nr_samples = configs[c].samples,
            .nr_storage_samples = configs[c].samples,
            .bind = PIPE_BIND_RENDER_TARGET | PIPE_BIND_SAMPLER_VIEW |
                    (configs[c].samples == 1 ? PIPE_BIND_SHADER_IMAGE : 0),
         };
         rts[i] = screen->resource_create(screen, &templ);
         CHECK(rts[i]);
         fb.cbufs[i] = (struct pipe_surface){
            .texture = rts[i], .format = rts[i]->format,
         };
      }
      pctx->set_framebuffer_state(pctx, &fb);
      CHECK(!agx_g17g_mrt_resident(ctx));

      void *bs = create_default_blend(pctx, nr);
      void *fs = create_mrt_fs(pctx, nr, false);
      pctx->bind_blend_state(pctx, bs);
      pctx->bind_fs_state(pctx, fs);

      /* Enough space for 9 vertices so a buggy second capture is visible. */
      uint8_t zeros[9 * 16] = {0};
      struct pipe_resource *xfb_buf =
         create_buffer(screen, sizeof(zeros), zeros);
      struct pipe_stream_output_target *so_tgt =
         pctx->create_stream_output_target(pctx, xfb_buf, 0, sizeof(zeros));
      CHECK(so_tgt);
      uint32_t offsets[1] = {0};
      pctx->set_stream_output_targets(pctx, 1, &so_tgt, offsets,
                                      MESA_PRIM_TRIANGLES);

      struct pipe_query *q_emitted =
         pctx->create_query(pctx, PIPE_QUERY_PRIMITIVES_EMITTED, 0);
      CHECK(q_emitted);
      pctx->begin_query(pctx, q_emitted);

      struct pipe_draw_info info = {
         .mode = MESA_PRIM_TRIANGLES,
         .instance_count = 1,
      };
      struct pipe_draw_start_count_bias draw = {.count = 3};
      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
      CHECK(!ctx->xfb_cpu_done);

      pctx->end_query(pctx, q_emitted);
      flush_and_wait(screen, pctx);

      union pipe_query_result qres = {0};
      CHECK(pctx->get_query_result(pctx, q_emitted, true, &qres));
      CHECK(qres.u64 == 1);

      struct agx_streamout_target *atgt = agx_so_target(so_tgt);
      uint32_t written_bytes = 0;
      pipe_buffer_read(pctx, atgt->offset, 0, sizeof(written_bytes),
                       &written_bytes);
      CHECK(written_bytes == 3 * 16);

      float out_verts[9 * 4] = {0};
      pipe_buffer_read(pctx, xfb_buf, 0, sizeof(out_verts), out_verts);
      for (unsigned i = 0; i < 12; ++i)
         CHECK(fabsf(out_verts[i] - verts[i]) < 1e-6f);
      /* Bytes after the first 3 vertices must remain zero (no duplicate write). */
      for (unsigned i = 12; i < 24; ++i)
         CHECK(out_verts[i] == 0.0f);

      pctx->destroy_query(pctx, q_emitted);
      pctx->set_stream_output_targets(pctx, 0, NULL, NULL, MESA_PRIM_TRIANGLES);
      pipe_so_target_reference(&so_tgt, NULL);
      pipe_resource_reference(&xfb_buf, NULL);
      pctx->bind_fs_state(pctx, NULL);
      pctx->delete_fs_state(pctx, fs);
      pctx->delete_blend_state(pctx, bs);
      pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
      for (unsigned i = 0; i < nr; ++i)
         pipe_resource_reference(&rts[i], NULL);
   }

   pctx->bind_vs_state(pctx, NULL);
   pctx->delete_vs_state(pctx, vs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pipe_resource_reference(&vbo, NULL);
   pctx->destroy(pctx);
}

static void *
create_swtnl_ssbo_vs(struct pipe_context *pctx, unsigned write_off_B)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "swtnl_ssbo_vs");

   nir_variable *in_pos = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "in_pos");
   in_pos->data.location = VERT_ATTRIB_GENERIC0;
   in_pos->data.driver_location = 0;

   nir_variable *out_pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   out_pos->data.location = VARYING_SLOT_POS;
   out_pos->data.driver_location = 0;

   nir_store_var(&b, out_pos, nir_load_var(&b, in_pos), 0xf);

   b.shader->info.num_ssbos = 1;
   nir_def *buf0 = nir_imm_int(&b, 0);
   nir_ssbo_atomic(&b, 32, buf0, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                   .atomic_op = nir_atomic_op_iadd);
   nir_store_ssbo(&b, nir_imm_int(&b, 0x11111111u), buf0,
                  nir_imm_int(&b, write_off_B), .write_mask = 1,
                  .align_mul = 4);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *vs = pctx->create_vs_state(pctx, &state);
   CHECK(vs);
   return vs;
}

static void *
create_swtnl_ssbo_gs(struct pipe_context *pctx, unsigned read_off_B,
                     unsigned obs_off_B, unsigned mark_off_B,
                     bool add_at_zero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_GEOMETRY, &agx_nir_options, "swtnl_ssbo_gs");
   b.shader->info.gs.input_primitive = MESA_PRIM_TRIANGLES;
   b.shader->info.gs.output_primitive = MESA_PRIM_TRIANGLE_STRIP;
   b.shader->info.gs.vertices_in = 3;
   b.shader->info.gs.vertices_out = 3;
   b.shader->info.gs.invocations = 1;
   b.shader->info.gs.active_stream_mask = 1;
   b.shader->info.num_ssbos = 1;

   nir_variable *in_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_in, VARYING_SLOT_POS,
      glsl_array_type(glsl_vec4_type(), 0, 0));
   in_pos->type = glsl_array_type(glsl_vec4_type(), 3, 0);
   nir_variable *out_pos = nir_create_variable_with_location(
      b.shader, nir_var_shader_out, VARYING_SLOT_POS, glsl_vec4_type());

   nir_def *buf0 = nir_imm_int(&b, 0);
   nir_def *seen = nir_load_ssbo(&b, 1, 32, buf0, nir_imm_int(&b, read_off_B),
                                 .align_mul = 4);
   nir_store_ssbo(&b, seen, buf0, nir_imm_int(&b, obs_off_B), .write_mask = 1,
                  .align_mul = 4);
   if (add_at_zero) {
      nir_ssbo_atomic(&b, 32, buf0, nir_imm_int(&b, 0), nir_imm_int(&b, 100),
                      .atomic_op = nir_atomic_op_iadd);
   }
   nir_store_ssbo(&b, nir_imm_int(&b, 0x22222222u), buf0,
                  nir_imm_int(&b, mark_off_B), .write_mask = 1,
                  .align_mul = 4);

   for (unsigned v = 0; v < 3; ++v) {
      nir_store_var(&b, out_pos, nir_load_array_var_imm(&b, in_pos, v), 0xf);
      nir_emit_vertex(&b, .stream_id = 0);
   }
   nir_end_primitive(&b, .stream_id = 0);

   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   struct pipe_shader_state state = {
      .type = PIPE_SHADER_IR_NIR,
      .ir.nir = b.shader,
   };
   void *gs = pctx->create_gs_state(pctx, &state);
   CHECK(gs);
   return gs;
}

/* H69: agx_swtnl_draw() must deduplicate SSBO shadow buffers for overlapping
 * bindings of the same pipe_resource across stages/slots so cross-stage reads,
 * writes, and atomics share one backing shadow and write back cleanly once. */
static void
test_h69_swtnl_ssbo_dedup_cross_stage(struct pipe_screen *screen)
{
   struct agx_device *dev = agx_device(screen);
   if (!agx_chip_g17_m5(dev->chip))
      return;

   struct pipe_context *pctx = screen->context_create(screen, NULL, 0);
   CHECK(pctx);

   struct pipe_resource *rt =
      create_tex2d(screen, PIPE_FORMAT_R8G8B8A8_UNORM, 64, 64, 1, 1);
   struct pipe_framebuffer_state fb = {
      .width = 64, .height = 64, .layers = 1, .nr_cbufs = 1,
      .cbufs[0] = {.texture = rt, .format = rt->format},
   };
   pctx->set_framebuffer_state(pctx, &fb);
   bind_viewport_scissor(pctx, 64, 64);

   void *rs = create_default_rast(pctx);
   void *bs = create_default_blend(pctx, 1);
   void *zsa = create_default_zsa(pctx);
   void *ve = create_default_velems(pctx);
   void *fs = create_mrt_fs(pctx, 1, false);

   const float verts[12] = {
      -0.5f, -0.5f, 0.0f, 1.0f,
       0.5f, -0.5f, 0.0f, 1.0f,
       0.0f,  0.5f, 0.0f, 1.0f,
   };
   struct pipe_resource *vbo = create_buffer(screen, sizeof(verts), verts);
   struct pipe_vertex_buffer vb = {.buffer.resource = vbo};

   pctx->bind_rasterizer_state(pctx, rs);
   pctx->bind_blend_state(pctx, bs);
   pctx->bind_depth_stencil_alpha_state(pctx, zsa);
   pctx->bind_vertex_elements_state(pctx, ve);
   pctx->set_vertex_buffers(pctx, 1, &vb);
   pctx->bind_fs_state(pctx, fs);

   struct pipe_draw_info info = {
      .mode = MESA_PRIM_TRIANGLES,
      .instance_count = 1,
   };
   struct pipe_draw_start_count_bias draw = {.count = 3};

   /* Subtest A: Identical range [0, 64) bound to both VS slot 0 and GS slot 0.
    * VS atomically adds 1 per vertex (3 vertices: 10 -> 13) and writes
    * dword[1] = 0x11111111. GS reads dword[0], stores observed value at
    * dword[2], atomically adds 100 to dword[0] (13 -> 113), and writes
    * dword[3] = 0x22222222. */
   {
      void *vs = create_swtnl_ssbo_vs(pctx, 4);
      void *gs = create_swtnl_ssbo_gs(pctx, 0, 8, 12, true);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_gs_state(pctx, gs);

      uint32_t init[16] = {10, 0, 0, 0};
      struct pipe_resource *ssbo = create_buffer(screen, sizeof(init), init);
      struct pipe_shader_buffer sb = {
         .buffer = ssbo,
         .buffer_offset = 0,
         .buffer_size = sizeof(init),
      };
      pctx->set_shader_buffers(pctx, MESA_SHADER_VERTEX, 0, 1, &sb, 1);
      pctx->set_shader_buffers(pctx, MESA_SHADER_GEOMETRY, 0, 1, &sb, 1);

      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
      flush_and_wait(screen, pctx);

      uint32_t out[16] = {0};
      pipe_buffer_read(pctx, ssbo, 0, sizeof(out), out);
      CHECK(out[0] == 113);
      CHECK(out[1] == 0x11111111u);
      CHECK(out[2] == 13);
      CHECK(out[3] == 0x22222222u);

      struct pipe_shader_buffer empty = {0};
      pctx->set_shader_buffers(pctx, MESA_SHADER_VERTEX, 0, 1, &empty, 0);
      pctx->set_shader_buffers(pctx, MESA_SHADER_GEOMETRY, 0, 1, &empty, 0);
      pctx->bind_vs_state(pctx, NULL);
      pctx->bind_gs_state(pctx, NULL);
      pctx->delete_vs_state(pctx, vs);
      pctx->delete_gs_state(pctx, gs);
      pipe_resource_reference(&ssbo, NULL);
   }

   /* Subtest B: Partially overlapping sub-ranges on the same resource:
    * VS binds [0, 32) (writes 0x11111111 at local offset 16 = buf offset 16).
    * GS binds [16, 48) (reads local offset 0 = buf offset 16, writes observed
    * value to local offset 16 = buf offset 32, and marks local offset 20 =
    * buf offset 36). Both ranges must merge into one [0, 48) shadow. */
   {
      void *vs = create_swtnl_ssbo_vs(pctx, 16);
      void *gs = create_swtnl_ssbo_gs(pctx, 0, 16, 20, false);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_gs_state(pctx, gs);

      uint32_t init[16] = {10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xDEADBEEFu};
      struct pipe_resource *ssbo = create_buffer(screen, sizeof(init), init);
      struct pipe_shader_buffer sb_vs = {
         .buffer = ssbo,
         .buffer_offset = 0,
         .buffer_size = 32,
      };
      struct pipe_shader_buffer sb_gs = {
         .buffer = ssbo,
         .buffer_offset = 16,
         .buffer_size = 32,
      };
      pctx->set_shader_buffers(pctx, MESA_SHADER_VERTEX, 0, 1, &sb_vs, 1);
      pctx->set_shader_buffers(pctx, MESA_SHADER_GEOMETRY, 0, 1, &sb_gs, 1);

      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
      flush_and_wait(screen, pctx);

      uint32_t out[16] = {0};
      pipe_buffer_read(pctx, ssbo, 0, sizeof(out), out);
      CHECK(out[0] == 13);
      CHECK(out[4] == 0x11111111u);
      CHECK(out[8] == 0x11111111u);
      CHECK(out[9] == 0x22222222u);
      CHECK(out[12] == 0xDEADBEEFu);

      struct pipe_shader_buffer empty = {0};
      pctx->set_shader_buffers(pctx, MESA_SHADER_VERTEX, 0, 1, &empty, 0);
      pctx->set_shader_buffers(pctx, MESA_SHADER_GEOMETRY, 0, 1, &empty, 0);
      pctx->bind_vs_state(pctx, NULL);
      pctx->bind_gs_state(pctx, NULL);
      pctx->delete_vs_state(pctx, vs);
      pctx->delete_gs_state(pctx, gs);
      pipe_resource_reference(&ssbo, NULL);
   }

   /* Subtest C: Disjoint sub-ranges [0, 16) and [64, 80) leave the gap
    * [16, 64) untouched while writing back both slices cleanly. */
   {
      void *vs = create_swtnl_ssbo_vs(pctx, 4);
      void *gs = create_swtnl_ssbo_gs(pctx, 0, 4, 8, false);
      pctx->bind_vs_state(pctx, vs);
      pctx->bind_gs_state(pctx, gs);

      uint32_t init[24] = {0};
      init[0] = 5;
      for (unsigned i = 4; i < 16; ++i)
         init[i] = 0xCAFEBABEu;
      init[16] = 77;
      struct pipe_resource *ssbo = create_buffer(screen, sizeof(init), init);
      struct pipe_shader_buffer sb_vs = {
         .buffer = ssbo,
         .buffer_offset = 0,
         .buffer_size = 16,
      };
      struct pipe_shader_buffer sb_gs = {
         .buffer = ssbo,
         .buffer_offset = 64,
         .buffer_size = 16,
      };
      pctx->set_shader_buffers(pctx, MESA_SHADER_VERTEX, 0, 1, &sb_vs, 1);
      pctx->set_shader_buffers(pctx, MESA_SHADER_GEOMETRY, 0, 1, &sb_gs, 1);

      pctx->draw_vbo(pctx, &info, 0, NULL, &draw, 1);
      flush_and_wait(screen, pctx);

      uint32_t out[24] = {0};
      pipe_buffer_read(pctx, ssbo, 0, sizeof(out), out);
      CHECK(out[0] == 8);
      CHECK(out[1] == 0x11111111u);
      for (unsigned i = 4; i < 16; ++i)
         CHECK(out[i] == 0xCAFEBABEu);
      CHECK(out[16] == 77);
      CHECK(out[17] == 77);
      CHECK(out[18] == 0x22222222u);

      struct pipe_shader_buffer empty = {0};
      pctx->set_shader_buffers(pctx, MESA_SHADER_VERTEX, 0, 1, &empty, 0);
      pctx->set_shader_buffers(pctx, MESA_SHADER_GEOMETRY, 0, 1, &empty, 0);
      pctx->bind_vs_state(pctx, NULL);
      pctx->bind_gs_state(pctx, NULL);
      pctx->delete_vs_state(pctx, vs);
      pctx->delete_gs_state(pctx, gs);
      pipe_resource_reference(&ssbo, NULL);
   }

   pctx->set_framebuffer_state(pctx, &(struct pipe_framebuffer_state){0});
   pctx->bind_fs_state(pctx, NULL);
   pctx->delete_fs_state(pctx, fs);
   pctx->delete_vertex_elements_state(pctx, ve);
   pctx->delete_depth_stencil_alpha_state(pctx, zsa);
   pctx->delete_blend_state(pctx, bs);
   pctx->delete_rasterizer_state(pctx, rs);
   pctx->set_vertex_buffers(pctx, 0, NULL);
   pipe_resource_reference(&vbo, NULL);
   pipe_resource_reference(&rt, NULL);
   pctx->destroy(pctx);
}

int
main(void)
{
   int fd = open("/dev/dri/renderD128", O_RDWR);
   CHECK(fd >= 0);

   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);

   test_h64_msaa_decompress_sampler_slots(screen);
   test_h65_g18g_native_ms_spills(screen);
   test_h66_draw_patches_passthrough_tcs_unbind(screen);
   test_h67_delete_shader_clears_caches_and_no_aba(screen);
   test_h68_m5_xfb_cpu_nonresident_mrt_single_capture(screen);
   test_h69_swtnl_ssbo_dedup_cross_stage(screen);

   screen->destroy(screen);
   driDestroyOptionCache(&options);
   driDestroyOptionInfo(&info);
   close(fd);
   return 0;
}
