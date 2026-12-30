/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_descriptor_set_layout.h"
#include "hk_native_descriptor.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/nir/nir_builder.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do { if (!(x)) { \
 fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); abort(); \
} } while (0)

/* The M5 store window record (hk_native_descriptor.h). */
static void
check_record(void)
{
   uint32_t rec[4];

   /* dEQP-VK.sparse_resources.shader_intrinsics 2d_array 512x256x6, r32ui,
    * level 9 (1x1): 6 << 9 = 3072 slices. A page-aligned layer of a full
    * 512x256 r32ui chain is 704 KiB; the level is one 128-byte line. */
   const uint64_t stride_B = 704 * 1024;
   CHECK(hk_pack_m5_store_window(stride_B, 128, 4, 1, 1, 1, 1, 6, rec) ==
         (5 * stride_B / 4 + 32 + HK_M5_STORE_WINDOW_WIDTH - 1) /
            HK_M5_STORE_WINDOW_WIDTH);
   CHECK(rec[0] == stride_B / 4);
   CHECK(rec[1] == 0);
   CHECK(rec[2] == (1 | (1 << 16)));
   CHECK(rec[3] == 6);

   /* cube_array 256x256, 6 cubes (36 faces), level 6 (4x4 with 4x4 tiles). */
   CHECK(hk_pack_m5_store_window(stride_B, 128, 4, 4, 4, 4, 4, 36, rec));
   CHECK(rec[1] == (2 | (2 << 4)));
   CHECK(rec[2] == (4 | (4 << 16)));
   CHECK(rec[3] == 36);

   /* A 32x16 tile of a 16-byte format: non-square tiles keep both logs. */
   CHECK(hk_pack_m5_store_window(1 << 20, 1 << 16, 16, 64, 64, 32, 16, 3,
                                 rec));
   CHECK(rec[0] == (1 << 20) / 16);
   CHECK(rec[1] == (5 | (4 << 4)));

   /* The window must reach every layer: 2^29 elements at most. */
   CHECK(!hk_pack_m5_store_window((uint64_t)1 << 28, 1 << 20, 1, 64, 64, 16,
                                  16, 3, rec));
   CHECK(hk_pack_m5_store_window((uint64_t)1 << 26, 1 << 20, 1, 64, 64, 16,
                                 16, 3, rec));
   /* Layer strides must be whole elements, tiles powers of two. */
   CHECK(!hk_pack_m5_store_window(4100, 64, 8, 4, 4, 4, 4, 3, rec));
   CHECK(!hk_pack_m5_store_window(4096, 64, 4, 4, 4, 3, 4, 3, rec));
   CHECK(!hk_pack_m5_store_window(4096, 64, 4, 4, 4, 4, 4, 0, rec));

   /* A one-layer view of a compressed image: a 2D PBE. Stores see a layer
    * count of one and the flag; atomics see a zero layer stride. */
   CHECK(hk_pack_m5_store_2d(256, 128, rec));
   CHECK(rec[0] == 0);
   CHECK(rec[1] == HK_M5_STORE_2D);
   CHECK(rec[2] == (256 | (128 << 16)));
   CHECK(rec[3] == 1);
   CHECK(!hk_pack_m5_store_2d(65536, 1, rec));
   CHECK(!hk_pack_m5_store_2d(1, 0, rec));
   /* The flag is clear of the window's tile logs. */
   CHECK(hk_pack_m5_store_window(1 << 20, 1 << 16, 16, 64, 64, 1 << 15,
                                 1 << 15, 3, rec));
   CHECK(!(rec[1] & (HK_M5_STORE_2D | HK_M5_STORE_LINEAR)));

   /* Multi-layer linear store window: stores row stride in elements with
    * HK_M5_STORE_LINEAR set and zero overlap with HK_M5_STORE_2D. */
   CHECK(hk_pack_m5_store_linear_window(16384, 256, 4, 64, 64, 4, rec) ==
         (3u * 4096u + 4096u + HK_M5_STORE_WINDOW_WIDTH - 1) /
            HK_M5_STORE_WINDOW_WIDTH);
   CHECK(rec[0] == 4096);
   CHECK(rec[1] == (HK_M5_STORE_LINEAR | 64u));
   CHECK(!(rec[1] & HK_M5_STORE_2D));
   CHECK(rec[2] == (64 | (64 << 16)));
   CHECK(rec[3] == 4);
   CHECK(!hk_pack_m5_store_linear_window(16384, 128, 4, 64, 64, 4, rec));
   CHECK(!hk_pack_m5_store_linear_window(16384, 258, 4, 64, 64, 4, rec));
   CHECK(!hk_pack_m5_store_linear_window(16384, 256, 4, 64, 64, 0, rec));
}

struct counts {
   unsigned image_stores, image_stores_2d, image_atomics, global_atomics;
   unsigned ifs;
};

static struct counts
count(nir_shader *s)
{
   struct counts c = {0};
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_cf_node *prev = nir_cf_node_prev(&block->cf_node);
         if (prev && prev->type == nir_cf_node_if)
            c.ifs++;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            switch (intr->intrinsic) {
            case nir_intrinsic_bindless_image_store:
               c.image_stores++;
               if (nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_2D &&
                   !nir_intrinsic_image_array(intr))
                  c.image_stores_2d++;
               break;
            case nir_intrinsic_bindless_image_atomic:
            case nir_intrinsic_bindless_image_atomic_swap:
               c.image_atomics++;
               break;
            case nir_intrinsic_global_atomic:
            case nir_intrinsic_global_atomic_swap:
               c.global_atomics++;
               break;
            default:
               break;
            }
         }
      }
   }
   return c;
}

static struct hk_descriptor_set_layout *
storage_layout(void)
{
   const unsigned generation = 10;
   const struct hk_storage_image_descriptor_layout native =
      hk_storage_image_descriptor_layout(generation);
   CHECK(native.stride);

   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = generation;
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 4, .stride = HK_G17P_STORAGE_STRIDE, .offset = 0,
   };
   return layout;
}

/* One store and one atomic on an image of the given dimension. With the
 * window lowering, layered ones check the record: a 2D store through the
 * window and the native store or atomic. Everything else is unchanged. */
static void
check_lowering(enum glsl_sampler_dim dim, bool array, bool window)
{
   struct hk_descriptor_set_layout *layout = storage_layout();
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &agx_nir_options, "store window");
   const struct glsl_type *type =
      glsl_image_type(dim, array, GLSL_TYPE_UINT);
   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image, glsl_array_type(type, 4, 0), "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = PIPE_FORMAT_R32_UINT;

   nir_deref_instr *arr = nir_build_deref_var(&b, var);
   nir_def *img = &nir_build_deref_array(&b, arr,
      nir_load_local_invocation_index(&b))->def;
   nir_def *coord = nir_load_global_invocation_id(&b, 32);
   coord = nir_pad_vector(&b, coord, 4);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_image_deref_store(&b, img, coord, sample, nir_imm_ivec4(&b, 1, 0, 0, 1),
      lod, .image_dim = dim, .image_array = array,
      .format = PIPE_FORMAT_R32_UINT, .src_type = nir_type_uint32);
   nir_def *old = nir_image_deref_atomic(&b, 32, img, coord, sample,
      nir_imm_int(&b, 1), .image_dim = dim, .image_array = array,
      .format = PIPE_FORMAT_R32_UINT, .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b, old, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = 4, .write_mask = 1);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false, false, window, false, false));
   nir_validate_shader(b.shader, "after hk_nir_lower_descriptors");

   const bool layered = dim == GLSL_SAMPLER_DIM_CUBE || array;
   const bool lowered = window && layered;
   struct counts c = count(b.shader);
   /* Lowered layered stores split on HK_M5_STORE_2D before tiled Morton
    * twiddling: 1 native layered store + 2 2D stores (fast 2D + tiled). */
   CHECK(c.image_stores == (lowered ? 3 : 1));
   CHECK(c.image_stores_2d ==
         (lowered ? 2 : (dim == GLSL_SAMPLER_DIM_2D && !array)));
   CHECK(c.image_atomics == 1);
   CHECK(c.global_atomics == (lowered ? 1 : 0));
   /* Store: outer window check, HK_M5_STORE_2D split, z==0 guard, tiled bounds
    * (4 ifs). Atomic: outer window check, bounds check (2 ifs). */
   CHECK(c.ifs == (lowered ? 6 : 0));

   ralloc_free(b.shader);
   free(layout);
}

/* Verify post-descriptor store-window lowering across active_mask = 0 (no-op),
 * HK_STORE_WINDOW_2D (2D redirect on 1D/2D array stores only; zero Morton,
 * zero atomic or cube lowering), and HK_STORE_WINDOW_MASK (full). */
static void
check_post_desc_lowering(enum glsl_sampler_dim dim, bool array,
                         uint8_t active_mask)
{
   struct hk_descriptor_set_layout *layout = storage_layout();
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
      &agx_nir_options, "post-desc store window");
   const struct glsl_type *type =
      glsl_image_type(dim, array, GLSL_TYPE_UINT);
   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image, glsl_array_type(type, 4, 0), "img");
   var->data.descriptor_set = 0;
   var->data.binding = 0;
   var->data.image.format = PIPE_FORMAT_R32_UINT;

   nir_deref_instr *arr = nir_build_deref_var(&b, var);
   nir_def *img = &nir_build_deref_array(&b, arr,
      nir_load_local_invocation_index(&b))->def;
   nir_def *coord = nir_load_global_invocation_id(&b, 32);
   coord = nir_pad_vector(&b, coord, 4);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_image_deref_store(&b, img, coord, sample, nir_imm_ivec4(&b, 1, 0, 0, 1),
      lod, .image_dim = dim, .image_array = array,
      .format = PIPE_FORMAT_R32_UINT, .src_type = nir_type_uint32);
   nir_def *old = nir_image_deref_atomic(&b, 32, img, coord, sample,
      nir_imm_int(&b, 1), .image_dim = dim, .image_array = array,
      .format = PIPE_FORMAT_R32_UINT, .atomic_op = nir_atomic_op_iadd);
   nir_store_global(&b, old, nir_imm_int64(&b, 0x10004000000ull),
      .align_mul = 4, .write_mask = 1);

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false, false, false, false, false));
   const bool progressed =
      hk_nir_lower_store_window_post_desc(b.shader, active_mask);
   nir_validate_shader(b.shader, "after hk_nir_lower_store_window_post_desc");

   const bool is_array_1d_2d =
      array && (dim == GLSL_SAMPLER_DIM_1D || dim == GLSL_SAMPLER_DIM_2D);
   const bool layered = dim == GLSL_SAMPLER_DIM_CUBE || is_array_1d_2d;
   const bool tiled = (active_mask & HK_STORE_WINDOW_TILED) != 0;
   const bool only_2d = (active_mask == HK_STORE_WINDOW_2D);
   const bool expect_progress =
      (tiled && layered) || (only_2d && is_array_1d_2d);
   CHECK(progressed == expect_progress);

   struct counts c = count(b.shader);
   if (tiled && layered) {
      CHECK(c.image_stores == 3);
      CHECK(c.image_stores_2d == 2);
      CHECK(c.image_atomics == 1);
      CHECK(c.global_atomics == 1);
      CHECK(c.ifs == 6);
   } else if (only_2d && is_array_1d_2d) {
      /* 2D-only mode: 1 native layered store + 1 2D redirect (2 ifs),
       * zero tiled store, zero atomic lowering, zero Morton math. */
      CHECK(c.image_stores == 2);
      CHECK(c.image_stores_2d == 1);
      CHECK(c.image_atomics == 1);
      CHECK(c.global_atomics == 0);
      CHECK(c.ifs == 2);
   } else {
      CHECK(c.image_stores == 1);
      CHECK(c.image_stores_2d == (dim == GLSL_SAMPLER_DIM_2D && !array));
      CHECK(c.image_atomics == 1);
      CHECK(c.global_atomics == 0);
      CHECK(c.ifs == 0);
   }

   ralloc_free(b.shader);
   free(layout);
}

/* Specialize a layered atomic to an in-bounds texel of a real window.
 * A bad PBE must drop the access and return zero, never take the native arm.
 */
static void
check_window_atomic(uint32_t w0, uint32_t w3, bool swap, bool valid)
{
   struct hk_descriptor_set_layout *layout = storage_layout();
   struct vk_descriptor_set_layout *layouts[] = {&layout->vk};
   const unsigned pbe = hk_storage_image_descriptor_layout(10).pbe;
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "window atomic");
   const enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image, glsl_image_type(dim, true, GLSL_TYPE_UINT), "img");
   var->data.image.format = PIPE_FORMAT_R32_UINT;
   nir_def *img = &nir_build_deref_var(&b, var)->def;
   nir_def *coord = nir_imm_ivec4(&b, 0, 0, 1, 0);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *old = swap
      ? nir_image_deref_atomic_swap(&b, 32, img, coord, sample,
           nir_imm_int(&b, 7), nir_imm_int(&b, 9), .image_dim = dim,
           .image_array = true, .format = PIPE_FORMAT_R32_UINT,
           .atomic_op = nir_atomic_op_cmpxchg)
      : nir_image_deref_atomic(&b, 32, img, coord, sample, nir_imm_int(&b, 1),
           .image_dim = dim, .image_array = true, .format = PIPE_FORMAT_R32_UINT,
           .atomic_op = nir_atomic_op_iadd);
   nir_intrinsic_instr *result =
      nir_store_global(&b, old, nir_imm_int64(&b, 0x200000));

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false, false, true, false, false));
   uint32_t rec[4];
   CHECK(hk_pack_m5_store_window(4096, 128, 4, 1, 1, 1, 1, 6, rec));
   nir_opt_constant_folding(b.shader);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *load = nir_instr_as_intrinsic(instr);
         if (load->intrinsic != nir_intrinsic_load_global_constant_offset)
            continue;
         CHECK(nir_src_is_const(load->src[1]));
         unsigned offset = nir_src_as_uint(load->src[1]);
         b.cursor = nir_before_instr(instr);
         if (offset == HK_M5_STORE_WINDOW_OFFSET)
            nir_def_rewrite_uses(&load->def,
               nir_imm_ivec4(&b, rec[0], rec[1], rec[2], rec[3]));
         else if (offset == pbe)
            nir_def_rewrite_uses(&load->def, nir_imm_ivec4(&b, w0, 0, 0x10000, w3));
      }
   }

   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_algebraic(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "specialized window atomic");
   struct counts c = count(b.shader);
   CHECK(c.image_atomics == 0 && c.global_atomics == valid);
   if (valid) {
      nir_intrinsic_instr *op = nir_src_as_intrinsic(result->src[0]);
      CHECK(op && op->intrinsic == (swap ? nir_intrinsic_global_atomic_swap
                                         : nir_intrinsic_global_atomic));
      CHECK(nir_intrinsic_atomic_op(op) ==
            (swap ? nir_atomic_op_cmpxchg : nir_atomic_op_iadd));
      CHECK(nir_src_is_const(op->src[0]) &&
            nir_src_as_uint(op->src[0]) == 0x100000 + 4096);
      if (swap) {
         CHECK(nir_src_as_uint(op->src[1]) == 7);
         CHECK(nir_src_as_uint(op->src[2]) == 9);
      }
   } else {
      CHECK(nir_src_is_const(result->src[0]) &&
            nir_src_as_uint(result->src[0]) == 0);
   }
   ralloc_free(b.shader);
   free(layout);
}

/* Verify that coherent 2D-array loads and stores on a Gen10 store-window view
 * (HK_M5_STORE_WINDOW_OFFSET word 0 nonzero) compute the tiled Morton address
 * rather than using the linear window PBE dimensions, and drop/return (0,0,0,1)
 * on out-of-bounds layer accesses. */
static void
check_coherent_window_array(enum pipe_format format, bool load, bool in_bounds)
{
   struct hk_descriptor_set_layout *layout = storage_layout();
   struct vk_descriptor_set_layout *layouts[] = {&layout->vk};
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "coherent window array");
   const enum glsl_sampler_dim dim = GLSL_SAMPLER_DIM_2D;
   nir_variable *var = nir_variable_create(
      b.shader, nir_var_image, glsl_image_type(dim, true, GLSL_TYPE_UINT), "img");
   var->data.image.format = format;
   var->data.access = ACCESS_COHERENT;
   nir_def *img = &nir_build_deref_var(&b, var)->def;
   /* 8x8 level with 4x4 tiles, 6 layers, stride 4096 B (1024 uint32s/layer).
    * At (5, 2, 1): tile (1, 0) -> 4*4=16, in-tile (1, 2) Morton = 0b1001 = 9,
    * layer 1 -> 1024, total index = 1049, byte offset = 1049 * 4 = 4196. */
   nir_def *coord = nir_imm_ivec4(&b, 5, 2, in_bounds ? 1 : 6, 0);
   nir_def *sample = nir_undef(&b, 1, 32);
   nir_def *lod = nir_imm_int(&b, 0);
   nir_intrinsic_instr *sink = NULL;

   if (load) {
      nir_def *val = nir_image_deref_load(
         &b, 4, 32, img, coord, sample, lod, .image_dim = dim,
         .image_array = true, .format = format, .access = ACCESS_COHERENT,
         .dest_type = nir_type_uint32);
      sink = nir_store_global(&b, val, nir_imm_int64(&b, 0x200000),
                              .align_mul = 16, .write_mask = 0xf);
   } else {
      nir_image_deref_store(
         &b, img, coord, sample, nir_imm_ivec4(&b, 42, 0, 0, 1), lod,
         .image_dim = dim, .image_array = true, .format = format,
         .access = ACCESS_COHERENT, .src_type = nir_type_uint32);
   }

   CHECK(hk_nir_lower_descriptors(b.shader, &vk_robustness_disabled, 1,
      layouts, false, false, 0, false, false, false, true, false, false, false));

   uint32_t rec[4];
   CHECK(hk_pack_m5_store_window(4096, 256, 4, 8, 8, 4, 4, 6, rec));
   const uint32_t w0 = (AGX_LAYOUT_LINEAR << 4) | (AGX_CHANNELS_R32 << 6) |
                       (AGX_TEXTURE_TYPE_UINT << 13);
   nir_opt_constant_folding(b.shader);
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         b.cursor = nir_before_instr(instr);
         if (intr->intrinsic == nir_intrinsic_load_global_constant_offset &&
             nir_src_is_const(intr->src[1]) &&
             nir_src_as_uint(intr->src[1]) == HK_M5_STORE_WINDOW_OFFSET) {
            nir_def_rewrite_uses(
               &intr->def, nir_imm_ivec4(&b, rec[0], rec[1], rec[2], rec[3]));
         } else if (intr->intrinsic == nir_intrinsic_load_global_constant &&
                    intr->def.num_components == 4 && intr->def.bit_size == 32) {
            nir_def_rewrite_uses(&intr->def,
                                 nir_imm_ivec4(&b, w0, 0, 0x10000, 0));
         }
      }
   }

   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_algebraic(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_remove_phis(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "specialized coherent window array");

   unsigned texel_addrs = 0, img_ops = 0, mem_loads = 0, mem_stores = 0;
   uint64_t mem_addr = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr == sink)
            continue;
         switch (intr->intrinsic) {
         case nir_intrinsic_bindless_image_texel_address:
            texel_addrs++;
            break;
         case nir_intrinsic_bindless_image_load:
         case nir_intrinsic_bindless_image_store:
            img_ops++;
            break;
         case nir_intrinsic_load_global:
            mem_loads++;
            CHECK(nir_intrinsic_access(intr) & ACCESS_COHERENT);
            CHECK(nir_src_is_const(intr->src[0]));
            mem_addr = nir_src_as_uint(intr->src[0]);
            break;
         case nir_intrinsic_store_global:
            mem_stores++;
            CHECK(nir_intrinsic_access(intr) & ACCESS_COHERENT);
            CHECK(nir_src_is_const(intr->src[1]));
            mem_addr = nir_src_as_uint(intr->src[1]);
            break;
         default:
            break;
         }
      }
   }

   CHECK(texel_addrs == 0);
   CHECK(img_ops == 0);
   CHECK(mem_loads == (load && in_bounds ? 1u : 0u));
   CHECK(mem_stores == (!load && in_bounds ? 1u : 0u));
   if (in_bounds) {
      CHECK(mem_addr == 0x100000 + 1049 * 4);
   } else if (load) {
      nir_const_value *c = nir_src_as_const_value(sink->src[0]);
      CHECK(c);
      CHECK(c[0].u32 == 0 && c[1].u32 == 0 && c[2].u32 == 0 && c[3].u32 == 1);
   }

   ralloc_free(b.shader);
   free(layout);
}

static void
check_m5_chip_predicates(void)
{
   CHECK(agx_chip_g17_m5(AGX_CHIP_G17G));
   CHECK(agx_chip_g17_m5(AGX_CHIP_G17S));
   CHECK(agx_chip_g17_m5(AGX_CHIP_G17C));
   CHECK(!agx_chip_g17_m5(AGX_CHIP_G17P));
   CHECK(!agx_chip_g17_m5(AGX_CHIP_G18G));

   CHECK(agx_chip_always_sparse_map(AGX_CHIP_G17P));
   CHECK(agx_chip_always_sparse_map(AGX_CHIP_G17G));
   CHECK(agx_chip_always_sparse_map(AGX_CHIP_G17S));
   CHECK(agx_chip_always_sparse_map(AGX_CHIP_G17C));
   CHECK(!agx_chip_always_sparse_map(AGX_CHIP_G16G));
   CHECK(!agx_chip_always_sparse_map(AGX_CHIP_G18G));
}

int
main(void)
{
   check_record();
   check_m5_chip_predicates();

   glsl_type_singleton_init_or_ref();
   for (unsigned w = 0; w < 2; ++w) {
      check_lowering(GLSL_SAMPLER_DIM_2D, true, w);
      check_lowering(GLSL_SAMPLER_DIM_CUBE, false, w);
      check_lowering(GLSL_SAMPLER_DIM_CUBE, true, w);
      check_lowering(GLSL_SAMPLER_DIM_1D, true, w);
      check_lowering(GLSL_SAMPLER_DIM_2D, false, w);
      check_lowering(GLSL_SAMPLER_DIM_3D, false, w);
   }
   const uint8_t masks[] = {
      0,
      HK_STORE_WINDOW_2D,
      HK_STORE_WINDOW_TILED,
      HK_STORE_WINDOW_MASK,
   };
   for (unsigned m = 0; m < ARRAY_SIZE(masks); ++m) {
      check_post_desc_lowering(GLSL_SAMPLER_DIM_2D, true, masks[m]);
      check_post_desc_lowering(GLSL_SAMPLER_DIM_CUBE, false, masks[m]);
      check_post_desc_lowering(GLSL_SAMPLER_DIM_CUBE, true, masks[m]);
      check_post_desc_lowering(GLSL_SAMPLER_DIM_1D, true, masks[m]);
      check_post_desc_lowering(GLSL_SAMPLER_DIM_2D, false, masks[m]);
      check_post_desc_lowering(GLSL_SAMPLER_DIM_3D, false, masks[m]);
   }
   const uint32_t linear = AGX_LAYOUT_LINEAR << 4;
   const uint32_t r32 = AGX_CHANNELS_R32 << 6;
   for (unsigned swap = 0; swap < 2; ++swap) {
      check_window_atomic(linear | (AGX_CHANNELS_R32G32 << 6), 0, swap, false);
      check_window_atomic(linear | r32, 0, swap, true);
      check_window_atomic((AGX_LAYOUT_INTERCHANGE << 4) | r32, 0, swap, false);
      check_window_atomic(linear | r32, 1u << 31, swap, false);
   }
   const enum pipe_format coh_formats[] = {
      PIPE_FORMAT_R32_UINT,
      PIPE_FORMAT_NONE,
   };
   for (unsigned f = 0; f < ARRAY_SIZE(coh_formats); ++f) {
      for (unsigned load = 0; load < 2; ++load) {
         for (unsigned ib = 0; ib < 2; ++ib)
            check_coherent_window_array(coh_formats[f], load, ib);
      }
   }
   glsl_type_singleton_decref();
   return 0;
}
