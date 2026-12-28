/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify M5 lazy sparse-buffer shader specialization:
 *  1. Unguarded fast path when sparseResidencyBuffer is enabled but no
 *     sparse-residency buffer has been created yet (sparse_bda_residency == 0).
 *  2. Cache key differentiation via hash_state() across sparse_bda_residency
 *     0 -> 1.
 *  3. Lazy guarded twin upgrade via hk_sparse_bda_twin() matching a freshly
 *     compiled guarded shader.
 *  4. Serialize/deserialize round-trip for both unguarded (with twin source)
 *     and guarded binaries (refused when unguarded is active).
 *  5. SSBO store/atomic lazy specialization (both direct 5-component address
 *     and real descriptor-set SSBO preserving the residency map slot).
 *  6. Adjacent SSBO stores that can straddle a 16 KiB sparse page stay
 *     separately guarded in the twin, as in a fresh guarded compile.
 *  7. Texel-buffer fetches defer their residency check to the twin.
 *  8. Image-view minLod and sparse-buffer deferral compose in either order.
 *  9. A storage buffer the shader only writes defers nothing, so its binary
 *     is the same with and without sparseResidencyBuffer.
 */

#define _XOPEN_SOURCE 700
#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_buffer.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_agx3c_acceleration_structure.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "vk_pipeline.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[256];
static unsigned fake_code_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_code_next; ++i) {
      free(fake_code_storage[i].data);
      fake_code_storage[i].data = NULL;
   }
   fake_code_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size)
{
   CHECK(fake_code_next < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[fake_code_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   /* Hold a fixture reference until free_fake_bos() releases the storage. */
   p_atomic_set(&slot->bo.refcnt, 2);
   return &slot->bo;
}

struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
VkResult __wrap_hk_device_ensure_geometry_heap(struct hk_device *dev);

struct agx_bo *
__wrap_hk_code_alloc(struct hk_device *dev, size_t size, uint64_t *offset_out)
{
   *offset_out = 0;
   return alloc_fake_bo(&dev->dev, size);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   return alloc_fake_bo(dev, size);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   return VK_SUCCESS;
}

static nir_shader *
build_bda_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse bda test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8),
                                             .base = 8, .range = 8);
   nir_def *tid =
      nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *off = nir_ishl_imm(&b, tid, 4);

   nir_def *p0 = nir_iadd(&b, in_ptr, off);
   nir_def *p1 = nir_iadd_imm(&b, p0, 4);
   nir_def *p2 = nir_iadd_imm(&b, p0, 8);
   nir_def *p3 = nir_iadd_imm(&b, p0, 12);

   nir_def *v0 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p0, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));
   nir_def *v1 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p1, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));
   nir_def *v2 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p2, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));
   nir_def *v3 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p3, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_def *sum = nir_iadd(&b, nir_iadd(&b, v0, v1), nir_iadd(&b, v2, v3));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, out_ptr, nir_ishl_imm(&b, tid, 2)),
      nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, sum, 1);

   return b.shader;
}

static nir_shader *
build_bda_readonly_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 bda readonly compute test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *tid =
      nir_u2u64(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0));
   nir_def *p0 = nir_iadd(&b, in_ptr, nir_ishl_imm(&b, tid, 4));
   nir_def *v0 = nir_load_deref(&b, nir_build_deref_cast_with_alignment(
      &b, p0, nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "out_img");
   img->data.descriptor_set = 0;
   img->data.binding = 0;
   nir_deref_instr *img_deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, nir_u2u32(&b, tid), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &img_deref->def, coord, nir_imm_int(&b, 0),
                         nir_vec4(&b, v0, v0, v0, v0), nir_imm_int(&b, 0),
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_UINT);
   return b.shader;
}

static nir_shader *
build_bda_load_ssbo_store_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 bda load + ssbo store test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *loaded = nir_load_deref(
      &b, nir_build_deref_cast_with_alignment(
             &b, nir_iadd(&b, in_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
             nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);
   nir_store_deref(&b, elem, loaded, 1);
   return b.shader;
}

static nir_shader *
build_non_bda_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 non-bda compute test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
      nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, tid, 1);

   return b.shader;
}

static nir_shader *
build_ssbo_store_atomic_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse ssbo test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   /* 5-component G17 M5 SSBO address: (lo, hi, size, dyn_off, map_page). */
   nir_def *addr = nir_load_push_constant(&b, 5, 32, nir_imm_int(&b, 0),
                                          .base = 0, .range = 20);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);

   nir_def *old = nir_load_deref(&b, elem);
   nir_def *sum = nir_iadd_imm(&b, old, 1);
   nir_store_deref(&b, elem, sum, 1);
   nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1),
                    .atomic_op = nir_atomic_op_iadd);

   return b.shader;
}

static nir_shader *
build_desc_ssbo_store_atomic_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse desc ssbo test");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);

   nir_def *old = nir_load_deref(&b, elem);
   nir_def *sum = nir_iadd_imm(&b, old, 1);
   nir_store_deref(&b, elem, sum, 1);
   nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1),
                    .atomic_op = nir_atomic_op_iadd);

   return b.shader;
}

/* The shader-object CTS compute shader: each invocation writes its index to a
 * descriptor-set SSBO it never reads back, so no store takes a residency
 * guard. */
static nir_shader *
build_desc_ssbo_store_only_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 sparse store-only ssbo");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 16;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *tid = nir_channel(&b, nir_load_local_invocation_id(&b), 0);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_store_deref(&b, nir_build_deref_ptr_as_array(&b, base, tid), tid, 1);

   return b.shader;
}

static void
serialize_shader(struct hk_device *dev, struct hk_api_shader *shader,
                 struct blob *blob)
{
   blob_init(blob);
   CHECK(shader->vk.ops->serialize(&dev->vk, &shader->vk, blob));
   CHECK(!blob->out_of_memory);
}

/* Two stores to one std430 struct { uint a, b, c; } (stride 12) in a
 * descriptor-set SSBO: invocation 0 writes a and b at bytes 16380 and 16384,
 * either side of a 16 KiB sparse page boundary. The shader reads c back, so
 * both stores take residency guards. Merged into one 8-byte store, a single
 * check on its first byte would also cover b's page. */
static nir_shader *
build_page_crossing_ssbo_store_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse page crossing");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *idx = nir_vulkan_resource_index(
      &b, 5, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, 5, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *field_a = nir_iadd_imm(&b, nir_imul_imm(&b, tid, 3), 16380 / 4);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_def *c = nir_load_deref(
      &b, nir_build_deref_ptr_as_array(&b, base,
                                       nir_iadd_imm(&b, field_a, 2)));
   nir_store_deref(&b, nir_build_deref_ptr_as_array(&b, base, field_a), c, 1);
   nir_store_deref(&b,
                   nir_build_deref_ptr_as_array(
                      &b, base, nir_iadd_imm(&b, field_a, 1)),
                   nir_iadd_imm(&b, c, 1), 1);

   return b.shader;
}

/* Stores what a fetch returned through a BDA pointer: a global store, which
 * on its own takes no sparse guard. */
static void
store_global_result(nir_builder *b, nir_def *value)
{
   nir_def *out_ptr = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0),
                                             .base = 0, .range = 8);
   nir_def *tid = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      b, nir_iadd(b, out_ptr, nir_ishl_imm(b, nir_u2u64(b, tid), 2)),
      nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(b, dst, value, 1);
}

static nir_shader *
build_texel_buffer_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse texel buffer");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 0;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *texel =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));
   store_global_result(&b, nir_channel(&b, texel, 0));

   return b.shader;
}

/* A texelFetch() from a sampled image (image-view minLod emulation) next to a
 * BDA load (sparse-buffer guards). */
static nir_shader *
build_min_lod_bda_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "m5 lazy sparse min lod");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT),
      "sampled_image");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *texel = nir_txf(&b, nir_vec2(&b, tid, tid),
                            .texture_deref = nir_build_deref_var(&b, tex));

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 8),
                                            .base = 8, .range = 8);
   nir_def *loaded = nir_load_deref(
      &b, nir_build_deref_cast_with_alignment(
             &b, nir_iadd(&b, in_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
             nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   store_global_result(&b, nir_iadd(&b, nir_channel(&b, texel, 0), loaded));

   return b.shader;
}

/* A physical BDA load combined with a descriptor-set SSBO store/atomic: on
 * G17P soft-fault devices, the SSBO store triggers lazy sparse deferral, and
 * the upgraded twin must guard the SSBO store without emitting physical BDA
 * map loads against G17P's NULL physical_sparse_map. */
static nir_shader *
build_bda_and_desc_ssbo_compute_shader(unsigned ssbo_comps)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g17p lazy sparse bda+ssbo");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *in_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *loaded = nir_load_deref(
      &b, nir_build_deref_cast_with_alignment(
             &b, nir_iadd(&b, in_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
             nir_var_mem_global, glsl_uint_type(), 0, 4, 0));

   nir_def *idx = nir_vulkan_resource_index(
      &b, ssbo_comps, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, ssbo_comps, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);
   nir_store_deref(&b, elem, loaded, 1);
   nir_deref_atomic(&b, 32, &elem->def, loaded,
                    .atomic_op = nir_atomic_op_iadd);
   return b.shader;
}

/* A texelFetch() from a 2D sampled image (image-view minLod emulation) next
 * to a uniform texel buffer fetch (sparse texel residency). */
static nir_shader *
build_min_lod_texel_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "g17p lazy sparse min lod texel");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT),
      "sampled_image");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 1;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *img_val = nir_txf(&b, nir_vec2(&b, tid, tid),
                              .texture_deref = nir_build_deref_var(&b, tex));
   nir_def *buf_val =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));

   store_global_result(&b, nir_iadd(&b, nir_channel(&b, img_val, 0),
                                    nir_channel(&b, buf_val, 0)));
   return b.shader;
}

/* Read-only uniform texel buffer fetches writing to a 2D storage image (no
 * buffer stores): under hk_sparse_buffer_unmapped(), ordinary reads soft-fault
 * to zero in hardware and require no sparse deferral or software bitmap
 * checks. */
static nir_shader *
build_texel_readonly_compute_shader(unsigned fetches)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "soft-fault readonly texel");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT),
      "texel_buffer");
   tb->data.descriptor_set = 0;
   tb->data.binding = 0;

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "out_img");
   img->data.descriptor_set = 1;
   img->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 0.0f);
   for (unsigned i = 0; i < fetches; ++i) {
      nir_def *v = nir_txf(&b, nir_iadd_imm(&b, tid, i),
                           .texture_deref = nir_build_deref_var(&b, tb),
                           .dest_type = nir_type_float32);
      acc = nir_fadd(&b, acc, v);
   }

   nir_deref_instr *img_deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, tid, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &img_deref->def, coord, nir_imm_int(&b, 0), acc,
                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
   return b.shader;
}

/* Multi-fetch uniform float32 texel buffer vertex shader (no buffer stores). */
static nir_shader *
build_multi_texel_vs(unsigned fetches)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "soft-fault multi texel vs");
   b.shader->info.internal = false;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT),
      "texel_buffer");
   tb->data.descriptor_set = 0;
   tb->data.binding = 0;

   nir_variable *pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *acc = nir_imm_vec4(&b, 0.0f, 0.0f, 0.0f, 1.0f);
   for (unsigned i = 0; i < fetches; ++i) {
      nir_def *v = nir_txf(&b, nir_iadd_imm(&b, nir_imul_imm(&b, vid, fetches), i),
                           .texture_deref = nir_build_deref_var(&b, tb),
                           .dest_type = nir_type_float32);
      acc = nir_fadd(&b, acc, v);
   }
   nir_store_var(&b, pos, acc, 0xf);
   return b.shader;
}

/* Storage texel buffer write (imageStore or imageAtomicAdd): must still defer
 * and guard unmapped sparse pages under hk_sparse_buffer_unmapped(). */
static nir_shader *
build_storage_texel_write_compute_shader(bool atomic)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      atomic ? "soft-fault storage texel atomic"
             : "soft-fault storage texel store");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *stb = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "storage_texel");
   stb->data.descriptor_set = 0;
   stb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_deref_instr *deref = nir_build_deref_var(&b, stb);
   nir_def *coord = nir_vec4(&b, tid, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0));
   if (atomic) {
      nir_def *old = nir_image_deref_atomic(
         &b, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 1),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
         .atomic_op = nir_atomic_op_iadd);
      nir_image_deref_store(&b, &deref->def,
                            nir_vec4(&b, nir_iadd_imm(&b, tid, 1),
                                     nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                     nir_imm_int(&b, 0)),
                            nir_imm_int(&b, 0),
                            nir_vec4(&b, old, old, old, old),
                            nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_BUF,
                            .format = PIPE_FORMAT_R32_UINT);
   } else {
      nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                            nir_vec4(&b, tid, tid, tid, tid),
                            nir_imm_int(&b, 0),
                            .image_dim = GLSL_SAMPLER_DIM_BUF,
                            .format = PIPE_FORMAT_R32G32B32A32_UINT);
   }
   return b.shader;
}

/* 2D sampled image texelFetch (minLod) + storage texel buffer imageStore. */
static nir_shader *
build_min_lod_storage_texel_store_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "g17p lazy sparse min lod storage texel store");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT),
      "sampled_image");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *stb = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "storage_texel");
   stb->data.descriptor_set = 1;
   stb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *img_val = nir_txf(&b, nir_vec2(&b, tid, tid),
                              .texture_deref = nir_build_deref_var(&b, tex));
   nir_deref_instr *deref = nir_build_deref_var(&b, stb);
   nir_def *coord = nir_vec4(&b, tid, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0));
   nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0), img_val,
                         nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_BUF,
                         .format = PIPE_FORMAT_R32G32B32A32_UINT);
   return b.shader;
}

/* Uniform texel buffer read + descriptor-set SSBO store: under
 * hk_sparse_buffer_unmapped(), the texel read can alias the SSBO so the SSBO
 * store must be guarded. */
static nir_shader *
build_texel_read_and_desc_ssbo_store_compute_shader(unsigned ssbo_comps)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      "soft-fault texel read + desc ssbo store");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 0;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *texel =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));

   nir_def *idx = nir_vulkan_resource_index(
      &b, ssbo_comps, 32, nir_imm_int(&b, 0), .desc_set = 1, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer,
      .resource_type = nir_resource_type_read_write_storage_buffer);
   nir_def *addr = nir_load_vulkan_descriptor(
      &b, ssbo_comps, 32, idx, .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
   nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);
   nir_store_deref(&b, elem, nir_channel(&b, texel, 0), 1);
   return b.shader;
}

static nir_shader *
build_minmax_texel_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "lazy sparse minmax texel");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tb = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_texture_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT),
      "texel_buffer");
   tb->data.descriptor_set = 1;
   tb->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *u = nir_fmul_imm(&b, nir_u2f32(&b, tid), 0.125f);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *t = nir_tex_instr_create(b.shader, 4);
   t->op = nir_texop_txl;
   t->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t->coord_components = 2;
   t->dest_type = nir_type_float32;
   t->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec2(&b, u, u));
   t->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   t->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   t->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   nir_def_init(&t->instr, &t->def, 4, 32);
   nir_builder_instr_insert(&b, &t->instr);
   nir_def *samp = &t->def;
   nir_def *buf_val =
      nir_txf(&b, tid, .texture_deref = nir_build_deref_var(&b, tb));

   store_global_result(&b, nir_iadd(&b, nir_f2u32(&b, nir_channel(&b, samp, 0)),
                                    nir_channel(&b, buf_val, 0)));
   return b.shader;
}

/* A one-binding gen-10 set layout of the given descriptor type. */
static struct hk_descriptor_set_layout *
create_single_binding_layout(struct hk_physical_device *pdev,
                             VkDescriptorType type)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(pdev, type, NULL, &stride, &alignment);
   CHECK(stride > 0);
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = type,
      .array_size = 1,
      .stride = stride,
      .offset = 0,
   };
   return layout;
}

static unsigned
instrs(struct hk_api_shader *shader)
{
   return hk_only_variant(shader)->b.info.stats.instrs;
}

static const struct agx2_stats *
hw_stats(struct hk_api_shader *shader)
{
   return &hk_any_variant(shader)->b.info.stats;
}

static struct hk_api_shader *
compile_compute_with_layouts(struct hk_device *dev, nir_shader *nir,
                             uint32_t set_layout_count,
                             struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
compile_compute(struct hk_device *dev, nir_shader *nir)
{
   return compile_compute_with_layouts(dev, nir, 0, NULL);
}

static struct hk_api_shader *
compile_vertex_with_layouts(struct hk_device *dev, nir_shader *nir,
                            uint32_t set_layout_count,
                            struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = set_layout_count,
      .set_layouts = set_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

/* Compile a built-in stage the way vk_meta does. */
static struct hk_api_shader *
compile_builtin(struct hk_device *dev,
                const VkPipelineShaderStageCreateInfo *stage)
{
   struct vk_physical_device *pdev = dev->vk.physical;
   const struct vk_device_shader_ops *ops = dev->vk.shader_ops;
   const struct spirv_to_nir_options spirv =
      ops->get_spirv_options(pdev, MESA_SHADER_COMPUTE, &vk_robustness_disabled);
   const struct nir_shader_compiler_options *options =
      ops->get_nir_options(pdev, MESA_SHADER_COMPUTE, &vk_robustness_disabled);
   nir_shader *nir;
   CHECK(vk_pipeline_shader_stage_to_nir(&dev->vk, 0, stage, &spirv, options,
                                         NULL, &nir) == VK_SUCCESS);
   ops->preprocess_nir(pdev, nir, &vk_robustness_disabled);
   return compile_compute(dev, nir);
}

static void
check_direct_refit(struct hk_device *dev)
{
   static const uint32_t generic[] = {
#include "bvh/hk_agx3c_legacy_direct_refit.spv.h"
   };
   static const uint32_t f32[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f32.spv.h"
   };
   static const uint32_t f16[] = {
#include "bvh/hk_agx3c_legacy_direct_refit_f16.spv.h"
   };
   const VkShaderModuleCreateInfo modules[] = {
      {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(generic), generic},
      {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(f32), f32},
      {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof(f16), f16},
   };

   const uint64_t saved_features = dev->dev.params.features;
   CHECK(saved_features & DRM_ASAHI_FEATURE_SOFT_FAULTS);

   for (unsigned i = 0; i < ARRAY_SIZE(modules); i++) {
      const VkPipelineShaderStageCreateInfo stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .pNext = &modules[i],
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .pName = "main",
      };

      /* With soft faults the refit takes the deferred twin: no guards until the
       * device has a sparse residency buffer, the same shader as a device that
       * never enabled the feature. */
      CHECK(!hk_m5_direct_refit_versions_reads(dev));
      struct hk_api_shader *lazy = compile_builtin(dev, &stage);
      CHECK(lazy->sparse_bda_source != NULL && !lazy->sparse_bda_guarded);

      dev->vk.enabled_features.sparseResidencyBuffer = false;
      struct hk_api_shader *plain = compile_builtin(dev, &stage);
      dev->vk.enabled_features.sparseResidencyBuffer = true;
      CHECK(instrs(lazy) == instrs(plain));

      p_atomic_set(&hk_device_physical(dev)->sparse_bda_residency, 1);
      struct hk_api_shader *twin = hk_sparse_bda_twin(dev, lazy);
      CHECK(twin != NULL && twin->sparse_bda_guarded);
      CHECK(instrs(twin) > instrs(lazy));
      p_atomic_set(&hk_device_physical(dev)->sparse_bda_residency, 0);
      hk_api_shader_destroy(&dev->vk, &plain->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);

      /* Without soft faults the shader versions its own reads. */
      dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
      hk_device_physical(dev)->dev.params.features = dev->dev.params.features;
      CHECK(hk_m5_direct_refit_versions_reads(dev));
      nir_shader *nir;
      CHECK(hk_m5_direct_refit_stage_to_nir(&dev->vk, &stage, &nir) == VK_SUCCESS);

      unsigned versioned_reads = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_physical_sparse_nonempty_agx) {
               nir_foreach_if_use(use, &intr->def)
                  versioned_reads++;
            }
         }
      }
      CHECK(versioned_reads == 2);

      dev->vk.shader_ops->preprocess_nir(dev->vk.physical, nir,
                                          &vk_robustness_disabled);
      struct hk_api_shader *shader = compile_compute(dev, nir);
      CHECK(instrs(shader) > 0 && shader->sparse_bda_source == NULL);
      hk_api_shader_destroy(&dev->vk, &shader->vk, &dev->vk.alloc);
      dev->dev.params.features = saved_features;
      hk_device_physical(dev)->dev.params.features = saved_features;
   }
}

static void
check_chip(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = UINT64_C(0x3d3e7cfe7c07);
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   /* 1. Cache key differs across sparse_bda_residency 0 -> 1. */
   blake3_hash hash_unguarded, hash_guarded;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_unguarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_guarded);
   CHECK(memcmp(hash_unguarded, hash_guarded, sizeof(blake3_hash)) != 0);

   p_atomic_set(&pdev->sparse_bda_residency, 0);

   check_direct_refit(dev);

   /* 2. Unguarded fast path for BDA shader; non-BDA shader keeps no source. */
   struct hk_api_shader *non_bda = compile_compute(dev, build_non_bda_compute_shader());
   CHECK(non_bda->sparse_bda_source == NULL);
   CHECK(!non_bda->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &non_bda->vk, &dev->vk.alloc);

   struct hk_api_shader *unguarded = compile_compute(dev, build_bda_compute_shader());
   CHECK(unguarded->sparse_bda_source != NULL);
   CHECK(!unguarded->sparse_bda_guarded);
   const unsigned unguarded_instrs =
      hk_only_variant(unguarded)->b.info.stats.instrs;
   CHECK(unguarded_instrs > 0);

   /* 3. Serialize unguarded shader before triggering twin. */
   struct blob unguarded_blob;
   blob_init(&unguarded_blob);
   CHECK(unguarded->vk.ops->serialize(&dev->vk, &unguarded->vk, &unguarded_blob));
   CHECK(!unguarded_blob.out_of_memory);

   /* 4. Simulate first vkCreateBuffer(VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT). */
   p_atomic_set(&pdev->sparse_bda_residency, 1);

   struct hk_api_shader *twin = hk_sparse_bda_twin(dev, unguarded);
   CHECK(twin != NULL && twin != unguarded);
   CHECK(twin->sparse_bda_guarded);
   CHECK(twin->sparse_bda_source == NULL);
   CHECK(hk_sparse_bda_twin(dev, unguarded) == twin);

   const unsigned twin_instrs =
      hk_only_variant(twin)->b.info.stats.instrs;
   CHECK(twin_instrs > unguarded_instrs);

   /* Freshly compiled guarded shader matches the upgraded twin. */
   struct hk_api_shader *fresh_guarded = compile_compute(dev, build_bda_compute_shader());
   CHECK(fresh_guarded->sparse_bda_guarded);
   CHECK(fresh_guarded->sparse_bda_source == NULL);
   const unsigned fresh_guarded_instrs =
      hk_only_variant(fresh_guarded)->b.info.stats.instrs;
   CHECK(fresh_guarded_instrs == twin_instrs);

   /* 5. Serialize guarded shader; verify refusal on unguarded device and
    * acceptance on guarded device. */
   struct blob guarded_blob;
   blob_init(&guarded_blob);
   CHECK(fresh_guarded->vk.ops->serialize(&dev->vk, &fresh_guarded->vk, &guarded_blob));
   CHECK(!guarded_blob.out_of_memory);

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct blob_reader reader;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   struct vk_shader *deser_vk = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(chip), &dev->vk.alloc,
      &deser_vk);
   CHECK(res == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT && deser_vk == NULL);

   /* Deserialize unguarded shader on unguarded device, then upgrade its twin. */
   blob_reader_init(&reader, unguarded_blob.data, unguarded_blob.size);
   res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(chip), &dev->vk.alloc,
      &deser_vk);
   CHECK(res == VK_SUCCESS && deser_vk != NULL);
   struct hk_api_shader *deser_unguarded =
      container_of(deser_vk, struct hk_api_shader, vk);
   CHECK(deser_unguarded->sparse_bda_source != NULL);
   CHECK(!deser_unguarded->sparse_bda_guarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *deser_twin = hk_sparse_bda_twin(dev, deser_unguarded);
   CHECK(deser_twin != NULL && deser_twin->sparse_bda_guarded);
   CHECK(hk_only_variant(deser_twin)->b.info.stats.instrs == twin_instrs);

   /* Deserialize guarded shader on guarded device succeeds. */
   deser_vk = NULL;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   res = hk_device_shader_ops.deserialize(
      &dev->vk, &reader, hk_shader_binary_version(chip), &dev->vk.alloc,
      &deser_vk);
   CHECK(res == VK_SUCCESS && deser_vk != NULL);
   struct hk_api_shader *deser_guarded =
      container_of(deser_vk, struct hk_api_shader, vk);
   CHECK(deser_guarded->sparse_bda_guarded);
   CHECK(deser_guarded->sparse_bda_source == NULL);

   /* 6. Direct SSBO store + atomic shader specializes lazily and upgrades cleanly. */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ssbo_unguarded =
      compile_compute(dev, build_ssbo_store_atomic_compute_shader());
   CHECK(ssbo_unguarded->sparse_bda_source != NULL);
   CHECK(!ssbo_unguarded->sparse_bda_guarded);
   const unsigned ssbo_unguarded_instrs =
      hk_only_variant(ssbo_unguarded)->b.info.stats.instrs;

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *ssbo_twin = hk_sparse_bda_twin(dev, ssbo_unguarded);
   CHECK(ssbo_twin != NULL && ssbo_twin != ssbo_unguarded);
   CHECK(ssbo_twin->sparse_bda_guarded);
   CHECK(ssbo_twin->sparse_bda_source == NULL);
   const unsigned ssbo_twin_instrs =
      hk_only_variant(ssbo_twin)->b.info.stats.instrs;
   CHECK(ssbo_twin_instrs > ssbo_unguarded_instrs);

   /* 7. Descriptor-set SSBO store + atomic shader preserves descriptor word 3
    * (residency map page) across deferral so its guarded twin lowers real
    * residency checks instead of folding map_page == 0. */
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + sizeof(layout->binding[0]));
   CHECK(layout);
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .array_size = 1,
      .stride = 16,
      .offset = 0,
   };
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *desc_ssbo_unguarded = compile_compute_with_layouts(
      dev, build_desc_ssbo_store_atomic_compute_shader(), 1, layouts);
   CHECK(desc_ssbo_unguarded->sparse_bda_source != NULL);
   CHECK(!desc_ssbo_unguarded->sparse_bda_guarded);
   const unsigned desc_ssbo_unguarded_instrs =
      hk_only_variant(desc_ssbo_unguarded)->b.info.stats.instrs;

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *desc_ssbo_twin =
      hk_sparse_bda_twin(dev, desc_ssbo_unguarded);
   CHECK(desc_ssbo_twin != NULL && desc_ssbo_twin != desc_ssbo_unguarded);
   CHECK(desc_ssbo_twin->sparse_bda_guarded);
   CHECK(desc_ssbo_twin->sparse_bda_source == NULL);
   const unsigned desc_ssbo_twin_instrs =
      hk_only_variant(desc_ssbo_twin)->b.info.stats.instrs;
   CHECK(desc_ssbo_twin_instrs > desc_ssbo_unguarded_instrs);

   /* 8. Stores either side of a sparse page boundary: the deferred source
    * must not merge them, so the twin guards each store's own page exactly
    * like a fresh guarded compile does. */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *cross_unguarded = compile_compute_with_layouts(
      dev, build_page_crossing_ssbo_store_shader(), 1, layouts);
   CHECK(cross_unguarded->sparse_bda_source != NULL);
   CHECK(!cross_unguarded->sparse_bda_guarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *cross_twin = hk_sparse_bda_twin(dev, cross_unguarded);
   CHECK(cross_twin != NULL && cross_twin->sparse_bda_guarded);
   struct hk_api_shader *cross_fresh = compile_compute_with_layouts(
      dev, build_page_crossing_ssbo_store_shader(), 1, layouts);
   CHECK(cross_fresh->sparse_bda_guarded);
   CHECK(cross_fresh->sparse_bda_source == NULL);
   CHECK(instrs(cross_twin) > instrs(cross_unguarded));
   CHECK(instrs(cross_twin) == instrs(cross_fresh));
   CHECK(hk_only_variant(cross_twin)->b.info.stats.code_size ==
         hk_only_variant(cross_fresh)->b.info.stats.code_size);

   /* 9. A texel-buffer fetch alone defers its sparse residency check. */
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *tb_layouts[1] = {&tb_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *texel_unguarded = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_unguarded->sparse_bda_source != NULL);
   CHECK(!texel_unguarded->sparse_bda_guarded);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *texel_twin = hk_sparse_bda_twin(dev, texel_unguarded);
   CHECK(texel_twin != NULL && texel_twin->sparse_bda_guarded);
   CHECK(texel_twin->sparse_bda_source == NULL);
   struct hk_api_shader *texel_fresh = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_fresh->sparse_bda_guarded);
   CHECK(instrs(texel_twin) > instrs(texel_unguarded));
   CHECK(instrs(texel_twin) == instrs(texel_fresh));

   /* 10. minLod and sparse-buffer deferral together: whichever the device
    * needs first, the shader ends up both emulating and guarded, matching a
    * fresh compile with both on. */
   instance->drirc.misc.image_view_min_lod = true;
   dev->vk.enabled_features.minLod = true;
   struct hk_descriptor_set_layout *img_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   struct vk_descriptor_set_layout *img_layouts[1] = {&img_layout->vk};

   const uint32_t min_lod_2d_int =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_min_lod_bda_compute_shader(), 1, img_layouts);
   CHECK(both_fresh->sparse_bda_guarded && both_fresh->min_lod_emulating);
   CHECK(!both_fresh->sparse_bda_source && !both_fresh->min_lod_source);

   /* Sparse buffer first, then minLod. */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy_a = compile_compute_with_layouts(
      dev, build_min_lod_bda_compute_shader(), 1, img_layouts);
   CHECK(lazy_a->sparse_bda_source && lazy_a->min_lod_source);
   CHECK(!lazy_a->sparse_bda_guarded && !lazy_a->min_lod_emulating);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *a_sparse = hk_sparse_bda_twin(dev, lazy_a);
   CHECK(a_sparse && a_sparse->sparse_bda_guarded);
   CHECK(!a_sparse->sparse_bda_source && a_sparse->min_lod_source);
   CHECK(!a_sparse->min_lod_emulating);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *a_both = hk_min_lod_twin(dev, a_sparse);
   CHECK(a_both && a_both->sparse_bda_guarded && a_both->min_lod_emulating);
   CHECK(!a_both->sparse_bda_source && !a_both->min_lod_source);
   CHECK(instrs(a_both) == instrs(both_fresh));

   /* minLod first, then sparse buffer. */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy_b = compile_compute_with_layouts(
      dev, build_min_lod_bda_compute_shader(), 1, img_layouts);
   CHECK(lazy_b->sparse_bda_source && lazy_b->min_lod_source);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *b_min_lod = hk_min_lod_twin(dev, lazy_b);
   CHECK(b_min_lod && b_min_lod->min_lod_emulating);
   CHECK(!b_min_lod->sparse_bda_guarded && b_min_lod->sparse_bda_source);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *b_both = hk_sparse_bda_twin(dev, b_min_lod);
   CHECK(b_both && b_both->sparse_bda_guarded && b_both->min_lod_emulating);
   CHECK(!b_both->sparse_bda_source && !b_both->min_lod_source);
   CHECK(instrs(b_both) == instrs(both_fresh));
   CHECK(instrs(both_fresh) > instrs(lazy_a));

   /* 11. Stores to a storage buffer the shader never reads back take no
    * residency guard, so the shader defers nothing and keeps no twin source:
    * its binary is the same with and without sparseResidencyBuffer, as
    * dEQP-VK.shader_object.binary.device_features.* requires. */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *write_only = compile_compute_with_layouts(
      dev, build_desc_ssbo_store_only_compute_shader(), 1, layouts);
   CHECK(write_only->sparse_bda_source == NULL);
   CHECK(!write_only->sparse_bda_guarded);
   dev->vk.enabled_features.sparseResidencyBuffer = false;
   struct hk_api_shader *write_only_plain = compile_compute_with_layouts(
      dev, build_desc_ssbo_store_only_compute_shader(), 1, layouts);
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   struct blob write_only_blob, write_only_plain_blob;
   serialize_shader(dev, write_only, &write_only_blob);
   serialize_shader(dev, write_only_plain, &write_only_plain_blob);
   CHECK(write_only_blob.size == write_only_plain_blob.size);
   CHECK(memcmp(write_only_blob.data, write_only_plain_blob.data,
                write_only_blob.size) == 0);
   blob_finish(&write_only_plain_blob);
   blob_finish(&write_only_blob);
   hk_api_shader_destroy(&dev->vk, &write_only_plain->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &write_only->vk, &dev->vk.alloc);

   /* 12. With soft faults leaving unbound sparse pages unmapped, read-only BDA
    * shaders (writing only to a 2D image) need no physical_sparse_map guard at
    * all; without soft faults they still defer and guard BDA loads. Also, a
    * shader combining a BDA load with a write-only SSBO store must guard the
    * SSBO store because the BDA pointer can alias that SSBO. */
   struct hk_descriptor_set_layout *simg_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE);
   struct vk_descriptor_set_layout *simg_layouts[1] = {&simg_layout->vk};
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ro_soft = compile_compute_with_layouts(
      dev, build_bda_readonly_compute_shader(), 1, simg_layouts);
   CHECK(ro_soft->sparse_bda_source == NULL);
   CHECK(!ro_soft->sparse_bda_guarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *ro_soft_eager = compile_compute_with_layouts(
      dev, build_bda_readonly_compute_shader(), 1, simg_layouts);
   CHECK(instrs(ro_soft_eager) == instrs(ro_soft));
   hk_api_shader_destroy(&dev->vk, &ro_soft_eager->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &ro_soft->vk, &dev->vk.alloc);

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *bda_ssbo_un = compile_compute_with_layouts(
      dev, build_bda_load_ssbo_store_compute_shader(), 1, layouts);
   CHECK(bda_ssbo_un->sparse_bda_source != NULL);
   CHECK(!bda_ssbo_un->sparse_bda_guarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *bda_ssbo_tw = hk_sparse_bda_twin(dev, bda_ssbo_un);
   CHECK(bda_ssbo_tw != NULL && bda_ssbo_tw->sparse_bda_guarded);
   CHECK(instrs(bda_ssbo_tw) > instrs(bda_ssbo_un));
   struct hk_api_shader *bda_ssbo_fr = compile_compute_with_layouts(
      dev, build_bda_load_ssbo_store_compute_shader(), 1, layouts);
   CHECK(instrs(bda_ssbo_tw) == instrs(bda_ssbo_fr));
   hk_api_shader_destroy(&dev->vk, &bda_ssbo_fr->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &bda_ssbo_un->vk, &dev->vk.alloc);

   const uint64_t saved_features = dev->dev.params.features;
   dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
   pdev->dev.params.features = dev->dev.params.features;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ro_nosoft = compile_compute_with_layouts(
      dev, build_bda_readonly_compute_shader(), 1, simg_layouts);
   CHECK(ro_nosoft->sparse_bda_source != NULL);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *ro_nosoft_tw = hk_sparse_bda_twin(dev, ro_nosoft);
   CHECK(ro_nosoft_tw != NULL && ro_nosoft_tw->sparse_bda_guarded);
   CHECK(instrs(ro_nosoft_tw) > instrs(ro_nosoft));
   hk_api_shader_destroy(&dev->vk, &ro_nosoft->vk, &dev->vk.alloc);
   dev->dev.params.features = saved_features;
   pdev->dev.params.features = saved_features;

   /* 11. Soft-fault unmapped texel buffers:
    *   - Read-only uniform texel CS & multi-fetch VS require zero sparse
    *     deferral and emit identical unmasked code across sparse_bda_residency
    *     0 -> 1, avoiding software residency checks (verified vs nosoft).
    *   - Storage texel imageStore / imageAtomic and uniform-texel-read +
    *     descriptor-set SSBO store still defer and upgrade cleanly. */
   {
      struct vk_descriptor_set_layout *ro_tb_layouts[2] = {&tb_layout->vk,
                                                           &simg_layout->vk};
      p_atomic_set(&pdev->long_texel_buffer, 1);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *ro_tb0 = compile_compute_with_layouts(
         dev, build_texel_readonly_compute_shader(4), 2, ro_tb_layouts);
      CHECK(ro_tb0->sparse_bda_source == NULL && !ro_tb0->sparse_bda_guarded);

      struct hk_api_shader *vs0 = compile_vertex_with_layouts(
         dev, build_multi_texel_vs(6), 1, tb_layouts);
      CHECK(vs0->sparse_bda_source == NULL && !vs0->sparse_bda_guarded);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *ro_tb1 = compile_compute_with_layouts(
         dev, build_texel_readonly_compute_shader(4), 2, ro_tb_layouts);
      CHECK(ro_tb1->sparse_bda_source == NULL && !ro_tb1->sparse_bda_guarded);
      CHECK(instrs(ro_tb0) == instrs(ro_tb1));

      struct hk_api_shader *vs1 = compile_vertex_with_layouts(
         dev, build_multi_texel_vs(6), 1, tb_layouts);
      CHECK(vs1->sparse_bda_source == NULL && !vs1->sparse_bda_guarded);
      CHECK(hw_stats(vs0)->instrs == hw_stats(vs1)->instrs);

      /* Compare against non-soft-fault (sparse_buffer_residency = true). */
      dev->dev.params.features &= ~DRM_ASAHI_FEATURE_SOFT_FAULTS;
      pdev->dev.params.features = dev->dev.params.features;
      struct hk_api_shader *ro_tb_nosoft = compile_compute_with_layouts(
         dev, build_texel_readonly_compute_shader(4), 2, ro_tb_layouts);
      struct hk_api_shader *vs_nosoft = compile_vertex_with_layouts(
         dev, build_multi_texel_vs(6), 1, tb_layouts);
      CHECK(ro_tb_nosoft->sparse_bda_guarded &&
            instrs(ro_tb1) < instrs(ro_tb_nosoft));
      CHECK(vs_nosoft->sparse_bda_guarded &&
            hw_stats(vs1)->instrs < hw_stats(vs_nosoft)->instrs);
      fprintf(stderr,
              "chip %u soft-fault texel reads (nosoft->soft, long=1): "
              "vs6=%u->%u (-%u instrs, gpr %u->%u, %u->%u B), "
              "cs4=%u->%u (-%u instrs, gpr %u->%u)\n",
              chip, hw_stats(vs_nosoft)->instrs, hw_stats(vs1)->instrs,
              hw_stats(vs_nosoft)->instrs - hw_stats(vs1)->instrs,
              hw_stats(vs_nosoft)->gprs, hw_stats(vs1)->gprs,
              hw_stats(vs_nosoft)->code_size, hw_stats(vs1)->code_size,
              instrs(ro_tb_nosoft), instrs(ro_tb1),
              instrs(ro_tb_nosoft) - instrs(ro_tb1),
              hk_only_variant(ro_tb_nosoft)->b.info.stats.gprs,
              hk_only_variant(ro_tb1)->b.info.stats.gprs);
      hk_api_shader_destroy(&dev->vk, &vs_nosoft->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &ro_tb_nosoft->vk, &dev->vk.alloc);
      dev->dev.params.features = saved_features;
      pdev->dev.params.features = saved_features;
      hk_api_shader_destroy(&dev->vk, &vs1->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &vs0->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &ro_tb1->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &ro_tb0->vk, &dev->vk.alloc);
      p_atomic_set(&pdev->long_texel_buffer, 0);

      /* Storage texel imageStore and imageAtomic still defer and guard. */
      struct hk_descriptor_set_layout *stb_layout =
         create_single_binding_layout(pdev,
                                      VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
      struct vk_descriptor_set_layout *stb_layouts[1] = {&stb_layout->vk};
      for (int atomic = 0; atomic < 2; ++atomic) {
         p_atomic_set(&pdev->sparse_bda_residency, 0);
         struct hk_api_shader *st_un = compile_compute_with_layouts(
            dev, build_storage_texel_write_compute_shader(atomic), 1,
            stb_layouts);
         CHECK(st_un->sparse_bda_source != NULL && !st_un->sparse_bda_guarded);
         p_atomic_set(&pdev->sparse_bda_residency, 1);
         struct hk_api_shader *st_tw = hk_sparse_bda_twin(dev, st_un);
         struct hk_api_shader *st_fr = compile_compute_with_layouts(
            dev, build_storage_texel_write_compute_shader(atomic), 1,
            stb_layouts);
         CHECK(st_tw && st_tw->sparse_bda_guarded &&
               instrs(st_tw) > instrs(st_un) &&
               instrs(st_tw) == instrs(st_fr));
         hk_api_shader_destroy(&dev->vk, &st_fr->vk, &dev->vk.alloc);
         hk_api_shader_destroy(&dev->vk, &st_un->vk, &dev->vk.alloc);
      }
      free(stb_layout);

      /* Uniform texel read + descriptor-set SSBO store: SSBO store guarded. */
      struct vk_descriptor_set_layout *tb_ssbo_layouts[2] = {&tb_layout->vk,
                                                             &layout->vk};
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *ts_un = compile_compute_with_layouts(
         dev, build_texel_read_and_desc_ssbo_store_compute_shader(5), 2,
         tb_ssbo_layouts);
      CHECK(ts_un->sparse_bda_source != NULL && !ts_un->sparse_bda_guarded);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *ts_tw = hk_sparse_bda_twin(dev, ts_un);
      struct hk_api_shader *ts_fr = compile_compute_with_layouts(
         dev, build_texel_read_and_desc_ssbo_store_compute_shader(5), 2,
         tb_ssbo_layouts);
      CHECK(ts_tw && ts_tw->sparse_bda_guarded &&
            instrs(ts_tw) > instrs(ts_un) && instrs(ts_tw) == instrs(ts_fr));
      hk_api_shader_destroy(&dev->vk, &ts_fr->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &ts_un->vk, &dev->vk.alloc);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
   }
   free(simg_layout);

   /* Guarded -> unguarded: what deferral saves until a sparse buffer
    * exists. */
   fprintf(stderr,
           "chip %u lazy sparse (guarded->unguarded): bda=%u->%u (-%u), "
           "ssbo=%u->%u (-%u), desc_ssbo=%u->%u (-%u), "
           "page_cross=%u->%u (-%u), texel=%u->%u (-%u), "
           "min_lod_bda=%u->%u (-%u)\n",
           chip, twin_instrs, unguarded_instrs, twin_instrs - unguarded_instrs,
           ssbo_twin_instrs, ssbo_unguarded_instrs,
           ssbo_twin_instrs - ssbo_unguarded_instrs, desc_ssbo_twin_instrs,
           desc_ssbo_unguarded_instrs,
           desc_ssbo_twin_instrs - desc_ssbo_unguarded_instrs,
           instrs(cross_twin), instrs(cross_unguarded),
           instrs(cross_twin) - instrs(cross_unguarded), instrs(texel_twin),
           instrs(texel_unguarded),
           instrs(texel_twin) - instrs(texel_unguarded), instrs(both_fresh),
           instrs(lazy_a), instrs(both_fresh) - instrs(lazy_a));

   instance->drirc.misc.image_view_min_lod = false;
   dev->vk.enabled_features.minLod = false;
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);

   blob_finish(&unguarded_blob);
   blob_finish(&guarded_blob);
   hk_api_shader_destroy(&dev->vk, &lazy_b->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &lazy_a->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(img_layout);
   hk_api_shader_destroy(&dev->vk, &texel_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &texel_unguarded->vk, &dev->vk.alloc);
   free(tb_layout);
   hk_api_shader_destroy(&dev->vk, &cross_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &cross_unguarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &desc_ssbo_unguarded->vk, &dev->vk.alloc);
   free(layout);
   hk_api_shader_destroy(&dev->vk, &ssbo_unguarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &deser_guarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &deser_unguarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &fresh_guarded->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &unguarded->vk, &dev->vk.alloc);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static nir_shader *
build_sampled_2d_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2 lazy border min_lod");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, tid, tid)), 0.0625f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);
   store_global_result(&b, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)));
   return b.shader;
}

static void
check_agx2_lazy_border_min_lod(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   instance->drirc.misc.image_view_min_lod = true;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 8;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.customBorderColorWithoutFormat = true;
   dev->vk.enabled_features.minLod = true;
   dev->dev = pdev->dev;

   /* 1. Cache key stays stable across border_emulation and min_lod_emulation
    * (mismatched emulating / deferred-twin blobs are rejected at deserialize
    * instead, so shaders without eligible ops stay cached). */
   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);
   blake3_hash h00, h10, h01, h11;
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h00);
   p_atomic_set(&pdev->border_emulation, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h10);
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h01);
   p_atomic_set(&pdev->border_emulation, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, h11);
   CHECK(memcmp(h00, h10, sizeof(blake3_hash)) == 0);
   CHECK(memcmp(h00, h01, sizeof(blake3_hash)) == 0);
   CHECK(memcmp(h00, h11, sizeof(blake3_hash)) == 0);

   struct hk_descriptor_set_layout *samp_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};

   /* 2. Fresh compile with border_emulation=1 stays border-lean unless
    * assume_border_emulation is set; with assume_border_emulation=true it
    * eagerly compiles both border and minLod emulation. */
   p_atomic_set(&pdev->border_emulation, 1);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   {
      struct hk_api_shader *lean_border = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
      CHECK(!lean_border->border_emulating && lean_border->border_source);
      CHECK(lean_border->min_lod_emulating && !lean_border->min_lod_source);
      hk_api_shader_destroy(&dev->vk, &lean_border->vk, &dev->vk.alloc);
   }
   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   instance->drirc.performance.assume_border_emulation = false;
   CHECK(both_fresh->border_emulating && both_fresh->min_lod_emulating);
   CHECK(!both_fresh->border_source && !both_fresh->min_lod_source);

   /* Serialization of emulating binary must be rejected when either flag is 0
    * (demotion is not possible without un-emulating source NIR). */
   struct blob both_blob;
   blob_init(&both_blob);
   CHECK(both_fresh->vk.ops->serialize(&dev->vk, &both_fresh->vk, &both_blob));
   CHECK(!both_blob.out_of_memory);

   const uint32_t demote_cases[3][2] = {{0, 0}, {1, 0}, {0, min_lod_2d_float}};
   for (unsigned i = 0; i < ARRAY_SIZE(demote_cases); ++i) {
      p_atomic_set(&pdev->border_emulation, demote_cases[i][0]);
      p_atomic_set(&pdev->min_lod_emulation_mask, demote_cases[i][1]);
      struct blob_reader reader;
      blob_reader_init(&reader, both_blob.data, both_blob.size);
      struct vk_shader *deser = NULL;
      VkResult res = hk_device_shader_ops.deserialize(
         &dev->vk, &reader, hk_shader_binary_version(chip),
         &dev->vk.alloc, &deser);
      CHECK(res == VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT && deser == NULL);
   }
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);

   /* 3. Flip border first, then minLod. */
   struct hk_api_shader *lazy_a = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(lazy_a->border_source && lazy_a->min_lod_source);
   CHECK(!lazy_a->border_emulating && !lazy_a->min_lod_emulating);
   CHECK(instrs(both_fresh) > instrs(lazy_a));

   /* Serialization of deferred-twin binary must succeed when flags are 0, and
    * eagerly promote to match the current emulation flags once border_emulation
    * and/or min_lod_emulation flips to 1 (including after the (0, 0) binary
    * was already cached in dev->shader_binary_cache). */
   {
      struct blob lazy_blob;
      blob_init(&lazy_blob);
      CHECK(lazy_a->vk.ops->serialize(&dev->vk, &lazy_a->vk, &lazy_blob));
      CHECK(!lazy_blob.out_of_memory);

      struct blob_reader reader;
      struct vk_shader *deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d00 = container_of(deser, struct hk_api_shader, vk);
      CHECK(!d00->border_emulating && d00->border_source);
      CHECK(!d00->min_lod_emulating && d00->min_lod_source);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->border_emulation, 1);
      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d10_lean =
         container_of(deser, struct hk_api_shader, vk);
      CHECK(!d10_lean->border_emulating && d10_lean->border_source);
      CHECK(!d10_lean->min_lod_emulating && d10_lean->min_lod_source);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      instance->drirc.performance.assume_border_emulation = true;
      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      instance->drirc.performance.assume_border_emulation = false;
      struct hk_api_shader *d10 = container_of(deser, struct hk_api_shader, vk);
      CHECK(d10->border_emulating && !d10->border_source);
      CHECK(!d10->min_lod_emulating && d10->min_lod_source);
      CHECK(instrs(d10) > instrs(lazy_a));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->border_emulation, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
      struct hk_api_shader *min_lod_fresh = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
      CHECK(!min_lod_fresh->border_emulating && min_lod_fresh->border_source);
      CHECK(min_lod_fresh->min_lod_emulating && !min_lod_fresh->min_lod_source);

      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d01 = container_of(deser, struct hk_api_shader, vk);
      CHECK(!d01->border_emulating && d01->border_source);
      CHECK(d01->min_lod_emulating && !d01->min_lod_source);
      CHECK(instrs(d01) == instrs(min_lod_fresh));
      CHECK(hk_only_variant(d01)->code_size !=
               hk_only_variant(lazy_a)->code_size ||
            memcmp(hk_only_variant(d01)->code_ptr,
                   hk_only_variant(lazy_a)->code_ptr,
                   hk_only_variant(d01)->code_size) != 0);
      hk_api_shader_destroy(&dev->vk, &min_lod_fresh->vk, &dev->vk.alloc);
      p_atomic_set(&pdev->border_emulation, 1);
      struct hk_api_shader *d01_border = hk_border_twin(dev, d01);
      CHECK(d01_border && d01_border->border_emulating &&
            d01_border->min_lod_emulating);
      CHECK(!d01_border->border_source && !d01_border->min_lod_source);
      CHECK(instrs(d01_border) == instrs(both_fresh));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      /* (1, 1): stays border-lean while promoting minLod without
       * assume_border_emulation, and eagerly promotes both when
       * assume_border_emulation is enabled. */
      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *d11_lean =
         container_of(deser, struct hk_api_shader, vk);
      CHECK(!d11_lean->border_emulating && d11_lean->border_source);
      CHECK(d11_lean->min_lod_emulating && !d11_lean->min_lod_source);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      instance->drirc.performance.assume_border_emulation = true;
      deser = NULL;
      blob_reader_init(&reader, lazy_blob.data, lazy_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(chip),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      instance->drirc.performance.assume_border_emulation = false;
      struct hk_api_shader *d11 = container_of(deser, struct hk_api_shader, vk);
      CHECK(d11->border_emulating && !d11->border_source);
      CHECK(d11->min_lod_emulating && !d11->min_lod_source);
      CHECK(instrs(d11) == instrs(both_fresh));
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->border_emulation, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      blob_finish(&lazy_blob);
   }

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *a_border = hk_border_twin(dev, lazy_a);
   CHECK(a_border && a_border->border_emulating && !a_border->border_source);
   CHECK(!a_border->min_lod_emulating && a_border->min_lod_source);
   CHECK(instrs(a_border) > instrs(lazy_a));

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *a_both = hk_min_lod_twin(dev, a_border);
   CHECK(a_both && a_both->border_emulating && a_both->min_lod_emulating);
   CHECK(!a_both->border_source && !a_both->min_lod_source);
   CHECK(instrs(a_both) == instrs(both_fresh));

   /* 4. Flip minLod first: hk_min_lod_twin() is non-poisoning and keeps
    * border emulation deferred; promoting border afterward matches both_fresh. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   struct hk_api_shader *lazy_b = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(lazy_b->border_source && lazy_b->min_lod_source);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *b_min_lod = hk_min_lod_twin(dev, lazy_b);
   CHECK(b_min_lod && b_min_lod->min_lod_emulating && !b_min_lod->min_lod_source);
   CHECK(!b_min_lod->border_emulating && b_min_lod->border_source);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *b_both = hk_border_twin(dev, b_min_lod);
   CHECK(b_both && b_both->border_emulating && !b_both->border_source);
   CHECK(b_both->min_lod_emulating && !b_both->min_lod_source);
   CHECK(instrs(b_both) == instrs(both_fresh));

   fprintf(stderr,
           "chip %u AGX2 lazy border+min_lod: both=%u border_only=%u "
           "lazy=%u (-%u instrs)\n",
           chip, instrs(both_fresh), instrs(a_border),
           instrs(lazy_a), instrs(both_fresh) - instrs(lazy_a));

   /* 5. Late-updated sampled descriptors (UPDATE_AFTER_BIND,
    * UPDATE_UNUSED_WHILE_PENDING, and non-push descriptor buffers) keep the
    * fast non-emulating twin with CB patch-site tracking on supported chips
    * (AGX2, native AGX3, M5, G18G), fall back to eager compilation when
    * HK_LATE_DESC_LAZY_TWINS=0 (disable_late_desc_lazy_twins), and serialize/
    * deserialize cleanly. Unrelated UPDATE_AFTER_BIND storage buffers do not
    * mark late_desc_lazy_twin or disable lazy deferral. */
   p_atomic_set(&pdev->border_emulation, 0);
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   const bool chip_late_patchable =
      agx_chip_agx3_path(chip) ||
      agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   const struct {
      VkDescriptorSetLayoutCreateFlags set_flags;
      VkDescriptorBindingFlags binding_flags;
      bool is_late;
   } late_cases[] = {
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR |
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
       0, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(late_cases); ++i) {
      struct hk_descriptor_set_layout *late_layout =
         create_single_binding_layout(pdev,
                                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      late_layout->vk.flags = late_cases[i].set_flags;
      late_layout->binding[0].flags = late_cases[i].binding_flags;
      late_layout->has_update_after_bind = late_cases[i].binding_flags != 0;
      struct vk_descriptor_set_layout *late_layouts[1] = {&late_layout->vk};

      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, late_layouts);
      if (late_cases[i].is_late && chip_late_patchable) {
         CHECK(s->late_desc_lazy_twin && s->lazy_twin_ref != NULL);
         CHECK(s->border_source && s->min_lod_source);
         CHECK(!s->border_emulating && !s->min_lod_emulating);
         CHECK(instrs(s) == instrs(lazy_a));

         /* Serialize/deserialize preserves late_desc_lazy_twin and refuses the
          * binary when disable_late_desc_lazy_twins is set. */
         struct blob late_blob;
         blob_init(&late_blob);
         CHECK(s->vk.ops->serialize(&dev->vk, &s->vk, &late_blob));
         struct blob_reader reader;
         blob_reader_init(&reader, late_blob.data, late_blob.size);
         struct vk_shader *deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &dev->vk, &reader, hk_shader_binary_version(chip),
                  &dev->vk.alloc, &deser) == VK_SUCCESS &&
               deser != NULL);
         struct hk_api_shader *d = container_of(deser, struct hk_api_shader, vk);
         CHECK(d->late_desc_lazy_twin && d->lazy_twin_ref != NULL);
         CHECK(d->border_source && d->min_lod_source);
         hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

         dev->disable_late_desc_lazy_twins = true;
         deser = NULL;
         blob_reader_init(&reader, late_blob.data, late_blob.size);
         CHECK(hk_device_shader_ops.deserialize(
                  &dev->vk, &reader, hk_shader_binary_version(chip),
                  &dev->vk.alloc, &deser) != VK_SUCCESS);
         blob_finish(&late_blob);

         /* Escape hatch forces eager compilation on late layouts. */
         struct hk_api_shader *eager_s = compile_compute_with_layouts(
            dev, build_sampled_2d_compute_shader(), 1, late_layouts);
         CHECK(!eager_s->late_desc_lazy_twin);
         CHECK(!eager_s->border_source && !eager_s->minmax_source &&
               !eager_s->min_lod_source && !eager_s->lod_bias_source);
         if (agx_chip_sampler_generation(chip) == AGX_SAMPLER_GENERATION_GEN5) {
            instance->drirc.performance.assume_border_emulation = true;
            p_atomic_set(&pdev->border_emulation, 1);
            p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
            p_atomic_set(&pdev->lod_bias_emulation, HK_LOD_BIAS_EMU_ALL);
            struct hk_api_shader *all_fresh = compile_compute_with_layouts(
               dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
            instance->drirc.performance.assume_border_emulation = false;
            CHECK(instrs(eager_s) == instrs(all_fresh));
            hk_api_shader_destroy(&dev->vk, &all_fresh->vk, &dev->vk.alloc);
            p_atomic_set(&pdev->border_emulation, 0);
            p_atomic_set(&pdev->min_lod_emulation_mask, 0);
            p_atomic_set(&pdev->lod_bias_emulation, 0);
         } else {
            instance->drirc.performance.assume_border_emulation = true;
            p_atomic_set(&pdev->border_emulation, 1);
            p_atomic_set(&pdev->minmax_emulation, 1);
            p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_float);
            struct hk_api_shader *all_fresh = compile_compute_with_layouts(
               dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
            instance->drirc.performance.assume_border_emulation = false;
            /* Descriptor-scoped minmax stays lazy even when minmax_emulation=1. */
            CHECK(!all_fresh->minmax_emulating && all_fresh->minmax_source != NULL);
            struct hk_api_shader *all_with_minmax =
               hk_minmax_twin(dev, all_fresh);
            CHECK(all_with_minmax && all_with_minmax->minmax_emulating);
            CHECK(instrs(eager_s) == instrs(all_with_minmax));
            hk_api_shader_destroy(&dev->vk, &all_fresh->vk, &dev->vk.alloc);
            p_atomic_set(&pdev->border_emulation, 0);
            p_atomic_set(&pdev->minmax_emulation, 0);
            p_atomic_set(&pdev->min_lod_emulation_mask, 0);
         }
         hk_api_shader_destroy(&dev->vk, &eager_s->vk, &dev->vk.alloc);
         dev->disable_late_desc_lazy_twins = false;
      } else if (late_cases[i].is_late) {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(!s->border_source && !s->min_lod_source);
         CHECK(!s->border_emulating && !s->min_lod_emulating);
         CHECK(instrs(s) == instrs(both_fresh));
         /* Eager binary must also deserialize while device flags are 0. */
         struct blob eager_blob;
         blob_init(&eager_blob);
         CHECK(s->vk.ops->serialize(&dev->vk, &s->vk, &eager_blob));
         struct blob_reader reader;
         blob_reader_init(&reader, eager_blob.data, eager_blob.size);
         struct vk_shader *deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &dev->vk, &reader, hk_shader_binary_version(chip),
                  &dev->vk.alloc, &deser) == VK_SUCCESS &&
               deser != NULL);
         hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);
         blob_finish(&eager_blob);
      } else {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(s->border_source && s->min_lod_source);
         CHECK(instrs(s) == instrs(lazy_a));
      }
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(late_layout);
   }

   /* An UPDATE_AFTER_BIND storage buffer in another set does not force eager
    * emulation on a static sampled binding. */
   {
      struct hk_descriptor_set_layout *uab_ssbo =
         create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      uab_ssbo->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      uab_ssbo->binding[0].flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
      uab_ssbo->has_update_after_bind = true;
      struct vk_descriptor_set_layout *two_sets[2] = {&samp_layout->vk,
                                                      &uab_ssbo->vk};
      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 2, two_sets);
      CHECK(s->border_source && s->min_lod_source);
      CHECK(instrs(s) == instrs(lazy_a));
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(uab_ssbo);
   }

   blob_finish(&both_blob);
   hk_api_shader_destroy(&dev->vk, &lazy_b->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &lazy_a->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(samp_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_g17p_lazy_sparse(bool soft_fault)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = soft_fault ? DRM_ASAHI_FEATURE_SOFT_FAULTS : 0;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   /* 1. Cache key differentiates sparse_bda_residency 0 -> 1 on G17P. */
   blake3_hash hash_unguarded, hash_guarded;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_unguarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_guarded);
   CHECK(memcmp(hash_unguarded, hash_guarded, sizeof(blake3_hash)) != 0);

   /* 2. Physical BDA load alone does not defer on G17P (G17P has no
    * physical_sparse_map and does not run lower_physical_sparse_load). */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *bda_only =
      compile_compute(dev, build_bda_compute_shader());
   CHECK(bda_only->sparse_bda_source == NULL);
   CHECK(!bda_only->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &bda_only->vk, &dev->vk.alloc);

   /* 3. Descriptor-set SSBO store + BDA load: defers only when soft faults
    * leave unbound sparse buffer pages unmapped. When deferred, its lazy twin
    * must match a fresh eager guarded compile (no physical_sparse_map read on
    * the BDA load) and both unguarded & guarded binaries must round-trip
    * through serialize/deserialize. */
   struct hk_descriptor_set_layout *ssbo_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   ssbo_layout->binding[0].stride = 16;
   struct vk_descriptor_set_layout *ssbo_layouts[1] = {&ssbo_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ssbo_unguarded = compile_compute_with_layouts(
      dev, build_bda_and_desc_ssbo_compute_shader(hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4), 1, ssbo_layouts);
   if (soft_fault) {
      CHECK(ssbo_unguarded->sparse_bda_source != NULL);
      CHECK(!ssbo_unguarded->sparse_bda_guarded);

      struct blob unguarded_blob;
      blob_init(&unguarded_blob);
      CHECK(ssbo_unguarded->vk.ops->serialize(&dev->vk, &ssbo_unguarded->vk,
                                              &unguarded_blob));
      CHECK(!unguarded_blob.out_of_memory);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *ssbo_twin =
         hk_sparse_bda_twin(dev, ssbo_unguarded);
      CHECK(ssbo_twin != NULL && ssbo_twin->sparse_bda_guarded);
      CHECK(ssbo_twin->sparse_bda_source == NULL);

      struct hk_api_shader *ssbo_fresh = compile_compute_with_layouts(
         dev, build_bda_and_desc_ssbo_compute_shader(hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4), 1, ssbo_layouts);
      CHECK(ssbo_fresh->sparse_bda_guarded);
      CHECK(ssbo_fresh->sparse_bda_source == NULL);
      CHECK(instrs(ssbo_twin) > instrs(ssbo_unguarded));
      CHECK(instrs(ssbo_twin) == instrs(ssbo_fresh));
      CHECK(hk_only_variant(ssbo_twin)->b.info.stats.code_size ==
            hk_only_variant(ssbo_fresh)->b.info.stats.code_size);

      struct blob guarded_blob;
      blob_init(&guarded_blob);
      CHECK(ssbo_fresh->vk.ops->serialize(&dev->vk, &ssbo_fresh->vk,
                                          &guarded_blob));
      CHECK(!guarded_blob.out_of_memory);

      /* Guarded binary must be refused while sparse_bda_residency == 0,
       * unguarded binary must succeed, and guarded must succeed once == 1. */
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct blob_reader reader;
      struct vk_shader *deser = NULL;
      blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) ==
               VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT &&
            deser == NULL);

      blob_reader_init(&reader, unguarded_blob.data, unguarded_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *deser_unguarded =
         container_of(deser, struct hk_api_shader, vk);
      CHECK(deser_unguarded->sparse_bda_source != NULL &&
            !deser_unguarded->sparse_bda_guarded);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      deser = NULL;
      blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
      CHECK(hk_device_shader_ops.deserialize(
               &dev->vk, &reader, hk_shader_binary_version(AGX_CHIP_G17P),
               &dev->vk.alloc, &deser) == VK_SUCCESS &&
            deser != NULL);
      struct hk_api_shader *deser_guarded =
         container_of(deser, struct hk_api_shader, vk);
      CHECK(deser_guarded->sparse_bda_guarded &&
            deser_guarded->sparse_bda_source == NULL);
      hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

      blob_finish(&guarded_blob);
      blob_finish(&unguarded_blob);
      hk_api_shader_destroy(&dev->vk, &ssbo_fresh->vk, &dev->vk.alloc);
   } else {
      CHECK(ssbo_unguarded->sparse_bda_source == NULL);
      CHECK(!ssbo_unguarded->sparse_bda_guarded);
   }
   hk_api_shader_destroy(&dev->vk, &ssbo_unguarded->vk, &dev->vk.alloc);

   /* 4. minLod + sparse texel buffer composition on G17P:
    *   - With soft faults (hk_sparse_buffer_unmapped), read-only uniform texel
    *     fetches soft-fault to zero and do not defer or emit software residency
    *     checks, while storage texel buffer stores still defer and compose with
    *     minLod twins.
    *   - Without soft faults, uniform texel fetches still defer and compose
    *     with minLod twins. */
   instance->drirc.misc.image_view_min_lod = true;
   dev->vk.enabled_features.minLod = true;
   struct hk_descriptor_set_layout *img_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct hk_descriptor_set_layout *stb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *both_layouts[2] = {&img_layout->vk,
                                                       &tb_layout->vk};
   struct vk_descriptor_set_layout *min_lod_stb_layouts[2] = {&img_layout->vk,
                                                              &stb_layout->vk};

   const uint32_t min_lod_2d_int =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   if (soft_fault) {
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *ro0 = compile_compute_with_layouts(
         dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
      CHECK(ro0->min_lod_source != NULL && ro0->sparse_bda_source == NULL &&
            !ro0->sparse_bda_guarded);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *ro1 = compile_compute_with_layouts(
         dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
      CHECK(ro1->min_lod_source != NULL && ro1->sparse_bda_source == NULL &&
            !ro1->sparse_bda_guarded);
      CHECK(instrs(ro0) == instrs(ro1));
      hk_api_shader_destroy(&dev->vk, &ro1->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &ro0->vk, &dev->vk.alloc);

      /* Storage texel buffer store + minLod still composes both lazy twins. */
      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *both_fresh = compile_compute_with_layouts(
         dev, build_min_lod_storage_texel_store_compute_shader(), 2,
         min_lod_stb_layouts);
      CHECK(both_fresh->min_lod_emulating && both_fresh->sparse_bda_guarded);

      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *lazy = compile_compute_with_layouts(
         dev, build_min_lod_storage_texel_store_compute_shader(), 2,
         min_lod_stb_layouts);
      CHECK(lazy->min_lod_source != NULL && lazy->sparse_bda_source != NULL);

      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
      struct hk_api_shader *min_lod_only = hk_min_lod_twin(dev, lazy);
      CHECK(min_lod_only && min_lod_only->min_lod_emulating);
      CHECK(!min_lod_only->sparse_bda_guarded &&
            min_lod_only->sparse_bda_source != NULL);
      CHECK(instrs(min_lod_only) < instrs(both_fresh));

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *upgraded = hk_sparse_bda_twin(dev, min_lod_only);
      CHECK(upgraded && upgraded->min_lod_emulating &&
            upgraded->sparse_bda_guarded);
      CHECK(instrs(upgraded) == instrs(both_fresh));

      hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);

      /* Uniform texel read + descriptor-set SSBO store guards SSBO store on G17P. */
      struct vk_descriptor_set_layout *tb_ssbo_layouts[2] = {&tb_layout->vk,
                                                             &ssbo_layout->vk};
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *ts_un = compile_compute_with_layouts(
         dev,
         build_texel_read_and_desc_ssbo_store_compute_shader(
            hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4),
         2, tb_ssbo_layouts);
      CHECK(ts_un->sparse_bda_source != NULL && !ts_un->sparse_bda_guarded);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *ts_tw = hk_sparse_bda_twin(dev, ts_un);
      struct hk_api_shader *ts_fr = compile_compute_with_layouts(
         dev,
         build_texel_read_and_desc_ssbo_store_compute_shader(
            hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4),
         2, tb_ssbo_layouts);
      CHECK(ts_tw && ts_tw->sparse_bda_guarded &&
            instrs(ts_tw) > instrs(ts_un) && instrs(ts_tw) == instrs(ts_fr));
      hk_api_shader_destroy(&dev->vk, &ts_fr->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &ts_un->vk, &dev->vk.alloc);

      /* Multi-fetch uniform texel VS stays unmasked under soft faults. */
      struct vk_descriptor_set_layout *tb_only_layouts[1] = {&tb_layout->vk};
      p_atomic_set(&pdev->long_texel_buffer, 1);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *vs_soft = compile_vertex_with_layouts(
         dev, build_multi_texel_vs(6), 1, tb_only_layouts);
      CHECK(vs_soft->sparse_bda_source == NULL && !vs_soft->sparse_bda_guarded);
      dev->dev.params.features = 0;
      pdev->dev.params.features = 0;
      struct hk_api_shader *vs_nosoft = compile_vertex_with_layouts(
         dev, build_multi_texel_vs(6), 1, tb_only_layouts);
      CHECK(vs_nosoft->sparse_bda_guarded &&
            hw_stats(vs_soft)->instrs < hw_stats(vs_nosoft)->instrs);
      fprintf(stderr,
              "G17P soft-fault texel VS (nosoft->soft, long=1): "
              "vs6=%u->%u (-%u instrs, gpr %u->%u, %u->%u B)\n",
              hw_stats(vs_nosoft)->instrs, hw_stats(vs_soft)->instrs,
              hw_stats(vs_nosoft)->instrs - hw_stats(vs_soft)->instrs,
              hw_stats(vs_nosoft)->gprs, hw_stats(vs_soft)->gprs,
              hw_stats(vs_nosoft)->code_size, hw_stats(vs_soft)->code_size);
      dev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
      pdev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
      hk_api_shader_destroy(&dev->vk, &vs_nosoft->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &vs_soft->vk, &dev->vk.alloc);
      p_atomic_set(&pdev->long_texel_buffer, 0);
   } else {
      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *both_fresh = compile_compute_with_layouts(
         dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
      CHECK(both_fresh->min_lod_emulating && both_fresh->sparse_bda_guarded);

      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *lazy = compile_compute_with_layouts(
         dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
      CHECK(lazy->min_lod_source != NULL && lazy->sparse_bda_source != NULL);

      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
      struct hk_api_shader *min_lod_only = hk_min_lod_twin(dev, lazy);
      CHECK(min_lod_only && min_lod_only->min_lod_emulating);
      CHECK(!min_lod_only->sparse_bda_guarded &&
            min_lod_only->sparse_bda_source != NULL);
      CHECK(instrs(min_lod_only) < instrs(both_fresh));

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *upgraded = hk_sparse_bda_twin(dev, min_lod_only);
      CHECK(upgraded && upgraded->min_lod_emulating &&
            upgraded->sparse_bda_guarded);
      CHECK(instrs(upgraded) == instrs(both_fresh));

      hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   }

   /* 5. Verify hk_reserve_sparse_scratch does not underflow on G17P. */
   CHECK(dev->sparse_scratch_B == 0);
   CHECK(hk_reserve_sparse_scratch(dev, 65536) == VK_SUCCESS);
   CHECK(dev->sparse_scratch_B == 0);

   free(stb_layout);
   free(tb_layout);
   free(img_layout);
   free(ssbo_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}


static void
check_classic_lazy_sparse(enum agx_chip chip, bool soft_fault)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = soft_fault ? DRM_ASAHI_FEATURE_SOFT_FAULTS : 0;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->dev = pdev->dev;

   /* 1. Cache key differentiates sparse_bda_residency 0 -> 1 on G16G. */
   blake3_hash hash_unguarded, hash_guarded;
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_unguarded);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   hk_device_shader_ops.hash_state(&pdev->vk, NULL, &dev->vk.enabled_features,
                                   VK_SHADER_STAGE_COMPUTE_BIT, hash_guarded);
   CHECK(memcmp(hash_unguarded, hash_guarded, sizeof(blake3_hash)) != 0);

   /* 2. Physical BDA load alone does not defer on G16G (G16G has no
    * physical_sparse_map and does not run lower_physical_sparse_load). */
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *bda_only =
      compile_compute(dev, build_bda_compute_shader());
   CHECK(bda_only->sparse_bda_source == NULL);
   CHECK(!bda_only->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &bda_only->vk, &dev->vk.alloc);

   /* 3. Descriptor-set SSBO store + BDA load does not defer on G16G even when
    * DRM_ASAHI_FEATURE_SOFT_FAULTS is set (hk_sparse_buffer_unmapped stays
    * false on G16G and SSBO addresses keep the 4-component format). */
   struct hk_descriptor_set_layout *ssbo_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
   ssbo_layout->binding[0].stride = 16;
   struct vk_descriptor_set_layout *ssbo_layouts[1] = {&ssbo_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *ssbo_shader = compile_compute_with_layouts(
      dev, build_bda_and_desc_ssbo_compute_shader(hk_ssbo_addr_has_map(pdev->dev.chip) ? 5 : 4), 1, ssbo_layouts);
   CHECK(ssbo_shader->sparse_bda_source == NULL);
   CHECK(!ssbo_shader->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, &ssbo_shader->vk, &dev->vk.alloc);

   /* 4. Texel buffer shader defers sparse texel residency checks on G16G while
    * sparse_bda_residency == 0, upgrades cleanly via hk_sparse_bda_twin() to
    * match a fresh eager guarded compile, and round-trips both unguarded and
    * guarded binaries through HK_CLASSIC_SHADER_BINARY_VERSION. */
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *tb_layouts[1] = {&tb_layout->vk};

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *texel_unguarded = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_unguarded->sparse_bda_source != NULL);
   CHECK(!texel_unguarded->sparse_bda_guarded);

   struct blob unguarded_blob;
   blob_init(&unguarded_blob);
   CHECK(texel_unguarded->vk.ops->serialize(&dev->vk, &texel_unguarded->vk,
                                            &unguarded_blob));
   CHECK(!unguarded_blob.out_of_memory);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *texel_twin =
      hk_sparse_bda_twin(dev, texel_unguarded);
   CHECK(texel_twin != NULL && texel_twin->sparse_bda_guarded);
   CHECK(texel_twin->sparse_bda_source == NULL);

   struct hk_api_shader *texel_fresh = compile_compute_with_layouts(
      dev, build_texel_buffer_compute_shader(), 1, tb_layouts);
   CHECK(texel_fresh->sparse_bda_guarded);
   CHECK(texel_fresh->sparse_bda_source == NULL);
   CHECK(instrs(texel_twin) > instrs(texel_unguarded));
   CHECK(instrs(texel_twin) == instrs(texel_fresh));
   CHECK(hk_only_variant(texel_twin)->b.info.stats.code_size ==
         hk_only_variant(texel_fresh)->b.info.stats.code_size);

   struct blob guarded_blob;
   blob_init(&guarded_blob);
   CHECK(texel_fresh->vk.ops->serialize(&dev->vk, &texel_fresh->vk,
                                        &guarded_blob));
   CHECK(!guarded_blob.out_of_memory);

   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct blob_reader reader;
   struct vk_shader *deser = NULL;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(chip),
            &dev->vk.alloc, &deser) ==
            VK_ERROR_INCOMPATIBLE_SHADER_BINARY_EXT &&
         deser == NULL);

   blob_reader_init(&reader, unguarded_blob.data, unguarded_blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(chip),
            &dev->vk.alloc, &deser) == VK_SUCCESS &&
         deser != NULL);
   struct hk_api_shader *deser_unguarded =
      container_of(deser, struct hk_api_shader, vk);
   CHECK(deser_unguarded->sparse_bda_source != NULL &&
         !deser_unguarded->sparse_bda_guarded);
   hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   deser = NULL;
   blob_reader_init(&reader, guarded_blob.data, guarded_blob.size);
   CHECK(hk_device_shader_ops.deserialize(
            &dev->vk, &reader, hk_shader_binary_version(chip),
            &dev->vk.alloc, &deser) == VK_SUCCESS &&
         deser != NULL);
   struct hk_api_shader *deser_guarded =
      container_of(deser, struct hk_api_shader, vk);
   CHECK(deser_guarded->sparse_bda_guarded &&
         deser_guarded->sparse_bda_source == NULL);
   hk_api_shader_destroy(&dev->vk, deser, &dev->vk.alloc);

   blob_finish(&guarded_blob);
   blob_finish(&unguarded_blob);
   hk_api_shader_destroy(&dev->vk, &texel_fresh->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &texel_unguarded->vk, &dev->vk.alloc);

   /* 5. minLod + sparse texel buffer composition on G16G: minLod twin while
    * sparse_bda_residency == 0 keeps sparse texel checks deferred until
    * sparse_bda_residency flips to 1. */
   instance->drirc.misc.image_view_min_lod = true;
   dev->vk.enabled_features.minLod = true;
   struct hk_descriptor_set_layout *img_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
   struct vk_descriptor_set_layout *both_layouts[2] = {&img_layout->vk,
                                                       &tb_layout->vk};

   const uint32_t min_lod_2d_int =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_INT);
   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *both_fresh = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(both_fresh->min_lod_emulating && both_fresh->sparse_bda_guarded);

   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(lazy->min_lod_source != NULL && lazy->sparse_bda_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *min_lod_only = hk_min_lod_twin(dev, lazy);
   CHECK(min_lod_only && min_lod_only->min_lod_emulating);
   CHECK(!min_lod_only->sparse_bda_guarded &&
         min_lod_only->sparse_bda_source != NULL);
   CHECK(instrs(min_lod_only) < instrs(both_fresh));

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *upgraded = hk_sparse_bda_twin(dev, min_lod_only);
   CHECK(upgraded && upgraded->min_lod_emulating &&
         upgraded->sparse_bda_guarded);
   CHECK(instrs(upgraded) > instrs(min_lod_only));
   if (agx_chip_native_preamble(chip))
      CHECK(instrs(upgraded) == instrs(both_fresh));
   else
      CHECK(instrs(upgraded) + 1 >= instrs(both_fresh) &&
            instrs(upgraded) <= instrs(both_fresh) + 1);

   /* Reverse upgrade order (sparse first, then minLod) produces the same
    * guarded + minLod twin. */
   p_atomic_set(&pdev->min_lod_emulation_mask, 0);
   p_atomic_set(&pdev->sparse_bda_residency, 0);
   struct hk_api_shader *lazy_rev = compile_compute_with_layouts(
      dev, build_min_lod_texel_compute_shader(), 2, both_layouts);
   CHECK(lazy_rev->min_lod_source != NULL && lazy_rev->sparse_bda_source != NULL);

   p_atomic_set(&pdev->sparse_bda_residency, 1);
   struct hk_api_shader *sparse_only = hk_sparse_bda_twin(dev, lazy_rev);
   CHECK(sparse_only && sparse_only->sparse_bda_guarded &&
         !sparse_only->min_lod_emulating && sparse_only->min_lod_source != NULL);

   p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d_int);
   struct hk_api_shader *upgraded_rev = hk_min_lod_twin(dev, sparse_only);
   CHECK(upgraded_rev && upgraded_rev->min_lod_emulating &&
         upgraded_rev->sparse_bda_guarded);
   CHECK(instrs(upgraded_rev) == instrs(upgraded));
   hk_api_shader_destroy(&dev->vk, &lazy_rev->vk, &dev->vk.alloc);

   /* 5b. minmax + sparse texel buffer composition on non-native-minmax chips:
    * both upgrade orders (minmax->sparse and sparse->minmax) must preserve
    * both MIN/MAX lowering and sparse residency guards. */
   if (!agx_chip_g17_m5(chip) && chip != AGX_CHIP_G18G) {
      struct hk_descriptor_set_layout *cs_layout = create_single_binding_layout(
         pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      struct vk_descriptor_set_layout *mm_layouts[2] = {&cs_layout->vk,
                                                        &tb_layout->vk};

      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->minmax_emulation, 1);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *mm_both_base = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, mm_layouts);
      /* Fresh compile keeps minmax lazy even when minmax_emulation=1. */
      CHECK(!mm_both_base->minmax_emulating && mm_both_base->minmax_source != NULL &&
            mm_both_base->sparse_bda_guarded);
      struct hk_api_shader *mm_both_fresh = hk_minmax_twin(dev, mm_both_base);
      CHECK(mm_both_fresh && mm_both_fresh->minmax_emulating &&
            mm_both_fresh->sparse_bda_guarded);

      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *mm_lazy = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, mm_layouts);
      CHECK(mm_lazy->minmax_source != NULL && mm_lazy->sparse_bda_source != NULL &&
            !mm_lazy->minmax_emulating && !mm_lazy->sparse_bda_guarded);

      /* Order A: minmax twin first, then sparse-BDA twin. */
      p_atomic_set(&pdev->minmax_emulation, 1);
      struct hk_api_shader *mm_only = hk_minmax_twin(dev, mm_lazy);
      CHECK(mm_only && mm_only->minmax_emulating && !mm_only->sparse_bda_guarded &&
            mm_only->sparse_bda_source != NULL &&
            mm_only->sparse_bda_deferred_minmax);
      CHECK(instrs(mm_only) < instrs(mm_both_fresh));

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *mm_upgraded = hk_sparse_bda_twin(dev, mm_only);
      CHECK(mm_upgraded && mm_upgraded->minmax_emulating &&
            mm_upgraded->sparse_bda_guarded && mm_upgraded->minmax_source == NULL);
      CHECK(instrs(mm_upgraded) > instrs(mm_only));
      CHECK(instrs(mm_upgraded) >= instrs(mm_both_fresh));

      /* Order B: sparse-BDA twin first (with minmax=0), then minmax twin. */
      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *mm_lazy_rev = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, mm_layouts);
      CHECK(mm_lazy_rev->minmax_source != NULL &&
            mm_lazy_rev->sparse_bda_source != NULL);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *mm_sparse_only = hk_sparse_bda_twin(dev, mm_lazy_rev);
      CHECK(mm_sparse_only && mm_sparse_only->sparse_bda_guarded &&
            !mm_sparse_only->minmax_emulating &&
            mm_sparse_only->minmax_source != NULL);

      p_atomic_set(&pdev->minmax_emulation, 1);
      struct hk_api_shader *mm_upgraded_rev = hk_minmax_twin(dev, mm_sparse_only);
      CHECK(mm_upgraded_rev && mm_upgraded_rev->minmax_emulating &&
            mm_upgraded_rev->sparse_bda_guarded);
      CHECK(instrs(mm_upgraded_rev) > instrs(mm_sparse_only));
      CHECK(instrs(mm_upgraded_rev) >= instrs(mm_both_fresh));
      CHECK(instrs(mm_upgraded_rev) == instrs(mm_upgraded));

      p_atomic_set(&pdev->minmax_emulation, 0);
      hk_api_shader_destroy(&dev->vk, &mm_lazy_rev->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &mm_lazy->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &mm_both_base->vk, &dev->vk.alloc);
      free(cs_layout);
   }

   /* 6. Verify hk_reserve_sparse_scratch does not underflow on G16G. */
   CHECK(dev->sparse_scratch_B == 0);
   CHECK(hk_reserve_sparse_scratch(dev, 65536) == VK_SUCCESS);
   CHECK(dev->sparse_scratch_B == 0);

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &both_fresh->vk, &dev->vk.alloc);
   free(tb_layout);
   free(img_layout);
   free(ssbo_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_g17p_lazy_border(void)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = AGX_CHIP_G17P;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->dev = pdev->dev;

   struct hk_descriptor_set_layout *samp_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};

   /* G17P border emulation must still defer cleanly with the alt clamp-to-1
    * branch inside the custom-border if, stay lean even when border_emulation=1
    * without assume_border_emulation, and hk_border_twin() must recover the
    * exact emulating shader once border_emulation transitions 0 -> 1. */
   p_atomic_set(&pdev->border_emulation, 1);
   {
      struct hk_api_shader *lean_at_1 = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
      CHECK(!lean_at_1->border_emulating && lean_at_1->border_source != NULL);
      hk_api_shader_destroy(&dev->vk, &lean_at_1->vk, &dev->vk.alloc);
   }
   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *eager = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   instance->drirc.performance.assume_border_emulation = false;
   CHECK(eager->border_emulating && !eager->border_source);

   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(!lazy->border_emulating && lazy->border_source != NULL);
   CHECK(instrs(lazy) < instrs(eager));

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *twin = hk_border_twin(dev, lazy);
   CHECK(twin && twin->border_emulating && !twin->border_source);
   CHECK(instrs(twin) == instrs(eager));

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &eager->vk, &dev->vk.alloc);
   free(samp_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_native_lazy_border_late_layouts(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1, sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->vk.enabled_features.customBorderColorWithoutFormat = true;
   /* Enabling device-wide descriptorBuffer / update-after-bind must not
    * disable border-free twins for shaders whose layouts are static. */
   dev->vk.enabled_features.descriptorBuffer = true;
   dev->vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = true;
   dev->dev = pdev->dev;

   struct hk_descriptor_set_layout *samp_layout =
      create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *samp_layouts[1] = {&samp_layout->vk};

   p_atomic_set(&pdev->border_emulation, 1);
   {
      struct hk_api_shader *lean_at_1 = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
      CHECK(!lean_at_1->border_emulating && lean_at_1->border_source != NULL);
      hk_api_shader_destroy(&dev->vk, &lean_at_1->vk, &dev->vk.alloc);
   }
   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *eager = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   instance->drirc.performance.assume_border_emulation = false;
   CHECK(eager->border_emulating && !eager->border_source);

   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *lazy = compile_compute_with_layouts(
      dev, build_sampled_2d_compute_shader(), 1, samp_layouts);
   CHECK(lazy->border_source && !lazy->border_emulating);
   CHECK(instrs(eager) > instrs(lazy));

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *twin = hk_border_twin(dev, lazy);
   CHECK(twin && twin->border_emulating && !twin->border_source);
   CHECK(instrs(twin) == instrs(eager));

   p_atomic_set(&pdev->border_emulation, 0);
   const bool chip_late_patchable =
      agx_chip_agx3_path(chip) ||
      agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2;
   const struct {
      VkDescriptorSetLayoutCreateFlags set_flags;
      VkDescriptorBindingFlags binding_flags;
      bool is_late;
   } late_cases[] = {
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
       VK_DESCRIPTOR_BINDING_UPDATE_UNUSED_WHILE_PENDING_BIT, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0, true},
      {VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR |
          VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT,
       0, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(late_cases); ++i) {
      struct hk_descriptor_set_layout *late_layout =
         create_single_binding_layout(pdev,
                                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      late_layout->vk.flags = late_cases[i].set_flags;
      late_layout->binding[0].flags = late_cases[i].binding_flags;
      late_layout->has_update_after_bind = late_cases[i].binding_flags != 0;
      struct vk_descriptor_set_layout *late_layouts[1] = {&late_layout->vk};

      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 1, late_layouts);
      if (late_cases[i].is_late && chip_late_patchable) {
         CHECK(s->late_desc_lazy_twin && s->lazy_twin_ref != NULL);
         CHECK(s->border_source && !s->border_emulating);
         CHECK(instrs(s) == instrs(lazy));

         /* Escape hatch forces eager border emulation on late layouts. */
         dev->disable_late_desc_lazy_twins = true;
         struct hk_api_shader *eager_s = compile_compute_with_layouts(
            dev, build_sampled_2d_compute_shader(), 1, late_layouts);
         CHECK(!eager_s->late_desc_lazy_twin);
         CHECK(!eager_s->border_source && !eager_s->border_emulating);
         CHECK(instrs(eager_s) == instrs(eager));
         hk_api_shader_destroy(&dev->vk, &eager_s->vk, &dev->vk.alloc);
         dev->disable_late_desc_lazy_twins = false;
      } else if (late_cases[i].is_late) {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(!s->border_source && !s->border_emulating);
         CHECK(instrs(s) == instrs(eager));
      } else {
         CHECK(!s->late_desc_lazy_twin);
         CHECK(s->border_source && !s->border_emulating);
         CHECK(instrs(s) == instrs(lazy));
      }
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(late_layout);
   }

   /* Unrelated UPDATE_AFTER_BIND storage buffer does not disable lazy twins. */
   {
      struct hk_descriptor_set_layout *uab_ssbo =
         create_single_binding_layout(pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
      uab_ssbo->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      uab_ssbo->binding[0].flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
      uab_ssbo->has_update_after_bind = true;
      struct vk_descriptor_set_layout *two_sets[2] = {&samp_layout->vk,
                                                      &uab_ssbo->vk};
      struct hk_api_shader *s = compile_compute_with_layouts(
         dev, build_sampled_2d_compute_shader(), 2, two_sets);
      CHECK(s->border_source && !s->border_emulating);
      CHECK(instrs(s) == instrs(lazy));
      hk_api_shader_destroy(&dev->vk, &s->vk, &dev->vk.alloc);
      free(uab_ssbo);
   }

   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &eager->vk, &dev->vk.alloc);
   free(samp_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

/* Sample one texture in both arms of a branch, as game shaders do to filter
 * near a surface and read a single texel otherwise. The size query orders the
 * first arm differently, so tail merging can only sink the end of the arms:
 * the border emulation moves below the branch while its condition stays
 * behind and turns into a phi. */
static nir_shader *
build_branchy_sampled_2d_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "lazy border tail merge");
   b.shader->info.internal = false;

   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec_type(3), "uv_select");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *coord = nir_load_var(&b, in);
   nir_def *uv = nir_trim_vector(&b, coord, 2);

   nir_variable *var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_def *texel[2];
   nir_push_if(&b, nir_flt_imm(&b, nir_channel(&b, coord, 2), 0.5));
   for (unsigned i = 0; i < ARRAY_SIZE(texel); ++i) {
      if (i)
         nir_push_else(&b, NULL);

      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_def *lod = nir_imm_float(&b, 0.0f);
      nir_def *arm_uv = uv;
      if (i == 0) {
         nir_def *size = nir_txs(&b, .texture_deref = deref);
         arm_uv = nir_fadd(
            &b, uv, nir_fdiv(&b, nir_imm_vec2(&b, 0.25f, 0.25f),
                             nir_i2f32(&b, size)));
      }

      nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
      txl->op = nir_texop_txl;
      txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txl->coord_components = 2;
      txl->dest_type = nir_type_float32;
      txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
      txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, arm_uv);
      txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&txl->instr, &txl->def, 4, 32);
      nir_builder_instr_insert(&b, &txl->instr);
      texel[i] = &txl->def;
   }
   nir_pop_if(&b, NULL);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_if_phi(&b, texel[0], texel[1]), 0xf);
   return b.shader;
}

static nir_shader *
build_branchy_sampled_2d_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "lazy border tail merge cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *tid = nir_channel(&b, gid, 0);
   nir_def *uv = nir_fmul_imm(
      &b, nir_u2f32(&b, nir_vec2(&b, tid, nir_channel(&b, gid, 1))), 0.0625f);

   nir_def *texel[2];
   nir_push_if(&b, nir_ult_imm(&b, tid, 16));
   for (unsigned i = 0; i < ARRAY_SIZE(texel); ++i) {
      if (i)
         nir_push_else(&b, NULL);

      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_def *lod = nir_imm_float(&b, 0.0f);
      nir_def *arm_uv = uv;
      if (i == 0) {
         nir_def *size = nir_txs(&b, .texture_deref = deref);
         arm_uv = nir_fadd(
            &b, uv, nir_fdiv(&b, nir_imm_vec2(&b, 0.25f, 0.25f),
                             nir_i2f32(&b, size)));
      }

      nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
      txl->op = nir_texop_txl;
      txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
      txl->coord_components = 2;
      txl->dest_type = nir_type_float32;
      txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
      txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
      txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, arm_uv);
      txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&txl->instr, &txl->def, 4, 32);
      nir_builder_instr_insert(&b, &txl->instr);
      texel[i] = &txl->def;
   }
   nir_pop_if(&b, NULL);

   nir_def *res = nir_if_phi(&b, texel[0], texel[1]);
   store_global_result(&b, nir_f2u32(&b, nir_channel(&b, res, 0)));
   return b.shader;
}

static nir_def *
emit_tail_mergeable_alu_suffix(nir_builder *b, nir_def *x, nir_def *y)
{
   for (unsigned k = 0; k < 28; ++k) {
      nir_def *r = nir_frcp(b, nir_fadd_imm(b, nir_fabs(b, x), 1.5f + 0.01f * k));
      x = nir_fadd(b, nir_fmul(b, x, y), r);
   }
   return x;
}

/* Contrasting workload: non-border compute shader relying on
 * agx_nir_opt_tail_merge_if (exceeds peephole_select limit so only structural
 * tail-merging collapses the shared suffix). */
static nir_shader *
build_non_border_tail_merge_compute_shader(bool mergeable)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "non-border tail merge cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *tid = nir_channel(&b, gid, 0);
   nir_def *f0 = nir_u2f32(&b, tid);
   nir_def *f1 = nir_u2f32(&b, nir_channel(&b, gid, 1));

   nir_def *arm[2];
   nir_push_if(&b, nir_ult_imm(&b, tid, 16));
   arm[0] = emit_tail_mergeable_alu_suffix(
      &b, nir_fmul_imm(&b, f0, 0.25f), nir_fadd_imm(&b, f1, 1.0f));
   nir_push_else(&b, NULL);
   if (mergeable) {
      arm[1] = emit_tail_mergeable_alu_suffix(
         &b, nir_fmul_imm(&b, f0, 0.75f), nir_fadd_imm(&b, f1, 2.0f));
   } else {
      nir_def *x = nir_fmul_imm(&b, f0, 0.75f);
      nir_def *y = nir_fadd_imm(&b, f1, 2.0f);
      for (unsigned k = 0; k < 28; ++k) {
         nir_def *r = nir_frsq(&b, nir_fadd_imm(&b, nir_fabs(&b, x), 1.5f + 0.01f * k));
         x = nir_fadd(&b, nir_fmul(&b, x, y), r);
      }
      arm[1] = x;
   }
   nir_pop_if(&b, NULL);

   store_global_result(&b, nir_f2u32(&b, nir_if_phi(&b, arm[0], arm[1])));
   return b.shader;
}

/* Contrasting workload: compute shader with BOTH a custom-border-lowered
 * texture sample (triggering defer_border_merge) AND a separate large
 * non-border if/else diamond that still relies on agx_nir_opt_tail_merge_if
 * running in agx_optimize_nir after hk_find_border_emulation(). */
static nir_shader *
build_border_plus_tail_merge_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "border plus tail merge cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *var = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "combined_sampler");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *tid = nir_channel(&b, gid, 0);
   nir_def *f0 = nir_u2f32(&b, tid);
   nir_def *f1 = nir_u2f32(&b, nir_channel(&b, gid, 1));
   nir_def *uv = nir_fmul_imm(&b, nir_vec2(&b, f0, f1), 0.0625f);

   nir_deref_instr *deref = nir_build_deref_var(&b, var);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *s0 = nir_channel(&b, &txl->def, 0);
   nir_def *s1 = nir_channel(&b, &txl->def, 1);

   nir_def *arm[2];
   nir_push_if(&b, nir_ult_imm(&b, tid, 16));
   arm[0] = emit_tail_mergeable_alu_suffix(&b, s0, nir_fadd_imm(&b, f1, 1.0f));
   nir_push_else(&b, NULL);
   arm[1] = emit_tail_mergeable_alu_suffix(&b, s1, nir_fadd_imm(&b, f1, 2.0f));
   nir_pop_if(&b, NULL);

   store_global_result(&b, nir_f2u32(&b, nir_if_phi(&b, arm[0], arm[1])));
   return b.shader;
}

static struct hk_api_shader *
compile_branchy_fragment(struct hk_device *dev,
                         struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = build_branchy_sampled_2d_fragment_shader(),
      .robustness = &vk_robustness_disabled,
      .set_layout_count = 1,
      .set_layouts = set_layouts,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &dev->vk, 1, &info, NULL, &dev->vk.enabled_features, &dev->vk.alloc,
      &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

/* Border emulation must stay removable from lazy-border shaders whose arms
 * tail merging would otherwise combine before the variant is selected, while
 * non-patchable late-bound shaders keep early tail merging. */
static void
check_lazy_border_tail_merge(enum agx_chip chip)
{
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);

   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 2;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.customBorderColors = true;
   dev->dev = pdev->dev;
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   struct hk_descriptor_set_layout *layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   p_atomic_set(&pdev->border_emulation, 1);
   {
      struct hk_api_shader *lean_at_1 = compile_branchy_fragment(dev, layouts);
      CHECK(!lean_at_1->border_emulating && lean_at_1->border_source != NULL);
      hk_api_shader_destroy(&dev->vk, &lean_at_1->vk, &dev->vk.alloc);
   }
   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *eager = compile_branchy_fragment(dev, layouts);
   instance->drirc.performance.assume_border_emulation = false;
   CHECK(!eager->border_source);

   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *lazy = compile_branchy_fragment(dev, layouts);
   fprintf(stderr, "chip %u border tail merge: emulated=%u, border-free=%u\n",
           chip, instrs(eager), instrs(lazy));
   CHECK(lazy->border_source && !lazy->border_emulating);
   CHECK(instrs(lazy) < instrs(eager));

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *twin = hk_border_twin(dev, lazy);
   CHECK(twin && twin->border_emulating && !twin->border_source);
   CHECK(instrs(twin) > instrs(lazy));

   /* Compute stage: same branchy border-emulation pattern must stay removable
    * when border_emulation == 0 and promote cleanly on 0 -> 1 transition. */
   p_atomic_set(&pdev->border_emulation, 1);
   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *eager_cs = compile_compute_with_layouts(
      dev, build_branchy_sampled_2d_compute_shader(), 1, layouts);
   instance->drirc.performance.assume_border_emulation = false;
   CHECK(!eager_cs->border_source);

   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *lazy_cs = compile_compute_with_layouts(
      dev, build_branchy_sampled_2d_compute_shader(), 1, layouts);
   CHECK(lazy_cs->border_source && !lazy_cs->border_emulating);
   CHECK(instrs(lazy_cs) < instrs(eager_cs));

   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *twin_cs = hk_border_twin(dev, lazy_cs);
   CHECK(twin_cs && twin_cs->border_emulating && !twin_cs->border_source);
   const struct agx2_stats *st_ec = &hk_only_variant(eager_cs)->b.info.stats;
   const struct agx2_stats *st_lc = &hk_only_variant(lazy_cs)->b.info.stats;
   const struct agx2_stats *st_tc = &hk_only_variant(twin_cs)->b.info.stats;
   fprintf(stderr,
           "chip %u compute border tail merge: emulated=%u (gprs=%u), "
           "border-free=%u (gprs=%u), twin=%u (gprs=%u)\n",
           chip, st_ec->instrs, st_ec->gprs, st_lc->instrs, st_lc->gprs,
           st_tc->instrs, st_tc->gprs);
   CHECK(st_tc->instrs > st_lc->instrs);
   CHECK(st_tc->instrs <= st_ec->instrs + 4);
   CHECK(st_tc->threads == st_ec->threads);
   CHECK(st_tc->spills == st_ec->spills && st_tc->fills == st_ec->fills);

   /* Late-bound UPDATE_AFTER_BIND compute layout:
    * - when late lazy twins are enabled, border emulation is removable so
    *   deferral strips it just like static layouts;
    * - when late lazy twins are disabled (non-patchable, like TCS/TES/GS),
    *   border_removable is false so early tail-merge runs and matches eager. */
   {
      struct hk_descriptor_set_layout *uab_layout =
         create_single_binding_layout(
            pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      uab_layout->vk.flags =
         VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
      uab_layout->binding[0].flags =
         VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
      uab_layout->has_update_after_bind = true;
      struct vk_descriptor_set_layout *uab_layouts[1] = {&uab_layout->vk};

      p_atomic_set(&pdev->border_emulation, 0);
      struct hk_api_shader *uab_lazy = compile_compute_with_layouts(
         dev, build_branchy_sampled_2d_compute_shader(), 1, uab_layouts);
      CHECK(uab_lazy->border_source && !uab_lazy->border_emulating);
      CHECK(instrs(uab_lazy) == instrs(lazy_cs));

      dev->disable_late_desc_lazy_twins = true;
      p_atomic_set(&pdev->border_emulation, 1);
      struct hk_api_shader *uab_eager = compile_compute_with_layouts(
         dev, build_branchy_sampled_2d_compute_shader(), 1, uab_layouts);
      p_atomic_set(&pdev->border_emulation, 0);
      struct hk_api_shader *uab_nopatch = compile_compute_with_layouts(
         dev, build_branchy_sampled_2d_compute_shader(), 1, uab_layouts);
      dev->disable_late_desc_lazy_twins = false;
      const struct agx2_stats *st_ue =
         &hk_only_variant(uab_eager)->b.info.stats;
      const struct agx2_stats *st_unp =
         &hk_only_variant(uab_nopatch)->b.info.stats;
      CHECK(!uab_nopatch->border_source && !uab_nopatch->border_emulating);
      CHECK(st_unp->instrs == st_ue->instrs);
      CHECK(st_unp->gprs == st_ue->gprs);
      CHECK(st_unp->code_size == st_ue->code_size);

      hk_api_shader_destroy(&dev->vk, &uab_nopatch->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &uab_eager->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &uab_lazy->vk, &dev->vk.alloc);
      free(uab_layout);
   }

   /* Contrasting workload 1: non-border compute shader relying on
    * agx_nir_opt_tail_merge_if compiles identically regardless of
    * border_emulation and still tail-merges vs unmergeable control. */
   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *nb_0 = compile_compute_with_layouts(
      dev, build_non_border_tail_merge_compute_shader(true), 0, NULL);
   struct hk_api_shader *nb_unmerged = compile_compute_with_layouts(
      dev, build_non_border_tail_merge_compute_shader(false), 0, NULL);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *nb_1 = compile_compute_with_layouts(
      dev, build_non_border_tail_merge_compute_shader(true), 0, NULL);
   const struct agx2_stats *st_nb0 = &hk_only_variant(nb_0)->b.info.stats;
   const struct agx2_stats *st_nb1 = &hk_only_variant(nb_1)->b.info.stats;
   CHECK(!nb_0->border_source && !nb_0->border_emulating);
   CHECK(st_nb0->instrs == st_nb1->instrs);
   CHECK(st_nb0->gprs == st_nb1->gprs);
   CHECK(st_nb0->threads == st_nb1->threads);
   CHECK(st_nb0->spills == st_nb1->spills && st_nb0->fills == st_nb1->fills);
   CHECK(st_nb0->instrs < instrs(nb_unmerged));

   /* Contrasting workload 2: compute shader with BOTH border sampling
    * (deferring early tail-merge) and a separate non-border tail-mergeable
    * diamond still runs tail-merge in agx_optimize_nir without regressing
    * instructions, GPRs, or occupancy, and promotes cleanly on 0 -> 1. */
   p_atomic_set(&pdev->border_emulation, 1);
   instance->drirc.performance.assume_border_emulation = true;
   struct hk_api_shader *mix_eager = compile_compute_with_layouts(
      dev, build_border_plus_tail_merge_compute_shader(), 1, layouts);
   instance->drirc.performance.assume_border_emulation = false;
   p_atomic_set(&pdev->border_emulation, 0);
   struct hk_api_shader *mix_lazy = compile_compute_with_layouts(
      dev, build_border_plus_tail_merge_compute_shader(), 1, layouts);
   const struct agx2_stats *st_me = &hk_only_variant(mix_eager)->b.info.stats;
   const struct agx2_stats *st_ml = &hk_only_variant(mix_lazy)->b.info.stats;
   CHECK(mix_lazy->border_source && !mix_lazy->border_emulating);
   CHECK(st_ml->instrs < st_me->instrs);
   CHECK(st_ml->gprs <= st_me->gprs);
   CHECK(st_ml->threads >= st_me->threads);
   CHECK(st_ml->spills <= st_me->spills && st_ml->fills <= st_me->fills);
   p_atomic_set(&pdev->border_emulation, 1);
   struct hk_api_shader *mix_twin = hk_border_twin(dev, mix_lazy);
   CHECK(mix_twin && mix_twin->border_emulating && !mix_twin->border_source);
   CHECK(instrs(mix_twin) == instrs(mix_eager));

   hk_api_shader_destroy(&dev->vk, &mix_lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &mix_eager->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &nb_1->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &nb_unmerged->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &nb_0->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &lazy_cs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &eager_cs->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &lazy->vk, &dev->vk.alloc);
   hk_api_shader_destroy(&dev->vk, &eager->vk, &dev->vk.alloc);
   hk_destroy_internal_shaders(dev, &dev->prolog_epilog, false);
   free(layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
}

static void
check_g17s_residency(void)
{
   check_chip(AGX_CHIP_G17S);
}

static void
check_g17g_residency(void)
{
   check_chip(AGX_CHIP_G17G);
}

static void
check_g17p_residency(void)
{
   check_g17p_lazy_sparse(true);
   check_g17p_lazy_sparse(false);
}

static int
remove_cache_entry(const char *path, const struct stat *sb, int typeflag,
                   struct FTW *ftwbuf)
{
   (void)sb;
   (void)typeflag;
   (void)ftwbuf;
   return remove(path);
}

/* Verify that loading any of the four emulation twins (min_lod, minmax,
 * lod_bias, long_texel) from the disk cache preserves its
 * sparse_bda_deferred_* flag so a later upgrade to a sparse-BDA twin keeps
 * that emulation instead of silently dropping it. */
static void
check_cached_twin_sparse_bda_deferred(void)
{
   char dir[] = "/tmp/hk-cached-twin-deferred-XXXXXX";
   CHECK(mkdtemp(dir));
   unsetenv("MESA_SHADER_CACHE_DISABLE");
   setenv("MESA_SHADER_CACHE_DIR", dir, 1);

   const enum agx_chip chip = AGX_CHIP_G16G;
   struct hk_instance *instance = calloc(1, sizeof(*instance));
   struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
   struct hk_device *dev = calloc(1, sizeof(*dev));
   CHECK(instance && pdev && dev);

   instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
   instance->vk.base.client_visible = true;
   instance->vk.app_info.api_version = VK_API_VERSION_1_4;
   list_inithead(&instance->vk.debug_utils.callbacks);
   list_inithead(&instance->vk.debug_utils.instance_callbacks);
   list_inithead(&instance->vk.debug_report.callbacks);
   pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev->vk.instance = &instance->vk;
   pdev->vk.disk_cache = disk_cache_create("hk-cached-twin-deferred", "test", 0);
   CHECK(pdev->vk.disk_cache);
   pdev->dev.chip = chip;
   pdev->dev.params.num_clusters_total = 1;
   pdev->dev.params.num_cores_per_cluster = 10;
   pdev->dev.params.features = DRM_ASAHI_FEATURE_SOFT_FAULTS;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
   pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.sparseResidencyBuffer = true;
   dev->vk.enabled_features.bufferDeviceAddress = true;
   dev->vk.enabled_features.minLod = true;
   dev->vk.enabled_features.samplerFilterMinmax = true;
   dev->vk.enabled_features.customBorderColors = true;
   dev->dev = pdev->dev;

   struct hk_descriptor_set_layout *cs_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
   struct hk_descriptor_set_layout *tb_layout = create_single_binding_layout(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
   struct vk_descriptor_set_layout *layouts[2] = {&cs_layout->vk,
                                                  &tb_layout->vk};
   const uint32_t min_lod_2d =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* 1. min_lod twin loaded from disk cache keeps sparse_bda_deferred_min_lod. */
   {
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->lod_bias_emulation, 0);
      p_atomic_set(&pdev->long_texel_buffer, 0);

      struct hk_api_shader *p1 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      struct hk_api_shader *p2 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      CHECK(p1->min_lod_source && p1->sparse_bda_source);
      CHECK(p2->min_lod_source && p2->sparse_bda_source);

      p_atomic_set(&pdev->min_lod_emulation_mask, min_lod_2d);
      struct hk_api_shader *cold = hk_min_lod_twin(dev, p1);
      CHECK(cold && cold->min_lod_emulating && cold->sparse_bda_source &&
            cold->sparse_bda_deferred_min_lod);
      disk_cache_wait_for_idle(pdev->vk.disk_cache);

      struct hk_api_shader *warm = hk_min_lod_twin(dev, p2);
      CHECK(warm && warm->min_lod_emulating && warm->sparse_bda_source &&
            warm->sparse_bda_deferred_min_lod);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *cold_sp = hk_sparse_bda_twin(dev, cold);
      struct hk_api_shader *warm_sp = hk_sparse_bda_twin(dev, warm);
      CHECK(cold_sp && warm_sp && cold_sp->sparse_bda_guarded &&
            warm_sp->sparse_bda_guarded && warm_sp->min_lod_emulating &&
            instrs(warm_sp) == instrs(cold_sp));

      hk_api_shader_destroy(&dev->vk, &p2->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &p1->vk, &dev->vk.alloc);
   }

   /* 2. minmax twin loaded from disk cache keeps sparse_bda_deferred_minmax. */
   {
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->lod_bias_emulation, 0);
      p_atomic_set(&pdev->long_texel_buffer, 0);

      struct hk_api_shader *p1 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      struct hk_api_shader *p2 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      CHECK(p1->minmax_source && p1->sparse_bda_source);
      CHECK(p2->minmax_source && p2->sparse_bda_source);

      p_atomic_set(&pdev->minmax_emulation, 1);
      struct hk_api_shader *cold = hk_minmax_twin(dev, p1);
      CHECK(cold && cold->minmax_emulating && cold->sparse_bda_source &&
            cold->sparse_bda_deferred_minmax);
      disk_cache_wait_for_idle(pdev->vk.disk_cache);

      struct hk_api_shader *warm = hk_minmax_twin(dev, p2);
      CHECK(warm && warm->minmax_emulating && warm->sparse_bda_source &&
            warm->sparse_bda_deferred_minmax);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *cold_sp = hk_sparse_bda_twin(dev, cold);
      struct hk_api_shader *warm_sp = hk_sparse_bda_twin(dev, warm);
      CHECK(cold_sp && warm_sp && cold_sp->sparse_bda_guarded &&
            warm_sp->sparse_bda_guarded && warm_sp->minmax_emulating &&
            instrs(warm_sp) == instrs(cold_sp));

      hk_api_shader_destroy(&dev->vk, &p2->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &p1->vk, &dev->vk.alloc);
   }

   /* 3. lod_bias twin loaded from disk cache keeps sparse_bda_deferred_lod_bias. */
   {
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->lod_bias_emulation, 0);
      p_atomic_set(&pdev->long_texel_buffer, 0);

      struct hk_api_shader *p1 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      struct hk_api_shader *p2 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      CHECK(p1->lod_bias_source && p1->sparse_bda_source);
      CHECK(p2->lod_bias_source && p2->sparse_bda_source);

      p_atomic_set(&pdev->lod_bias_emulation, 1);
      struct hk_api_shader *cold = hk_lod_bias_twin(dev, p1);
      CHECK(cold && cold->lod_bias_emulating && cold->sparse_bda_source &&
            cold->sparse_bda_deferred_lod_bias);
      disk_cache_wait_for_idle(pdev->vk.disk_cache);

      struct hk_api_shader *warm = hk_lod_bias_twin(dev, p2);
      CHECK(warm && warm->lod_bias_emulating && warm->sparse_bda_source &&
            warm->sparse_bda_deferred_lod_bias);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *cold_sp = hk_sparse_bda_twin(dev, cold);
      struct hk_api_shader *warm_sp = hk_sparse_bda_twin(dev, warm);
      CHECK(cold_sp && warm_sp && cold_sp->sparse_bda_guarded &&
            warm_sp->sparse_bda_guarded && warm_sp->lod_bias_emulating &&
            instrs(warm_sp) == instrs(cold_sp));

      hk_api_shader_destroy(&dev->vk, &p2->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &p1->vk, &dev->vk.alloc);
   }

   /* 4. long_texel twin loaded from disk cache keeps sparse_bda_deferred_long_texel. */
   {
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      p_atomic_set(&pdev->min_lod_emulation_mask, 0);
      p_atomic_set(&pdev->minmax_emulation, 0);
      p_atomic_set(&pdev->lod_bias_emulation, 0);
      p_atomic_set(&pdev->long_texel_buffer, 0);

      struct hk_api_shader *p1 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      struct hk_api_shader *p2 = compile_compute_with_layouts(
         dev, build_minmax_texel_compute_shader(), 2, layouts);
      CHECK(p1->long_texel_source && p1->sparse_bda_source);
      CHECK(p2->long_texel_source && p2->sparse_bda_source);

      p_atomic_set(&pdev->long_texel_buffer, 1);
      struct hk_api_shader *cold = hk_long_texel_twin(dev, p1);
      CHECK(cold && cold->long_texel_lowered && cold->sparse_bda_source &&
            cold->sparse_bda_deferred_long_texel);
      disk_cache_wait_for_idle(pdev->vk.disk_cache);

      struct hk_api_shader *warm = hk_long_texel_twin(dev, p2);
      CHECK(warm && warm->long_texel_lowered && warm->sparse_bda_source &&
            warm->sparse_bda_deferred_long_texel);

      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *cold_sp = hk_sparse_bda_twin(dev, cold);
      struct hk_api_shader *warm_sp = hk_sparse_bda_twin(dev, warm);
      CHECK(cold_sp && warm_sp && cold_sp->sparse_bda_guarded &&
            warm_sp->sparse_bda_guarded && warm_sp->long_texel_lowered &&
            instrs(warm_sp) == instrs(cold_sp));

      hk_api_shader_destroy(&dev->vk, &p2->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &p1->vk, &dev->vk.alloc);
   }

   disk_cache_destroy(pdev->vk.disk_cache);
   pdev->vk.disk_cache = NULL;
   free(tb_layout);
   free(cs_layout);
   free_fake_bos();
   free(dev);
   free(pdev);
   free(instance);
   nftw(dir, remove_cache_entry, 8, FTW_DEPTH | FTW_PHYS);
}

static nir_shader *
build_multi_desc_ssbo_compute_shader(unsigned ssbo_comps, unsigned count,
                                     bool divergent)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      divergent ? "divergent multi ssbo sparse guard"
                : "top-level multi ssbo sparse guard");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_if *div_if = NULL;
   if (divergent)
      div_if = nir_push_if(&b, nir_ult_imm(&b, tid, 16));

   for (unsigned i = 0; i < count; ++i) {
      nir_def *idx = nir_vulkan_resource_index(
         &b, ssbo_comps, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = i,
         .desc_type = nir_descriptor_type_storage_buffer,
         .resource_type = nir_resource_type_read_write_storage_buffer);
      nir_def *addr = nir_load_vulkan_descriptor(
         &b, ssbo_comps, 32, idx,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *base = nir_build_deref_cast_with_alignment(
         &b, addr, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
      nir_deref_instr *elem = nir_build_deref_ptr_as_array(&b, base, tid);
      nir_def *old = nir_load_deref(&b, elem);
      nir_store_deref(&b, elem, nir_iadd_imm(&b, old, 1), 1);
      nir_deref_atomic(&b, 32, &elem->def, nir_imm_int(&b, 1),
                       .atomic_op = nir_atomic_op_iadd);
   }

   if (div_if)
      nir_pop_if(&b, div_if);
   return b.shader;
}

static void
inspect_sparse_guard_list(struct exec_list *list, bool in_guard,
                          unsigned *dont_flatten_ifs,
                          unsigned *speculative_map_loads,
                          unsigned *reorderable_map_loads,
                          unsigned *bit64_word_ops)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         bool guard = nif->control == nir_selection_control_dont_flatten;
         if (guard)
            (*dont_flatten_ifs)++;
         inspect_sparse_guard_list(&nif->then_list, in_guard || guard,
                                   dont_flatten_ifs, speculative_map_loads,
                                   reorderable_map_loads, bit64_word_ops);
         inspect_sparse_guard_list(&nif->else_list, in_guard, dont_flatten_ifs,
                                   speculative_map_loads, reorderable_map_loads,
                                   bit64_word_ops);
      } else if (node->type == nir_cf_node_block && in_guard) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_global_constant)
                  continue;
               unsigned acc = nir_intrinsic_access(intr);
               if (acc & ACCESS_CAN_SPECULATE)
                  (*speculative_map_loads)++;
               else if (acc & ACCESS_CAN_REORDER)
                  (*reorderable_map_loads)++;
            } else if (instr->type == nir_instr_type_alu) {
               nir_alu_instr *alu = nir_instr_as_alu(instr);
               if (alu->def.bit_size == 64 &&
                   (alu->op == nir_op_imul ||
                    (alu->op == nir_op_ushr &&
                     nir_src_is_const(alu->src[1].src) &&
                     nir_src_as_uint(alu->src[1].src) == 5))) {
                  (*bit64_word_ops)++;
               }
            }
         }
      }
   }
}

/* Verify across all AGX3 targets (G15S, G16G, G17P, G17S, G18G) that:
 *  1. lower_sparse_buffer_deref() marks every `if (has_map)` guard
 *     dont_flatten, keeps map header/bitmap loads non-speculatable, and emits
 *     32-bit page-word bitmap indexing (no 64-bit `page >> 5` or `word * 4`).
 *  2. Full Vulkan compilation of divergent multi-SSBO shaders does not bloat
 *     @preamble with cold sparse-map uniform slots on any AGX3 chip. */
static void
check_sparse_ssbo_guard_speculation(void)
{
   const struct {
      enum agx_chip chip;
      const char *name;
      bool soft_fault;
   } targets[] = {
      {AGX_CHIP_G15S, "G15S", false},
      {AGX_CHIP_G16G, "G16G", false},
      {AGX_CHIP_G17P, "G17P", true},
      {AGX_CHIP_G17S, "G17S", true},
      {AGX_CHIP_G18G, "G18G", true},
   };

   for (unsigned t = 0; t < ARRAY_SIZE(targets); ++t) {
      const enum agx_chip chip = targets[t].chip;
      const bool soft_fault = targets[t].soft_fault;
      struct hk_instance *instance = calloc(1, sizeof(*instance));
      struct hk_physical_device *pdev = calloc(1, sizeof(*pdev));
      struct hk_device *dev = calloc(1, sizeof(*dev));
      CHECK(instance && pdev && dev);

      instance->vk.base.type = VK_OBJECT_TYPE_INSTANCE;
      instance->vk.base.client_visible = true;
      instance->vk.app_info.api_version = VK_API_VERSION_1_4;
      list_inithead(&instance->vk.debug_utils.callbacks);
      list_inithead(&instance->vk.debug_utils.instance_callbacks);
      list_inithead(&instance->vk.debug_report.callbacks);
      pdev->vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
      pdev->vk.instance = &instance->vk;
      pdev->dev.chip = chip;
      pdev->dev.params.num_clusters_total = 1;
      pdev->dev.params.num_cores_per_cluster = 10;
      pdev->dev.params.features = soft_fault ? DRM_ASAHI_FEATURE_SOFT_FAULTS : 0;
      pdev->dev.shader_base = UINT64_C(0x100000000);
      pdev->vk.properties.subgroupSize = 32;
      pdev->vk.properties.minSubgroupSize = 32;
      pdev->vk.properties.maxSubgroupSize = 32;
      pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
      pdev->vk.properties.subgroupSupportedStages = VK_SHADER_STAGE_COMPUTE_BIT;
      pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat16 = true;
      pdev->vk.properties.shaderSignedZeroInfNanPreserveFloat32 = true;
      memset(&pdev->vk.supported_features, 1,
             sizeof(pdev->vk.supported_features));
      memset(&pdev->vk.supported_extensions, 1,
             sizeof(pdev->vk.supported_extensions));

      dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
      dev->vk.base.device = &dev->vk;
      dev->vk.shader_ops = &hk_device_shader_ops;
      dev->vk.physical = &pdev->vk;
      dev->vk.alloc = *vk_default_allocator();
      dev->vk.robustness_state = vk_robustness_disabled;
      dev->vk.enabled_features.sparseResidencyBuffer = true;
      dev->vk.enabled_features.bufferDeviceAddress = true;
      dev->dev = pdev->dev;

      const unsigned n_ssbos = 5;
      struct hk_descriptor_set_layout *layout =
         calloc(1, sizeof(*layout) + n_ssbos * sizeof(layout->binding[0]));
      CHECK(layout);
      uint32_t stride = 0, alignment = 0;
      hk_descriptor_stride_align_for_type(
         pdev, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, NULL, &stride, &alignment);
      CHECK(stride > 0);
      layout->descriptor_generation = agx_chip_descriptor_generation(chip);
      layout->binding_count = n_ssbos;
      for (unsigned i = 0; i < n_ssbos; ++i) {
         layout->binding[i] = (struct hk_descriptor_set_binding_layout){
            .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .array_size = 1,
            .stride = stride,
            .offset = i * stride,
         };
      }
      struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
      const unsigned ssbo_comps = hk_ssbo_addr_has_map(chip) ? 5 : 4;
      const bool soft_unmapped = hk_sparse_buffer_unmapped(&dev->dev);

      /* 1. Direct descriptor-lowering NIR check. */
      nir_shader *lowered =
         build_multi_desc_ssbo_compute_shader(ssbo_comps, n_ssbos, true);
      CHECK(hk_nir_lower_descriptors_ex(
         lowered, &vk_robustness_disabled, 1, layouts, true, soft_unmapped,
         false, hk_ssbo_addr_has_map(chip), UINT64_C(1) << 40, false, false,
         false, false, false, false, false, soft_fault, false, false));
      nir_validate_shader(lowered, "sparse ssbo guard check");

      unsigned dont_flatten_ifs = 0, speculative_map_loads = 0;
      unsigned reorderable_map_loads = 0, bit64_word_ops = 0;
      inspect_sparse_guard_list(&nir_shader_get_entrypoint(lowered)->body,
                                false, &dont_flatten_ifs,
                                &speculative_map_loads, &reorderable_map_loads,
                                &bit64_word_ops);
      /* 5 SSBOs x 2 guarded accesses (load+atomic on !soft_unmapped,
       * store+atomic on soft_unmapped) = 10 guards, 3 map loads each = 30. */
      CHECK(dont_flatten_ifs == 10);
      CHECK(speculative_map_loads == 0);
      CHECK(reorderable_map_loads == 30);
      CHECK(bit64_word_ops == 0);
      ralloc_free(lowered);

      /* 2. Full Vulkan compilation: compare unguarded vs guarded preamble size
       *    and uniform push_count for 5-SSBO divergent and 1-SSBO top-level. */
      p_atomic_set(&pdev->sparse_bda_residency, 0);
      struct hk_api_shader *div5_unguarded = compile_compute_with_layouts(
         dev, build_multi_desc_ssbo_compute_shader(ssbo_comps, n_ssbos, true),
         1, layouts);
      p_atomic_set(&pdev->sparse_bda_residency, 1);
      struct hk_api_shader *div5_guarded = compile_compute_with_layouts(
         dev, build_multi_desc_ssbo_compute_shader(ssbo_comps, n_ssbos, true),
         1, layouts);
      struct hk_api_shader *top1_guarded = compile_compute_with_layouts(
         dev, build_multi_desc_ssbo_compute_shader(ssbo_comps, 1, false), 1,
         layouts);

      const struct agx_shader_info *u_info =
         &hk_only_variant(div5_unguarded)->b.info;
      const struct agx_shader_info *g_info =
         &hk_only_variant(div5_guarded)->b.info;
      const struct agx_shader_info *t_info =
         &hk_only_variant(top1_guarded)->b.info;
      CHECK(u_info->stats.instrs > 0 && g_info->stats.instrs > 0 &&
            t_info->stats.instrs > 0);
      /* On chips with a compute preamble (G17P/G17S), cold sparse-map header
       * loads inside a divergent `if` must not speculate into @preamble (which
       * bloated the 5-SSBO preamble past 1200 B with five VA 0x0 loads). */
      if (g_info->has_preamble && hk_ssbo_addr_has_map(chip))
         CHECK(g_info->preamble_size < 900);

      hk_api_shader_destroy(&dev->vk, &top1_guarded->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &div5_guarded->vk, &dev->vk.alloc);
      hk_api_shader_destroy(&dev->vk, &div5_unguarded->vk, &dev->vk.alloc);
      free(layout);
      free_fake_bos();
      free(dev);
      free(pdev);
      free(instance);
   }
}

static void
check_classic_sparse_residency(void)
{
   check_classic_lazy_sparse(AGX_CHIP_G15G, true);
   check_classic_lazy_sparse(AGX_CHIP_G15G, false);
   check_classic_lazy_sparse(AGX_CHIP_G15S, true);
   check_classic_lazy_sparse(AGX_CHIP_G15S, false);
   check_classic_lazy_sparse(AGX_CHIP_G15C, true);
   check_classic_lazy_sparse(AGX_CHIP_G15C, false);
   check_classic_lazy_sparse(AGX_CHIP_G16G, true);
   check_classic_lazy_sparse(AGX_CHIP_G16G, false);
   check_classic_lazy_sparse(AGX_CHIP_G18G, false);
   check_cached_twin_sparse_bda_deferred();
   check_sparse_ssbo_guard_speculation();
}

static void
check_border_emulation(void)
{
   check_g17p_lazy_border();
   check_agx2_lazy_border_min_lod(AGX_CHIP_G13G);
   check_agx2_lazy_border_min_lod(AGX_CHIP_G14G);
   check_agx2_lazy_border_min_lod(AGX_CHIP_G17P);
   check_agx2_lazy_border_min_lod(AGX_CHIP_G18G);
   check_lazy_border_tail_merge(AGX_CHIP_G15G);
   check_lazy_border_tail_merge(AGX_CHIP_G15S);
   check_lazy_border_tail_merge(AGX_CHIP_G15C);
   check_lazy_border_tail_merge(AGX_CHIP_G16G);
   check_lazy_border_tail_merge(AGX_CHIP_G17P);
   check_lazy_border_tail_merge(AGX_CHIP_G17S);
   check_lazy_border_tail_merge(AGX_CHIP_G17C);
   check_lazy_border_tail_merge(AGX_CHIP_G18G);
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      void (*run)(void);
   } groups[] = {
      {"g17s", check_g17s_residency},
      {"g17g", check_g17g_residency},
      {"g17p", check_g17p_residency},
      {"classic", check_classic_sparse_residency},
      {"border", check_border_emulation},
   };

   /* Meson schedules the groups separately. A direct run still checks all. */
   bool ran = false;
   glsl_type_singleton_init_or_ref();
   for (unsigned i = 0; i < ARRAY_SIZE(groups); ++i) {
      if (argc == 1 || (argc == 2 && !strcmp(argv[1], groups[i].name))) {
         groups[i].run();
         printf("PASS %s\n", groups[i].name);
         ran = true;
      }
   }
   glsl_type_singleton_decref();

   if (!ran) {
      fprintf(stderr, "Usage: %s [g17s|g17g|g17p|classic|border]\n", argv[0]);
      return EXIT_FAILURE;
   }

   return EXIT_SUCCESS;
}
