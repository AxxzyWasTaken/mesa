/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify hk_shader_info::reads_external_memory through the real
 * hk_device_shader_ops.compile() (hk_compile_shaders()) path:
 *  - Pure fullscreen-quad, VBO/UBO/push-constant, and metadata-query-only
 *    (txs / imageSize / imageSamples) vertex shaders compile with
 *    reads_external_memory == false (both standalone and paired with a
 *    fragment shader, and across serialize/deserialize).
 *  - Vertex shaders reading an SSBO, BDA / global pointer, sampled image,
 *    storage image, uniform/storage texel buffer, image samples_identical,
 *    or ray query compile with reads_external_memory == true.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_device_memory.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include <ftw.h>
#include <unistd.h>
#include "util/blob.h"
#include "util/disk_cache.h"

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

static struct fake_code_bo fake_code_storage[1024];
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
   const unsigned idx = p_atomic_fetch_add(&fake_code_next, 1);
   CHECK(idx < ARRAY_SIZE(fake_code_storage));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_code_bo *slot = &fake_code_storage[idx];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   slot->va.addr =
      dev->shader_base + 0x100000 + (uint64_t)(idx + 1) * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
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

struct fixture {
   struct hk_instance *instance;
   struct hk_physical_device *pdev;
   struct hk_device *dev;
   char *cache_dir;
};

static int
remove_cache_entry(const char *path, const struct stat *st, int type,
                   struct FTW *ftw)
{
   return remove(path);
}

static void
fixture_init(struct fixture *f, enum agx_chip chip)
{
   f->instance = calloc(1, sizeof(*f->instance));
   f->pdev = calloc(1, sizeof(*f->pdev));
   f->dev = calloc(1, sizeof(*f->dev));
   CHECK(f->instance && f->pdev && f->dev);

   struct hk_instance *instance = f->instance;
   struct hk_physical_device *pdev = f->pdev;
   struct hk_device *dev = f->dev;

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
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->dev = pdev->dev;
   dev->gen1_native_rq = agx_chip_native_agx3(chip);
   dev->m5_native_as = agx_chip_g17_m5(chip);
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   char tmpl[] = "/tmp/hk-reads-ext-XXXXXX";
   CHECK(mkdtemp(tmpl) != NULL);
   f->cache_dir = strdup(tmpl);
   CHECK(f->cache_dir != NULL);
   setenv("MESA_SHADER_CACHE_DIR", f->cache_dir, 1);
   unsetenv("MESA_SHADER_CACHE_DISABLE");
   pdev->vk.disk_cache =
      disk_cache_create("hk_reads_ext", agx_chip_name(chip), 0);
   CHECK(pdev->vk.disk_cache != NULL);

   CHECK(util_queue_init(&dev->reopt.queue, "hk:reopt", 64, 1, 0, NULL));
   CHECK(util_queue_init(&dev->reopt.recover_queue, "hk:recover", 64, 1, 0,
                         NULL));
   mtx_init(&dev->reopt.pause_mtx, mtx_plain);
   cnd_init(&dev->reopt.pause_cnd);
   dev->reopt.max_jobs = HK_REOPT_MAX_PENDING_JOBS;
   dev->reopt.max_bytes = hk_reopt_max_pending_bytes(0);
   dev->reopt.initialized = true;
   dev->reopt.enabled = true;
}

static void
fixture_fini(struct fixture *f)
{
   struct hk_device *dev = f->dev;
   if (dev->reopt.initialized) {
      mtx_lock(&dev->reopt.pause_mtx);
      __atomic_store_n(&dev->reopt.stopping, 1, __ATOMIC_RELEASE);
      cnd_broadcast(&dev->reopt.pause_cnd);
      mtx_unlock(&dev->reopt.pause_mtx);
      dev->reopt.enabled = false;
      util_queue_finish(&dev->reopt.recover_queue);
      util_queue_finish(&dev->reopt.queue);
      hk_device_reopt_drain_pending(dev);
      util_queue_destroy(&dev->reopt.queue);
      util_queue_destroy(&dev->reopt.recover_queue);
      cnd_destroy(&dev->reopt.pause_cnd);
      mtx_destroy(&dev->reopt.pause_mtx);
      dev->reopt.initialized = false;
   }
   disk_cache_destroy(f->pdev->vk.disk_cache);
   if (f->cache_dir) {
      nftw(f->cache_dir, remove_cache_entry, 16, FTW_DEPTH | FTW_PHYS);
      free(f->cache_dir);
   }
   hk_destroy_internal_shaders(f->dev, &f->dev->prolog_epilog, true);
   free(f->dev);
   free(f->pdev);
   free(f->instance);
   free_fake_bos();
}

static struct hk_descriptor_set_layout *
make_layout(struct fixture *f, unsigned count, const VkDescriptorType *types)
{
   const size_t size = sizeof(struct hk_descriptor_set_layout) +
                       count * sizeof(struct hk_descriptor_set_binding_layout);
   struct hk_descriptor_set_layout *layout = calloc(1, size);
   CHECK(layout);
   layout->vk.base.type = VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT;
   layout->vk.ref_cnt = 1;
   layout->descriptor_generation =
      agx_chip_descriptor_generation(f->pdev->dev.chip);
   layout->binding_count = count;

   uint32_t offset = 0;
   for (unsigned i = 0; i < count; ++i) {
      uint32_t stride = 0, align = 0;
      hk_descriptor_stride_align_for_type(f->pdev, types[i], NULL, &stride,
                                          &align);
      CHECK(stride > 0);
      offset = align ? ALIGN_NPOT(offset, align) : offset;
      layout->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = types[i],
         .array_size = 1,
         .stride = stride,
         .offset = offset,
      };
      offset += stride;
   }
   return layout;
}

static void
emit_pos_out(nir_builder *b, nir_def *pos)
{
   nir_variable *out = nir_variable_create(b->shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   out->data.location = VARYING_SLOT_POS;
   nir_store_var(b, out, pos, 0xf);
   nir_shader_gather_info(b->shader, b->impl);
}

static nir_shader *
build_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fullscreen vs");
   b.shader->info.internal = false;
   nir_def *vid = nir_i2f32(&b, nir_load_vertex_id(&b));
   emit_pos_out(&b, nir_vec4(&b, vid, vid, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_vbo_ubo_push_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vbo ubo push vs");
   b.shader->info.internal = false;

   nir_variable *attr = nir_variable_create(b.shader, nir_var_shader_in,
                                            glsl_vec4_type(), "attr0");
   attr->data.location = VERT_ATTRIB_GENERIC0;
   nir_def *v = nir_load_var(&b, attr);

   const nir_address_format ubo_fmt =
      hk_ubo_addr_format(vk_robustness_disabled.uniform_buffers);
   const unsigned ubo_comps = nir_address_format_num_components(ubo_fmt);
   const unsigned ubo_bits = nir_address_format_bit_size(ubo_fmt);
   nir_def *idx = nir_vulkan_resource_index(
      &b, ubo_comps, ubo_bits, nir_imm_int(&b, 0),
      .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, ubo_comps, ubo_bits, idx,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *ubo_deref = nir_build_deref_cast(
      &b, desc, nir_var_mem_ubo, glsl_vec4_type(), 16);
   nir_def *u = nir_load_deref(&b, ubo_deref);

   nir_def *pc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                        .base = 0, .range = 16);
   emit_pos_out(&b, nir_fadd(&b, nir_fadd(&b, v, u), pc));
   return b.shader;
}

static nir_shader *
build_metadata_queries_only_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "metadata query only vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex2d");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txs = nir_tex_instr_create(b.shader, 2);
   txs->op = nir_texop_txs;
   txs->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txs->dest_type = nir_type_int32;
   txs->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   txs->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(&b, 0));
   nir_def_init(&txs->instr, &txs->def, 2, 32);
   nir_builder_instr_insert(&b, &txs->instr);

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "img2d");
   img->data.descriptor_set = 0;
   img->data.binding = 1;
   img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
   nir_deref_instr *img_deref = nir_build_deref_var(&b, img);
   nir_def *img_sz = nir_image_deref_size(
      &b, 2, 32, &img_deref->def, nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = false);

   nir_def *sum = nir_i2f32(&b, nir_iadd(&b, &txs->def, img_sz));
   emit_pos_out(&b, nir_vec4(&b, nir_channel(&b, sum, 0),
                             nir_channel(&b, sum, 1),
                             nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_ssbo_vs(enum agx_chip chip)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "ssbo vs");
   b.shader->info.internal = false;

   const nir_address_format ssbo_fmt = hk_buffer_addr_format(
      vk_robustness_disabled.storage_buffers, false, hk_ssbo_addr_has_map(chip),
      false);
   const unsigned comps = nir_address_format_num_components(ssbo_fmt);
   const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
   nir_def *idx = nir_vulkan_resource_index(
      &b, comps, bits, nir_imm_int(&b, 0),
      .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, comps, bits, idx,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *base = nir_build_deref_cast_with_alignment(
      &b, desc, nir_var_mem_ssbo, glsl_vec4_type(), 16, 16, 0);
   nir_deref_instr *elem =
      nir_build_deref_ptr_as_array(&b, base, nir_load_vertex_id(&b));
   emit_pos_out(&b, nir_load_deref(&b, elem));
   return b.shader;
}

enum bda_use {
   BDA_LOAD,
   BDA_COPY_FROM,
   BDA_STORE,
   BDA_ATOMIC,
   BDA_COPY_TO,
   BDA_USES,
};

static nir_shader *
build_bda_vs(enum bda_use use)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "bda vs");
   b.shader->info.internal = false;

   nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                         .base = 0, .range = 8);
   nir_def *off = nir_ishl_imm(&b, nir_u2u64(&b, nir_load_vertex_id(&b)), 4);
   nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
      &b, nir_iadd(&b, ptr, off), nir_var_mem_global, glsl_vec4_type(), 0, 16, 0);
   nir_variable *tmp =
      nir_local_variable_create(b.impl, glsl_vec4_type(), "tmp");
   nir_deref_instr *local = nir_build_deref_var(&b, tmp);

   switch (use) {
   case BDA_COPY_FROM:
      nir_copy_deref(&b, local, deref);
      emit_pos_out(&b, nir_load_deref(&b, local));
      return b.shader;
   case BDA_COPY_TO:
      nir_store_deref(&b, local, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
      nir_copy_deref(&b, deref, local);
      break;
   case BDA_STORE:
      nir_store_deref(&b, deref, nir_imm_vec4(&b, 0, 0, 0, 1), 0xf);
      break;
   case BDA_ATOMIC: {
      nir_deref_instr *counter = nir_build_deref_cast_with_alignment(
         &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
      nir_deref_atomic(&b, 32, &counter->def, nir_imm_int(&b, 1),
                       .atomic_op = nir_atomic_op_iadd);
      break;
   }
   default:
      break;
   }
   emit_pos_out(&b, nir_load_deref(&b, deref));
   return b.shader;
}

static nir_shader *
build_sampled_image_dim_vs(enum glsl_sampler_dim dim)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "sampled image dim vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(dim, false, false, GLSL_TYPE_FLOAT), "tex");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *vid = nir_i2f32(&b, nir_load_vertex_id(&b));
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   const unsigned coord_comps = dim == GLSL_SAMPLER_DIM_1D ? 1 :
                                dim == GLSL_SAMPLER_DIM_3D ? 3 : 2;
   nir_def *coord = coord_comps == 1 ? vid :
                    coord_comps == 2 ? nir_vec2(&b, vid, vid) :
                                       nir_vec3(&b, vid, vid, vid);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = dim;
   txl->coord_components = coord_comps;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   emit_pos_out(&b, &txl->def);
   return b.shader;
}

static nir_shader *
build_sampled_image_vs(void)
{
   return build_sampled_image_dim_vs(GLSL_SAMPLER_DIM_2D);
}

static nir_shader *
build_3d_plus_texel_buf_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "3d + texel buf vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_3D, false, false, GLSL_TYPE_FLOAT),
      "tex3d");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tbuf = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_FLOAT),
      "tbuf");
   tbuf->data.descriptor_set = 0;
   tbuf->data.binding = 1;

   nir_def *vid_i = nir_load_vertex_id(&b);
   nir_def *vid = nir_i2f32(&b, vid_i);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_3D;
   txl->coord_components = 3;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_vec3(&b, vid, vid, vid));
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_deref_instr *buf_deref = nir_build_deref_var(&b, tbuf);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type = nir_type_float32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &buf_deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, vid_i);
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   emit_pos_out(&b, nir_fadd(&b, &txl->def, &txf->def));
   return b.shader;
}

static nir_shader *
build_cs_image_store(struct fixture *f, enum glsl_sampler_dim dim,
                     bool do_img_store, bool also_ssbo, bool also_bda)
{
   const enum agx_chip chip = f->pdev->dev.chip;
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_COMPUTE,
                                           &vk_robustness_disabled);
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts, "cs store");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *val = nir_vec4(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)),
                           nir_u2f32(&b, nir_channel(&b, gid, 1)),
                           nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   if (do_img_store) {
      nir_variable *img = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(dim, false, GLSL_TYPE_FLOAT), "dst_img");
      img->data.descriptor_set = 0;
      img->data.binding = 0;
      img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
      nir_deref_instr *deref = nir_build_deref_var(&b, img);
      nir_def *coord = nir_vec4(&b, nir_channel(&b, gid, 0),
                                nir_channel(&b, gid, 1),
                                nir_channel(&b, gid, 2), nir_imm_int(&b, 0));
      nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0), val,
                            nir_imm_int(&b, 0), .image_dim = dim,
                            .src_type = nir_type_float32,
                            .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
   }
   if (also_ssbo) {
      const nir_address_format ssbo_fmt = hk_buffer_addr_format(
         vk_robustness_disabled.storage_buffers, false,
         hk_ssbo_addr_has_map(chip), false);
      const unsigned comps = nir_address_format_num_components(ssbo_fmt);
      const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
      nir_def *idx = nir_vulkan_resource_index(
         &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0,
         .binding = do_img_store ? 1 : 0,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, comps, bits, idx, .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
      nir_store_deref(&b, deref, nir_channel(&b, gid, 0), 0x1);
   }
   if (also_bda) {
      nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 0, .range = 8);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
      nir_store_deref(&b, deref, nir_channel(&b, gid, 0), 0x1);
   }
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_storage_image_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "storage image vs");
   b.shader->info.internal = false;

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT), "img");
   img->data.descriptor_set = 0;
   img->data.binding = 0;
   img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_deref_instr *deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *val = nir_image_deref_load(
      &b, 4, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_2D, .dest_type = nir_type_float32,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
   emit_pos_out(&b, val);
   return b.shader;
}

static nir_shader *
build_uniform_texel_buffer_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "uniform texel buffer vs");
   b.shader->info.internal = false;

   nir_variable *tbuf = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_FLOAT),
      "tbuf");
   tbuf->data.descriptor_set = 0;
   tbuf->data.binding = 0;

   nir_deref_instr *deref = nir_build_deref_var(&b, tbuf);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type = nir_type_float32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_load_vertex_id(&b));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   emit_pos_out(&b, &txf->def);
   return b.shader;
}

static nir_shader *
build_storage_texel_buffer_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "storage texel buffer vs");
   b.shader->info.internal = false;

   nir_variable *ibuf = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT), "ibuf");
   ibuf->data.descriptor_set = 0;
   ibuf->data.binding = 0;
   ibuf->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_deref_instr *deref = nir_build_deref_var(&b, ibuf);
   nir_def *coord = nir_vec4(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *val = nir_image_deref_load(
      &b, 4, 32, &deref->def, coord, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
      .image_dim = GLSL_SAMPLER_DIM_BUF, .dest_type = nir_type_float32,
      .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
   emit_pos_out(&b, val);
   return b.shader;
}

static nir_shader *
build_samples_identical_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "samples identical vs");
   b.shader->info.internal = false;

   nir_variable *img = nir_variable_create(
      b.shader, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_MS, false, GLSL_TYPE_FLOAT), "img_ms");
   img->data.descriptor_set = 0;
   img->data.binding = 0;
   img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;

   nir_deref_instr *deref = nir_build_deref_var(&b, img);
   nir_def *coord = nir_vec4(&b, nir_load_vertex_id(&b), nir_imm_int(&b, 0),
                             nir_imm_int(&b, 0), nir_imm_int(&b, 0));
   nir_def *eq = nir_image_deref_samples_identical(
      &b, 1, &deref->def, coord, .image_dim = GLSL_SAMPLER_DIM_MS);
   nir_def *f = nir_b2f32(&b, eq);
   emit_pos_out(&b, nir_vec4(&b, f, f, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_ray_query_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "ray query vs");
   b.shader->info.internal = false;

   nir_variable *query =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "rq");
   query->data.ray_query = true;
   b.shader->info.ray_queries = 1;
   nir_def *rq = &nir_build_deref_var(&b, query)->def;

   /* Pass AS address via push constant so only the ray query triggers
    * reads_external_memory (not a global load). */
   nir_def *as = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                        .base = 0, .range = 8);
   nir_rq_initialize(&b, rq, as, nir_imm_int(&b, 1), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 0),
                     nir_imm_vec3(&b, 0, 0, 1), nir_imm_float(&b, 10));
   nir_push_loop(&b);
   nir_break_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_pop_loop(&b, NULL);
   nir_def *hit = nir_i2f32(
      &b, nir_rq_load(&b, 1, 32, rq,
                      .ray_query_value = nir_ray_query_value_intersection_type,
                      .committed = true));
   emit_pos_out(&b, nir_vec4(&b, hit, hit, nir_imm_float(&b, 0.0f),
                             nir_imm_float(&b, 1.0f)));
   return b.shader;
}

static nir_shader *
build_simple_fs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "simple fs");
   b.shader->info.internal = false;
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f), 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_big_fs(struct fixture *f, bool read_ssbo, bool read_ubo, bool read_bda,
             uint32_t salt)
{
   const enum agx_chip chip = f->pdev->dev.chip;
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_FRAGMENT,
                                           &vk_robustness_disabled);
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts, "big fs");
   b.shader->info.internal = false;

   nir_def *pc = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0),
                                        .base = 0, .range = 8);
   nir_def *acc = nir_ixor(&b, nir_channel(&b, pc, 0), nir_imm_int(&b, salt));

   if (read_ssbo) {
      const nir_address_format ssbo_fmt = hk_buffer_addr_format(
         vk_robustness_disabled.storage_buffers, false,
         hk_ssbo_addr_has_map(chip), false);
      const unsigned comps = nir_address_format_num_components(ssbo_fmt);
      const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
      nir_def *idx = nir_vulkan_resource_index(
         &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, comps, bits, idx, .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
      acc = nir_iadd(&b, acc, nir_load_deref(&b, deref));
   }
   if (read_ubo) {
      const nir_address_format ubo_fmt =
         hk_ubo_addr_format(vk_robustness_disabled.uniform_buffers);
      const unsigned comps = nir_address_format_num_components(ubo_fmt);
      const unsigned bits = nir_address_format_bit_size(ubo_fmt);
      nir_def *idx = nir_vulkan_resource_index(
         &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_uniform_buffer);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, comps, bits, idx, .desc_type = nir_descriptor_type_uniform_buffer);
      nir_deref_instr *deref = nir_build_deref_cast(
         &b, desc, nir_var_mem_ubo, glsl_uint_type(), 4);
      acc = nir_iadd(&b, acc, nir_load_deref(&b, deref));
   }
   if (read_bda) {
      nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 8, .range = 8);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
      acc = nir_iadd(&b, acc, nir_load_deref(&b, deref));
   }

   /* Emit >256 non-collapsible ALU instructions to enter Tier-0 + Tier-1. */
   nir_def *y = nir_channel(&b, pc, 1);
   for (unsigned i = 0; i < 90; ++i) {
      acc = nir_ixor(&b, acc, nir_ushr_imm(&b, acc, 13));
      acc = nir_imul(&b, acc, nir_ior(&b, y, nir_imm_int(&b, (i * 2u) | 1u)));
      y = nir_iadd(&b, y, acc);
   }

   nir_def *cf = nir_u2f32(&b, acc);
   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, nir_vec4(&b, cf, cf, cf, nir_imm_float(&b, 1.0f)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_big_cs(struct fixture *f, bool write_bda, uint32_t salt)
{
   const enum agx_chip chip = f->pdev->dev.chip;
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_COMPUTE,
                                           &vk_robustness_disabled);
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, opts, "big cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 64;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *pc = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0),
                                        .base = 0, .range = 8);
   nir_def *acc = nir_ixor(&b, nir_channel(&b, pc, 0), nir_imm_int(&b, salt));
   nir_def *y = nir_channel(&b, pc, 1);
   for (unsigned i = 0; i < 90; ++i) {
      acc = nir_ixor(&b, acc, nir_ushr_imm(&b, acc, 13));
      acc = nir_imul(&b, acc, nir_ior(&b, y, nir_imm_int(&b, (i * 2u) | 1u)));
      y = nir_iadd(&b, y, acc);
   }

   if (write_bda) {
      nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 8, .range = 8);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
      nir_store_deref(&b, deref, acc, 0x1);
   } else {
      const nir_address_format ssbo_fmt = hk_buffer_addr_format(
         vk_robustness_disabled.storage_buffers, false,
         hk_ssbo_addr_has_map(chip), false);
      const unsigned comps = nir_address_format_num_components(ssbo_fmt);
      const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
      nir_def *idx = nir_vulkan_resource_index(
         &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
         .desc_type = nir_descriptor_type_storage_buffer);
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, comps, bits, idx, .desc_type = nir_descriptor_type_storage_buffer);
      nir_deref_instr *deref = nir_build_deref_cast_with_alignment(
         &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
      nir_store_deref(&b, deref, acc, 0x1);
   }

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_api_shader *
compile_fs_via_ops(struct fixture *f, nir_shader *nir,
                   struct hk_descriptor_set_layout *layout)
{
   hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered);
   struct vk_descriptor_set_layout *layouts[1] = {
      layout ? &layout->vk : NULL,
   };
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_FRAGMENT,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &f->dev->vk, 1, &info, NULL, &f->dev->vk.enabled_features,
      &f->dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
compile_vs_via_ops(struct fixture *f, nir_shader *nir,
                   struct hk_descriptor_set_layout *layout)
{
   hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered);
   struct vk_descriptor_set_layout *layouts[1] = {
      layout ? &layout->vk : NULL,
   };
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_VERTEX,
      .nir = nir,
      .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &f->dev->vk, 1, &info, NULL, &f->dev->vk.enabled_features,
      &f->dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static struct hk_api_shader *
compile_cs_via_ops(struct fixture *f, nir_shader *nir,
                   struct hk_descriptor_set_layout *layout)
{
   hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered);
   struct vk_descriptor_set_layout *layouts[1] = {
      layout ? &layout->vk : NULL,
   };
   struct vk_shader_compile_info info = {
      .stage = MESA_SHADER_COMPUTE,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &f->dev->vk, 1, &info, NULL, &f->dev->vk.enabled_features,
      &f->dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
}

static nir_shader *
build_sampled_fs(struct fixture *f, bool read_bda, bool write_bda,
                 uint32_t salt)
{
   const nir_shader_compiler_options *opts =
      hk_device_shader_ops.get_nir_options(&f->pdev->vk, MESA_SHADER_FRAGMENT,
                                           &vk_robustness_disabled);
   nir_builder b =
      nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT, opts, "sampled fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_def *uv = nir_load_push_constant(&b, 2, 32, nir_imm_int(&b, 0),
                                        .base = 0, .range = 8);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *sample = nir_tex_instr_create(b.shader, 3);
   sample->op = nir_texop_tex;
   sample->sampler_dim = GLSL_SAMPLER_DIM_2D;
   sample->coord_components = 2;
   sample->dest_type = nir_type_float32;
   sample->src[0] =
      nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   sample->src[1] =
      nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   sample->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&sample->instr, &sample->def, 4, 32);
   nir_builder_instr_insert(&b, &sample->instr);

   nir_def *color =
      nir_fadd(&b, &sample->def, nir_imm_vec4(&b, (float)salt, 0.0f, 0.0f, 0.0f));
   if (read_bda || write_bda) {
      nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                            .base = 8, .range = 8);
      nir_deref_instr *g = nir_build_deref_cast_with_alignment(
         &b, ptr, nir_var_mem_global, glsl_vec4_type(), 0, 16, 0);
      if (write_bda)
         nir_store_deref(&b, g, color, 0xf);
      if (read_bda)
         color = nir_fadd(&b, color, nir_load_deref(&b, g));
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "color0");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, color, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
init_minimal_cmd(struct fixture *f, struct hk_cmd_pool *pool,
                 struct hk_cmd_buffer *cmd)
{
   memset(pool, 0, sizeof(*pool));
   memset(cmd, 0, sizeof(*cmd));
   pool->vk.base.device = &f->dev->vk;
   pool->vk.alloc = f->dev->vk.alloc;
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&pool->free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&pool->free_spans[t][b]);
   }
   list_inithead(&pool->free_ioto_spans);
   list_inithead(&pool->free_vdm_spans);
   list_inithead(&pool->free_cs);

   cmd->vk.base.device = &f->dev->vk;
   cmd->vk.pool = &pool->vk;
   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;
   list_inithead(&cmd->uploader.main.bos);
   list_inithead(&cmd->uploader.usc.bos);
   list_inithead(&cmd->uploader.root.bos);
   list_inithead(&cmd->vdm_allocations);
   list_inithead(&cmd->control_streams);
}

static struct hk_api_shader *
round_trip(struct fixture *f, struct hk_api_shader *shader)
{
   struct blob blob;
   blob_init(&blob);
   CHECK(shader->vk.ops->serialize(&f->dev->vk, &shader->vk, &blob));
   CHECK(!blob.out_of_memory);

   struct blob_reader reader;
   blob_reader_init(&reader, blob.data, blob.size);
   struct vk_shader *deser = NULL;
   VkResult res = hk_device_shader_ops.deserialize(
      &f->dev->vk, &reader, hk_shader_binary_version(f->pdev->dev.chip),
      &f->dev->vk.alloc, &deser);
   blob_finish(&blob);
   CHECK(res == VK_SUCCESS && deser != NULL);
   return container_of(deser, struct hk_api_shader, vk);
}

static void
check_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip);

   /* 1. Pure fullscreen VS (no descriptors) -> reads_external_memory == false
    *    and reads_ubo == false. */
   {
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_fullscreen_vs(), NULL);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 1b. Push-constant-only VS -> reads_external_memory == false and
    *     reads_ubo == false (push constants do not need UNIFORM_READ). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "push const vs");
      b.shader->info.internal = false;
      nir_def *pc = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                           .base = 0, .range = 16);
      emit_pos_out(&b, pc);
      struct hk_api_shader *vs = compile_vs_via_ops(&f, b.shader, NULL);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 2. VBO + UBO + push-constant VS -> reads_external_memory == false,
    *    reads_ubo == true, both standalone and after serialize/deserialize
    *    round-trip, and when compiled in a 2-stage graphics pipeline with a
    *    fragment shader. */
   {
      const VkDescriptorType ubo_types[] = {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
      struct hk_descriptor_set_layout *ubo_layout =
         make_layout(&f, 1, ubo_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_vbo_ubo_push_vs(), ubo_layout);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);

      struct hk_api_shader *copy = round_trip(&f, vs);
      CHECK(vs->cover_no_physical_writes && copy->cover_no_physical_writes);
      CHECK(!copy->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(copy->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);

      /* Complete 2-stage pipeline (VS + FS) through preprocess_nir() +
       * hk_compile_shaders(). */
      nir_shader *pipe_vs_nir = build_vbo_ubo_push_vs();
      nir_shader *pipe_fs_nir = build_simple_fs();
      hk_device_shader_ops.preprocess_nir(&f.pdev->vk, pipe_vs_nir,
                                          &vk_robustness_disabled);
      hk_device_shader_ops.preprocess_nir(&f.pdev->vk, pipe_fs_nir,
                                          &vk_robustness_disabled);
      CHECK(pipe_vs_nir->info.io_lowered);
      struct vk_descriptor_set_layout *layouts[1] = {&ubo_layout->vk};
      struct vk_shader_compile_info infos[2] = {
         {
            .stage = MESA_SHADER_VERTEX,
            .nir = pipe_vs_nir,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
         {
            .stage = MESA_SHADER_FRAGMENT,
            .nir = pipe_fs_nir,
            .next_stage_mask = 0,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 1,
            .set_layouts = layouts,
         },
      };
      struct vk_shader *vk_shaders[2] = {NULL, NULL};
      VkResult res = hk_device_shader_ops.compile(
         &f.dev->vk, 2, infos, NULL, &f.dev->vk.enabled_features,
         &f.dev->vk.alloc, vk_shaders);
      CHECK(res == VK_SUCCESS && vk_shaders[0] && vk_shaders[1]);
      struct hk_api_shader *pipe_vs =
         container_of(vk_shaders[0], struct hk_api_shader, vk);
      struct hk_api_shader *pipe_fs =
         container_of(vk_shaders[1], struct hk_api_shader, vk);
      CHECK(!pipe_vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(pipe_vs->variants[HK_VS_VARIANT_HW].info.reads_ubo);
      CHECK(!hk_only_variant(pipe_fs)->info.reads_external_memory);
      CHECK(!hk_only_variant(pipe_fs)->info.reads_ubo);
      hk_api_shader_destroy(&f.dev->vk, &pipe_vs->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &pipe_fs->vk, &f.dev->vk.alloc);
      free(ubo_layout);
   }

   /* 3. Metadata-only queries (2D txs + 2D imageSize):
    *    hk_shader_reads_external_memory() returns false on pre-lowered NIR,
    *    while post-lowering reads_images stays conservative on bindless_image_agx. */
   {
      nir_shader *meta_nir = build_metadata_queries_only_vs();
      CHECK(!hk_shader_reads_external_memory(meta_nir));
      const VkDescriptorType meta_types[] = {
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      };
      struct hk_descriptor_set_layout *meta_layout =
         make_layout(&f, 2, meta_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, meta_nir, meta_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory ==
            vs->variants[HK_VS_VARIANT_HW].info.reads_images);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(meta_layout);
   }

   /* 4. SSBO read VS -> true (and survives serialize/deserialize). */
   {
      const VkDescriptorType ssbo_types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
      struct hk_descriptor_set_layout *ssbo_layout =
         make_layout(&f, 1, ssbo_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_ssbo_vs(chip), ssbo_layout);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_images_only);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_images);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_img_dims == 0);

      struct hk_api_shader *copy = round_trip(&f, vs);
      CHECK(copy->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!copy->variants[HK_VS_VARIANT_HW].info.reads_external_images_only);
      hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(ssbo_layout);
   }

   /* 5. Only writes through a physical pointer disqualify addressable slabs,
    * including those of a cached shader. */
   for (enum bda_use use = 0; use < BDA_USES; ++use) {
      const bool writes = use >= BDA_STORE;
      struct hk_api_shader *vs = compile_vs_via_ops(&f, build_bda_vs(use), NULL);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_images_only);
      struct hk_api_shader *copy = round_trip(&f, vs);
      CHECK(vs->cover_no_physical_writes == !writes);
      CHECK(copy->cover_no_physical_writes == !writes);
      CHECK(!copy->variants[HK_VS_VARIANT_HW].info.reads_external_images_only);
      hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 6. Sampled 2D/3D/1D image VS -> reads_external_images_only == true and
    *    exact reads_img_dims, preserved across serialize/deserialize. */
   {
      const struct {
         enum glsl_sampler_dim dim;
         uint8_t expect_bit;
      } dims[] = {
         {GLSL_SAMPLER_DIM_2D, HK_IMG_DIM_2D},
         {GLSL_SAMPLER_DIM_3D, HK_IMG_DIM_3D},
         {GLSL_SAMPLER_DIM_1D, HK_IMG_DIM_1D},
      };
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);
      for (unsigned i = 0; i < ARRAY_SIZE(dims); ++i) {
         struct hk_api_shader *vs = compile_vs_via_ops(
            &f, build_sampled_image_dim_vs(dims[i].dim), tex_layout);
         const struct hk_shader_info *si = &vs->variants[HK_VS_VARIANT_HW].info;
         CHECK(si->reads_external_memory);
         CHECK(si->reads_images);
         CHECK(si->reads_external_images_only);
         CHECK(!si->reads_texel_buffers);
         CHECK(si->reads_img_dims == dims[i].expect_bit);
         struct hk_api_shader *copy = round_trip(&f, vs);
         const struct hk_shader_info *ci = &copy->variants[HK_VS_VARIANT_HW].info;
         CHECK(ci->reads_images && ci->reads_external_images_only);
         CHECK(ci->reads_img_dims == dims[i].expect_bit);
         hk_api_shader_destroy(&f.dev->vk, &copy->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      }
      free(tex_layout);
   }

   /* 7. Storage 2D image load VS -> pure image read with exact 2D dim. */
   {
      const VkDescriptorType img_types[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
      struct hk_descriptor_set_layout *img_layout =
         make_layout(&f, 1, img_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_storage_image_vs(), img_layout);
      const struct hk_shader_info *si = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(si->reads_external_memory);
      CHECK(si->reads_images);
      CHECK(si->reads_external_images_only);
      CHECK(si->reads_img_dims == HK_IMG_DIM_2D);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(img_layout);
   }

   /* 8. Uniform texel buffer VS -> buffer read, NOT VkImage (reads_images=false). */
   {
      const VkDescriptorType tbuf_types[] = {
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      };
      struct hk_descriptor_set_layout *tbuf_layout =
         make_layout(&f, 1, tbuf_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_uniform_texel_buffer_vs(), tbuf_layout);
      const struct hk_shader_info *si = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(si->reads_external_memory);
      CHECK(si->reads_texel_buffers);
      CHECK(!si->reads_images);
      CHECK(si->reads_img_dims == 0);
      CHECK(!si->reads_external_images_only);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(tbuf_layout);
   }

   /* 9. Storage texel buffer VS -> buffer read, NOT VkImage. */
   {
      const VkDescriptorType ibuf_types[] = {
         VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      };
      struct hk_descriptor_set_layout *ibuf_layout =
         make_layout(&f, 1, ibuf_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_storage_texel_buffer_vs(), ibuf_layout);
      const struct hk_shader_info *si = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(si->reads_external_memory);
      CHECK(si->reads_texel_buffers);
      CHECK(!si->reads_images);
      CHECK(si->reads_img_dims == 0);
      CHECK(!si->reads_external_images_only);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(ibuf_layout);
   }

   /* 9b. 3D sampled image + uniform texel buffer VS -> reads_images=true with
    *     strictly HK_IMG_DIM_3D (texel buffer must not pollute 2D), while
    *     reads_external_images_only=false because of the texel buffer. */
   {
      const VkDescriptorType mixed_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      };
      struct hk_descriptor_set_layout *mixed_layout =
         make_layout(&f, 2, mixed_types);
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_3d_plus_texel_buf_vs(), mixed_layout);
      const struct hk_shader_info *si = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(si->reads_external_memory);
      CHECK(si->reads_images);
      CHECK(si->reads_texel_buffers);
      CHECK(si->reads_img_dims == HK_IMG_DIM_3D);
      CHECK(!si->reads_external_images_only);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(mixed_layout);
   }

   /* 10. image_deref_samples_identical VS -> true (not misclassified as
    *     *_samples metadata query). */
   {
      nir_shader *si_nir = build_samples_identical_vs();
      CHECK(hk_shader_reads_external_memory(si_nir));
      ralloc_free(si_nir);
   }

   /* 11. Ray-query VS -> true, NOT pure-image. */
   {
      struct hk_api_shader *vs =
         compile_vs_via_ops(&f, build_ray_query_vs(), NULL);
      CHECK(vs->variants[HK_VS_VARIANT_HW].info.reads_external_memory);
      CHECK(!vs->variants[HK_VS_VARIANT_HW].info.reads_external_images_only);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 11b. Compute pure-optimal-image write classification & writes_img_dims
    *      (2D/3D positive + mixed SSBO/BDA/texel-buffer/pure-SSBO negative),
    *      including shader binary serialize/deserialize round-trip. */
   {
      const VkDescriptorType img_only[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
      const VkDescriptorType img_ssbo[] = {
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      };
      const VkDescriptorType tbuf_only[] = {
         VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER,
      };
      const VkDescriptorType ssbo_only[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
      struct hk_descriptor_set_layout *l_img = make_layout(&f, 1, img_only);
      struct hk_descriptor_set_layout *l_img_ssbo = make_layout(&f, 2, img_ssbo);
      struct hk_descriptor_set_layout *l_tbuf = make_layout(&f, 1, tbuf_only);
      struct hk_descriptor_set_layout *l_ssbo = make_layout(&f, 1, ssbo_only);

      /* Pure 2D imageStore CS -> writes_optimal_images_only == true, 2D. */
      struct hk_api_shader *cs2d = compile_cs_via_ops(
         &f, build_cs_image_store(&f, GLSL_SAMPLER_DIM_2D, true, false, false),
         l_img);
      const struct hk_shader_info *i2d = &hk_only_variant(cs2d)->info;
      CHECK(i2d->writes_external_memory && i2d->writes_images);
      CHECK(i2d->writes_optimal_images_only);
      CHECK(i2d->writes_img_dims == HK_IMG_DIM_2D);
      struct hk_api_shader *cs2d_rt = round_trip(&f, cs2d);
      CHECK(hk_only_variant(cs2d_rt)->info.writes_optimal_images_only);
      CHECK(hk_only_variant(cs2d_rt)->info.writes_img_dims == HK_IMG_DIM_2D);
      hk_api_shader_destroy(&f.dev->vk, &cs2d_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &cs2d->vk, &f.dev->vk.alloc);

      /* Pure 3D imageStore CS -> writes_optimal_images_only == true, 3D. */
      struct hk_api_shader *cs3d = compile_cs_via_ops(
         &f, build_cs_image_store(&f, GLSL_SAMPLER_DIM_3D, true, false, false),
         l_img);
      CHECK(hk_only_variant(cs3d)->info.writes_optimal_images_only);
      CHECK(hk_only_variant(cs3d)->info.writes_img_dims == HK_IMG_DIM_3D);
      hk_api_shader_destroy(&f.dev->vk, &cs3d->vk, &f.dev->vk.alloc);

      /* Mixed 2D imageStore + SSBO store CS -> false. */
      struct hk_api_shader *cs_mix_ssbo = compile_cs_via_ops(
         &f, build_cs_image_store(&f, GLSL_SAMPLER_DIM_2D, true, true, false),
         l_img_ssbo);
      CHECK(hk_only_variant(cs_mix_ssbo)->info.writes_external_memory);
      CHECK(hk_only_variant(cs_mix_ssbo)->info.writes_images);
      CHECK(hk_only_variant(cs_mix_ssbo)->info.writes_img_dims == HK_IMG_DIM_2D);
      CHECK(!hk_only_variant(cs_mix_ssbo)->info.writes_optimal_images_only);
      hk_api_shader_destroy(&f.dev->vk, &cs_mix_ssbo->vk, &f.dev->vk.alloc);

      /* Mixed 2D imageStore + BDA global store CS -> false. */
      struct hk_api_shader *cs_mix_bda = compile_cs_via_ops(
         &f, build_cs_image_store(&f, GLSL_SAMPLER_DIM_2D, true, false, true),
         l_img);
      CHECK(!hk_only_variant(cs_mix_bda)->info.writes_optimal_images_only);
      hk_api_shader_destroy(&f.dev->vk, &cs_mix_bda->vk, &f.dev->vk.alloc);

      /* Storage texel buffer imageStore CS -> false, writes_img_dims == 0. */
      struct hk_api_shader *cs_tbuf = compile_cs_via_ops(
         &f, build_cs_image_store(&f, GLSL_SAMPLER_DIM_BUF, true, false, false),
         l_tbuf);
      CHECK(hk_only_variant(cs_tbuf)->info.writes_texel_buffers);
      CHECK(hk_only_variant(cs_tbuf)->info.writes_img_dims == 0);
      CHECK(!hk_only_variant(cs_tbuf)->info.writes_optimal_images_only);
      hk_api_shader_destroy(&f.dev->vk, &cs_tbuf->vk, &f.dev->vk.alloc);

      /* Pure SSBO store CS -> false. */
      struct hk_api_shader *cs_ssbo = compile_cs_via_ops(
         &f, build_cs_image_store(&f, GLSL_SAMPLER_DIM_2D, false, true, false),
         l_ssbo);
      CHECK(hk_only_variant(cs_ssbo)->info.writes_external_memory);
      CHECK(!hk_only_variant(cs_ssbo)->info.writes_images);
      CHECK(!hk_only_variant(cs_ssbo)->info.writes_optimal_images_only);
      hk_api_shader_destroy(&f.dev->vk, &cs_ssbo->vk, &f.dev->vk.alloc);

      free(l_img);
      free(l_img_ssbo);
      free(l_tbuf);
      free(l_ssbo);
   }

   /* 11c. Per-shader img_read_sets_mask / img_write_sets_mask: exact set bits
    *      across multiple descriptor sets, ignoring texel buffers and unused
    *      sets, preserved across serialize/deserialize, and fail-closed on
    *      use_lowered_image_to_global. */
   {
      const VkDescriptorType tex_tbuf_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      };
      const VkDescriptorType img_types[] = {
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *l0 = make_layout(&f, 2, tex_tbuf_types);
      struct hk_descriptor_set_layout *l1 = make_layout(&f, 2, img_types);
      struct vk_descriptor_set_layout *layouts2[2] = {&l0->vk, &l1->vk};

      /* CS writing Set 1 storage image only (no image reads in Set 0). */
      {
         const nir_shader_compiler_options *opts =
            hk_device_shader_ops.get_nir_options(
               &f.pdev->vk, MESA_SHADER_COMPUTE, &vk_robustness_disabled);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs set1 write only");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 8;
         b.shader->info.workgroup_size[1] = 8;
         b.shader->info.workgroup_size[2] = 1;

         nir_variable *img = nir_variable_create(
            b.shader, nir_var_image,
            glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT),
            "dst_set1");
         img->data.descriptor_set = 1;
         img->data.binding = 0;
         img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
         nir_deref_instr *deref = nir_build_deref_var(&b, img);
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *coord = nir_vec4(&b, nir_channel(&b, gid, 0),
                                   nir_channel(&b, gid, 1),
                                   nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_image_deref_store(&b, &deref->def, coord, nir_imm_int(&b, 0),
                               nir_imm_vec4(&b, 1.0f, 0.0f, 0.0f, 1.0f),
                               nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .src_type = nir_type_float32,
                               .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
         nir_shader_gather_info(b.shader, b.impl);

         hk_device_shader_ops.preprocess_nir(&f.pdev->vk, b.shader,
                                             &vk_robustness_disabled);
         struct vk_shader_compile_info info = {
            .stage = MESA_SHADER_COMPUTE,
            .nir = b.shader,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 2,
            .set_layouts = layouts2,
         };
         struct vk_shader *vk_cs = NULL;
         CHECK(hk_device_shader_ops.compile(
                  &f.dev->vk, 1, &info, NULL, &f.dev->vk.enabled_features,
                  &f.dev->vk.alloc, &vk_cs) == VK_SUCCESS &&
               vk_cs != NULL);
         struct hk_api_shader *cs =
            container_of(vk_cs, struct hk_api_shader, vk);
         const struct hk_shader_info *si = &hk_only_variant(cs)->info;
         CHECK(si->img_read_sets_mask == BITFIELD_BIT(1));
         CHECK(si->img_write_sets_mask == BITFIELD_BIT(1));
         struct hk_api_shader *rt = round_trip(&f, cs);
         CHECK(hk_only_variant(rt)->info.img_read_sets_mask == BITFIELD_BIT(1));
         CHECK(hk_only_variant(rt)->info.img_write_sets_mask == BITFIELD_BIT(1));
         hk_api_shader_destroy(&f.dev->vk, &rt->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &cs->vk, &f.dev->vk.alloc);
      }

      /* CS sampling Set 0 tex + writing Set 1 storage image: read mask has
       * bits 0|1, write mask has ONLY bit 1 (Set 0 UAB cannot poison wb!). */
      {
         const nir_shader_compiler_options *opts =
            hk_device_shader_ops.get_nir_options(
               &f.pdev->vk, MESA_SHADER_COMPUTE, &vk_robustness_disabled);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs read0 write1");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 8;
         b.shader->info.workgroup_size[1] = 8;
         b.shader->info.workgroup_size[2] = 1;

         nir_variable *tex = nir_variable_create(
            b.shader, nir_var_uniform,
            glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false,
                              GLSL_TYPE_FLOAT),
            "src_set0");
         tex->data.descriptor_set = 0;
         tex->data.binding = 0;
         nir_deref_instr *td = nir_build_deref_var(&b, tex);
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
         txl->op = nir_texop_txl;
         txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
         txl->coord_components = 2;
         txl->dest_type = nir_type_float32;
         txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &td->def);
         txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &td->def);
         txl->src[2] = nir_tex_src_for_ssa(
            nir_tex_src_coord,
            nir_vec2(&b, nir_u2f32(&b, nir_channel(&b, gid, 0)),
                     nir_u2f32(&b, nir_channel(&b, gid, 1))));
         txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         nir_def_init(&txl->instr, &txl->def, 4, 32);
         nir_builder_instr_insert(&b, &txl->instr);

         nir_variable *img = nir_variable_create(
            b.shader, nir_var_image,
            glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_FLOAT),
            "dst_set1");
         img->data.descriptor_set = 1;
         img->data.binding = 0;
         img->data.image.format = PIPE_FORMAT_R32G32B32A32_FLOAT;
         nir_deref_instr *id = nir_build_deref_var(&b, img);
         nir_def *coord = nir_vec4(&b, nir_channel(&b, gid, 0),
                                   nir_channel(&b, gid, 1),
                                   nir_imm_int(&b, 0), nir_imm_int(&b, 0));
         nir_image_deref_store(&b, &id->def, coord, nir_imm_int(&b, 0),
                               &txl->def, nir_imm_int(&b, 0),
                               .image_dim = GLSL_SAMPLER_DIM_2D,
                               .src_type = nir_type_float32,
                               .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
         nir_shader_gather_info(b.shader, b.impl);

         hk_device_shader_ops.preprocess_nir(&f.pdev->vk, b.shader,
                                             &vk_robustness_disabled);
         struct vk_shader_compile_info info = {
            .stage = MESA_SHADER_COMPUTE,
            .nir = b.shader,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 2,
            .set_layouts = layouts2,
         };
         struct vk_shader *vk_cs = NULL;
         CHECK(hk_device_shader_ops.compile(
                  &f.dev->vk, 1, &info, NULL, &f.dev->vk.enabled_features,
                  &f.dev->vk.alloc, &vk_cs) == VK_SUCCESS &&
               vk_cs != NULL);
         struct hk_api_shader *cs =
            container_of(vk_cs, struct hk_api_shader, vk);
         const struct hk_shader_info *si = &hk_only_variant(cs)->info;
         CHECK(si->img_read_sets_mask == (BITFIELD_BIT(0) | BITFIELD_BIT(1)));
         CHECK(si->img_write_sets_mask == BITFIELD_BIT(1));
         hk_api_shader_destroy(&f.dev->vk, &cs->vk, &f.dev->vk.alloc);
      }

      /* VS reading Set 0 texel buffer + Set 1 2D image -> img_read_sets_mask
       * is strictly BIT(1) (texel buffer in Set 0 does not pollute set mask). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "vs tbuf0 img1");
         b.shader->info.internal = false;
         nir_variable *tbuf = nir_variable_create(
            b.shader, nir_var_uniform,
            glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false,
                              GLSL_TYPE_FLOAT),
            "tbuf0");
         tbuf->data.descriptor_set = 0;
         tbuf->data.binding = 1;
         nir_variable *tex = nir_variable_create(
            b.shader, nir_var_uniform,
            glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false,
                              GLSL_TYPE_FLOAT),
            "tex1");
         tex->data.descriptor_set = 1;
         tex->data.binding = 1;

         nir_def *vid = nir_load_vertex_id(&b);
         nir_deref_instr *bd = nir_build_deref_var(&b, tbuf);
         nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
         txf->op = nir_texop_txf;
         txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
         txf->coord_components = 1;
         txf->dest_type = nir_type_float32;
         txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &bd->def);
         txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, vid);
         nir_def_init(&txf->instr, &txf->def, 4, 32);
         nir_builder_instr_insert(&b, &txf->instr);

         nir_deref_instr *td = nir_build_deref_var(&b, tex);
         nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
         txl->op = nir_texop_txl;
         txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
         txl->coord_components = 2;
         txl->dest_type = nir_type_float32;
         txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &td->def);
         txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &td->def);
         txl->src[2] = nir_tex_src_for_ssa(
            nir_tex_src_coord,
            nir_vec2(&b, nir_u2f32(&b, vid), nir_imm_float(&b, 0.0f)));
         txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
         nir_def_init(&txl->instr, &txl->def, 4, 32);
         nir_builder_instr_insert(&b, &txl->instr);

         emit_pos_out(&b, nir_fadd(&b, &txf->def, &txl->def));

         hk_device_shader_ops.preprocess_nir(&f.pdev->vk, b.shader,
                                             &vk_robustness_disabled);
         struct vk_shader_compile_info info = {
            .stage = MESA_SHADER_VERTEX,
            .nir = b.shader,
            .next_stage_mask = VK_SHADER_STAGE_FRAGMENT_BIT,
            .robustness = &vk_robustness_disabled,
            .set_layout_count = 2,
            .set_layouts = layouts2,
         };
         struct vk_shader *vk_vs = NULL;
         CHECK(hk_device_shader_ops.compile(
                  &f.dev->vk, 1, &info, NULL, &f.dev->vk.enabled_features,
                  &f.dev->vk.alloc, &vk_vs) == VK_SUCCESS &&
               vk_vs != NULL);
         struct hk_api_shader *vs =
            container_of(vk_vs, struct hk_api_shader, vk);
         const struct hk_shader_info *si = &vs->variants[HK_VS_VARIANT_HW].info;
         CHECK(si->img_read_sets_mask == BITFIELD_BIT(1));
         CHECK(si->img_write_sets_mask == 0);
         struct hk_api_shader *rt = round_trip(&f, vs);
         CHECK(rt->variants[HK_VS_VARIANT_HW].info.img_read_sets_mask ==
               BITFIELD_BIT(1));
         CHECK(rt->variants[HK_VS_VARIANT_HW].info.img_write_sets_mask == 0);
         hk_api_shader_destroy(&f.dev->vk, &rt->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      }

      /* Negative: use_lowered_image_to_global fails closed to all sets. */
      {
         nir_shader *n = build_storage_image_vs();
         n->info.use_lowered_image_to_global = true;
         CHECK(hk_shader_img_read_sets_mask(n) ==
               (uint16_t)BITFIELD_MASK(HK_MAX_SETS));
         CHECK(hk_shader_img_write_sets_mask(n) ==
               (uint16_t)BITFIELD_MASK(HK_MAX_SETS));
         ralloc_free(n);
      }

      free(l0);
      free(l1);
   }

   /* 12. Tier-1 background reopt, serialized recovery, and disk-cache reload
    *     preserve reads_external_memory, reads_ubo, cover_no_physical_writes,
    *     and no_physical_access on fragment and compute shaders. */
   {
      const struct {
         bool read_ssbo;
         bool read_ubo;
         bool read_bda;
         VkDescriptorType desc_type;
         uint32_t salt;
      } cases[] = {
         {true, false, false, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0x1111u},
         {false, true, false, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 0x2222u},
         {false, false, false, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0x3333u},
         {false, false, true, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 0x4444u},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         const bool expect_no_phys_writes = true;
         const bool expect_no_phys_access = !cases[i].read_bda;
         struct hk_descriptor_set_layout *layout =
            (cases[i].read_ssbo || cases[i].read_ubo)
               ? make_layout(&f, 1, &cases[i].desc_type)
               : NULL;

         /* Pause background workers so round_trip() serializes tier1_source
          * before the live Tier-1 twin is published. */
         mtx_lock(&f.dev->reopt.pause_mtx);
         f.dev->reopt.pause_count = 1;
         mtx_unlock(&f.dev->reopt.pause_mtx);

         struct hk_api_shader *fs = compile_fs_via_ops(
            &f,
            build_big_fs(&f, cases[i].read_ssbo, cases[i].read_ubo,
                         cases[i].read_bda, cases[i].salt),
            layout);
         CHECK(fs->is_tier0);
         CHECK(fs->variants[0].info.reads_external_memory ==
               (cases[i].read_ssbo || cases[i].read_bda));
         CHECK(fs->variants[0].info.reads_ubo == cases[i].read_ubo);
         CHECK(fs->cover_no_physical_writes == expect_no_phys_writes);
         CHECK(fs->no_physical_access == expect_no_phys_access);
         CHECK(fs->variants[0].info.reads_global_memory == cases[i].read_bda);
         CHECK(fs->variant_flags_valid &&
               fs->any_variant_buf_reads_unsafe == cases[i].read_bda);

         struct hk_api_shader *recovered = round_trip(&f, fs);
         CHECK(recovered->is_tier0);
         CHECK(recovered->variants[0].info.reads_external_memory ==
               (cases[i].read_ssbo || cases[i].read_bda));
         CHECK(recovered->variants[0].info.reads_ubo == cases[i].read_ubo);
         CHECK(recovered->cover_no_physical_writes == expect_no_phys_writes);
         CHECK(recovered->no_physical_access == expect_no_phys_access);
         CHECK(recovered->variants[0].info.reads_global_memory ==
               cases[i].read_bda);
         CHECK(recovered->variant_flags_valid &&
               recovered->any_variant_buf_reads_unsafe == cases[i].read_bda);

         mtx_lock(&f.dev->reopt.pause_mtx);
         f.dev->reopt.pause_count = 0;
         cnd_broadcast(&f.dev->reopt.pause_cnd);
         mtx_unlock(&f.dev->reopt.pause_mtx);

         util_queue_finish(&f.dev->reopt.queue);
         util_queue_finish(&f.dev->reopt.recover_queue);
         disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

         struct hk_api_shader *twin =
            __atomic_load_n(&fs->tier1_twin, __ATOMIC_ACQUIRE);
         CHECK(twin != NULL);
         CHECK(twin->variants[0].info.reads_external_memory ==
               (cases[i].read_ssbo || cases[i].read_bda));
         CHECK(twin->variants[0].info.reads_ubo == cases[i].read_ubo);
         CHECK(twin->cover_no_physical_writes == expect_no_phys_writes);
         CHECK(twin->no_physical_access == expect_no_phys_access);
         CHECK(twin->variants[0].info.reads_global_memory == cases[i].read_bda);
         CHECK(twin->variant_flags_valid &&
               twin->any_variant_buf_reads_unsafe == cases[i].read_bda);

         struct hk_api_shader *rec_twin =
            __atomic_load_n(&recovered->tier1_twin, __ATOMIC_ACQUIRE);
         CHECK(rec_twin != NULL);
         CHECK(rec_twin->variants[0].info.reads_external_memory ==
               (cases[i].read_ssbo || cases[i].read_bda));
         CHECK(rec_twin->variants[0].info.reads_ubo == cases[i].read_ubo);
         CHECK(rec_twin->cover_no_physical_writes == expect_no_phys_writes);
         CHECK(rec_twin->no_physical_access == expect_no_phys_access);
         CHECK(rec_twin->variants[0].info.reads_global_memory ==
               cases[i].read_bda);
         CHECK(rec_twin->variant_flags_valid &&
               rec_twin->any_variant_buf_reads_unsafe == cases[i].read_bda);

         /* Binding the Tier-0 shader upgrades to its published Tier-1 twin;
          * physical_write_stages / physical_access_stages must match. */
         struct hk_cmd_pool pool;
         struct hk_cmd_buffer cmd;
         init_minimal_cmd(&f, &pool, &cmd);
         f.dev->cover_physical_writes = false;
         f.dev->cover_physical_writes_causes = 0;
         const mesa_shader_stage stage = MESA_SHADER_FRAGMENT;
         struct vk_shader *vk_fs = &fs->vk;
         hk_cmd_bind_shaders(&cmd.vk, 1, &stage, &vk_fs);
         CHECK(cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == twin);
         CHECK((cmd.state.gfx.physical_write_stages &
                BITFIELD_BIT(MESA_SHADER_FRAGMENT)) == 0);
         CHECK(!!(cmd.state.gfx.physical_access_stages &
                  BITFIELD_BIT(MESA_SHADER_FRAGMENT)) == cases[i].read_bda);
         CHECK(!f.dev->cover_physical_writes);

         /* Recompiling the same NIR must hit the Tier-1 disk cache and keep
          * all flags intact. */
         struct hk_api_shader *cached = compile_fs_via_ops(
            &f,
            build_big_fs(&f, cases[i].read_ssbo, cases[i].read_ubo,
                         cases[i].read_bda, cases[i].salt),
            layout);
         CHECK(!cached->is_tier0);
         CHECK(cached->variants[0].info.reads_external_memory ==
               (cases[i].read_ssbo || cases[i].read_bda));
         CHECK(cached->variants[0].info.reads_ubo == cases[i].read_ubo);
         CHECK(cached->cover_no_physical_writes == expect_no_phys_writes);
         CHECK(cached->no_physical_access == expect_no_phys_access);
         CHECK(cached->variants[0].info.reads_global_memory ==
               cases[i].read_bda);
         CHECK(cached->variant_flags_valid &&
               cached->any_variant_buf_reads_unsafe == cases[i].read_bda);

         hk_api_shader_destroy(&f.dev->vk, &cached->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &recovered->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &fs->vk, &f.dev->vk.alloc);
         free(layout);
      }

      /* Compute Tier-0 -> Tier-1 with both clean SSBO store and BDA store. */
      const VkDescriptorType cs_ssbo_type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      struct hk_descriptor_set_layout *cs_ssbo_layout =
         make_layout(&f, 1, &cs_ssbo_type);
      const struct {
         bool write_bda;
         uint32_t salt;
      } cs_cases[] = {
         {false, 0x5555u},
         {true, 0x6666u},
      };
      for (unsigned i = 0; i < ARRAY_SIZE(cs_cases); ++i) {
         const bool expect_clean = !cs_cases[i].write_bda;
         struct hk_descriptor_set_layout *layout =
            cs_cases[i].write_bda ? NULL : cs_ssbo_layout;

         mtx_lock(&f.dev->reopt.pause_mtx);
         f.dev->reopt.pause_count = 1;
         mtx_unlock(&f.dev->reopt.pause_mtx);

         struct hk_api_shader *cs = compile_cs_via_ops(
            &f, build_big_cs(&f, cs_cases[i].write_bda, cs_cases[i].salt),
            layout);
         CHECK(cs->is_tier0);
         CHECK(cs->cover_no_physical_writes == expect_clean);
         CHECK(cs->no_physical_access == expect_clean);

         struct hk_api_shader *recovered = round_trip(&f, cs);
         CHECK(recovered->is_tier0);
         CHECK(recovered->cover_no_physical_writes == expect_clean);
         CHECK(recovered->no_physical_access == expect_clean);

         mtx_lock(&f.dev->reopt.pause_mtx);
         f.dev->reopt.pause_count = 0;
         cnd_broadcast(&f.dev->reopt.pause_cnd);
         mtx_unlock(&f.dev->reopt.pause_mtx);

         util_queue_finish(&f.dev->reopt.queue);
         util_queue_finish(&f.dev->reopt.recover_queue);
         disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

         struct hk_api_shader *twin =
            __atomic_load_n(&cs->tier1_twin, __ATOMIC_ACQUIRE);
         CHECK(twin != NULL);
         CHECK(twin->cover_no_physical_writes == expect_clean);
         CHECK(twin->no_physical_access == expect_clean);

         struct hk_api_shader *rec_twin =
            __atomic_load_n(&recovered->tier1_twin, __ATOMIC_ACQUIRE);
         CHECK(rec_twin != NULL);
         CHECK(rec_twin->cover_no_physical_writes == expect_clean);
         CHECK(rec_twin->no_physical_access == expect_clean);

         struct hk_api_shader *cached = compile_cs_via_ops(
            &f, build_big_cs(&f, cs_cases[i].write_bda, cs_cases[i].salt),
            layout);
         CHECK(!cached->is_tier0);
         CHECK(cached->cover_no_physical_writes == expect_clean);
         CHECK(cached->no_physical_access == expect_clean);

         hk_api_shader_destroy(&f.dev->vk, &cached->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &recovered->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &cs->vk, &f.dev->vk.alloc);
      }
      free(cs_ssbo_layout);
   }

   /* 13. hk_compile_shader() analyzes pre-lowering NIR so internal shaders
    *     such as dev->null_fs do not mark depth-only draws as physical BDA
    *     writers, while global-writing helpers stay conservative. */
   {
      /* Empty FS (dev->null_fs pattern). */
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "empty FS");
      struct vk_shader_compile_info info = {
         .nir = b.shader,
         .robustness = &vk_robustness_disabled,
         .stage = MESA_SHADER_FRAGMENT,
      };
      struct hk_api_shader *null_fs = NULL;
      CHECK(hk_compile_shader(f.dev, &info, NULL, NULL, &f.dev->vk.alloc,
                              &null_fs) == VK_SUCCESS);
      CHECK(null_fs && null_fs->cover_no_physical_writes &&
            null_fs->no_physical_access);

      struct hk_cmd_pool pool;
      struct hk_cmd_buffer cmd;
      init_minimal_cmd(&f, &pool, &cmd);
      f.dev->null_fs = null_fs;
      f.dev->cover_physical_writes = false;
      f.dev->cover_physical_writes_causes = 0;
      const mesa_shader_stage stage = MESA_SHADER_FRAGMENT;
      struct vk_shader *vk_null = NULL;
      hk_cmd_bind_shaders(&cmd.vk, 1, &stage, &vk_null);
      CHECK(cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] == null_fs);
      CHECK(cmd.state.gfx.physical_write_stages == 0);
      CHECK(cmd.state.gfx.physical_access_stages == 0);
      CHECK(!f.dev->cover_physical_writes);
      f.dev->null_fs = NULL;
      hk_api_shader_destroy(&f.dev->vk, &null_fs->vk, &f.dev->vk.alloc);

      /* Global-read-only compute shader via hk_compile_shader(). */
      nir_builder rb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "global load cs");
      nir_def *rptr = nir_load_push_constant(&rb, 1, 64, nir_imm_int(&rb, 0),
                                             .base = 0, .range = 8);
      (void)nir_load_global(&rb, 1, 32, rptr, .align_mul = 4);
      struct vk_shader_compile_info rinfo = {
         .nir = rb.shader,
         .robustness = &vk_robustness_disabled,
         .stage = MESA_SHADER_COMPUTE,
      };
      struct hk_api_shader *r_cs = NULL;
      CHECK(hk_compile_shader(f.dev, &rinfo, NULL, NULL, &f.dev->vk.alloc,
                              &r_cs) == VK_SUCCESS);
      CHECK(r_cs && r_cs->cover_no_physical_writes &&
            !r_cs->no_physical_access);
      hk_api_shader_destroy(&f.dev->vk, &r_cs->vk, &f.dev->vk.alloc);

      /* Global-writing helper compute shader via hk_compile_shader(). */
      nir_builder wb = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "global store cs");
      nir_def *wptr = nir_load_push_constant(&wb, 1, 64, nir_imm_int(&wb, 0),
                                             .base = 0, .range = 8);
      nir_store_global(&wb, nir_imm_int(&wb, 1), wptr, .align_mul = 4);
      struct vk_shader_compile_info winfo = {
         .nir = wb.shader,
         .robustness = &vk_robustness_disabled,
         .stage = MESA_SHADER_COMPUTE,
      };
      struct hk_api_shader *w_cs = NULL;
      CHECK(hk_compile_shader(f.dev, &winfo, NULL, NULL, &f.dev->vk.alloc,
                              &w_cs) == VK_SUCCESS);
      CHECK(w_cs && !w_cs->cover_no_physical_writes &&
            !w_cs->no_physical_access);
      hk_api_shader_destroy(&f.dev->vk, &w_cs->vk, &f.dev->vk.alloc);
   }

   /* 14. Emulation twins (direct, chained, deserialize need_promote cold/warm,
    *     and stale poisoned disk-cache entries) preserve
    *     cover_no_physical_writes and no_physical_access so promoted clean
    *     shaders never poison dev->cover_physical_writes (HK_COVER_PHYS_SHADER)
    *     on bind while physical-writing shaders still do. */
   {
      const bool saved_min_lod_feat = f.dev->vk.enabled_features.minLod;
      const bool saved_border_feat =
         f.dev->vk.enabled_features.customBorderColors;
      const uint32_t saved_min_lod_mask =
         p_atomic_read(&f.pdev->min_lod_emulation_mask);
      const uint32_t saved_border_emu =
         p_atomic_read(&f.pdev->border_emulation);
      f.dev->vk.enabled_features.minLod = true;
      f.dev->vk.enabled_features.customBorderColors = true;

      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);
      const uint32_t min_lod_2d =
         HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

      const struct {
         bool read_bda;
         bool write_bda;
         uint32_t salt;
      } twin_cases[] = {
         {false, false, 1u},
         {true, false, 2u},
         {false, true, 3u},
      };

      for (unsigned i = 0; i < ARRAY_SIZE(twin_cases); ++i) {
         const bool expect_no_writes = !twin_cases[i].write_bda;
         const bool expect_no_access =
            !twin_cases[i].read_bda && !twin_cases[i].write_bda;

         p_atomic_set(&f.pdev->border_emulation, 0);
         p_atomic_set(&f.pdev->min_lod_emulation_mask, 0);

         struct hk_api_shader *orig = compile_fs_via_ops(
            &f,
            build_sampled_fs(&f, twin_cases[i].read_bda,
                             twin_cases[i].write_bda, twin_cases[i].salt),
            tex_layout);
         CHECK(orig->border_source != NULL && orig->min_lod_source != NULL);
         CHECK(orig->cover_no_physical_writes == expect_no_writes);
         CHECK(orig->no_physical_access == expect_no_access);

         /* Serialize before activating min_lod so deserialize hits need_promote. */
         struct blob blob;
         blob_init(&blob);
         CHECK(orig->vk.ops->serialize(&f.dev->vk, &orig->vk, &blob));
         CHECK(!blob.out_of_memory);

         /* Direct and chained twins preserve both flags. */
         p_atomic_set(&f.pdev->border_emulation, 1);
         struct hk_api_shader *border = hk_border_twin(f.dev, orig);
         CHECK(border && border != orig && border->border_emulating);
         CHECK(border->cover_no_physical_writes == expect_no_writes);
         CHECK(border->no_physical_access == expect_no_access);

         p_atomic_set(&f.pdev->min_lod_emulation_mask, min_lod_2d);
         struct hk_api_shader *both = hk_min_lod_twin(f.dev, border);
         CHECK(both && both != border && both->border_emulating &&
               both->min_lod_emulating);
         CHECK(both->cover_no_physical_writes == expect_no_writes);
         CHECK(both->no_physical_access == expect_no_access);

         /* Cold + warm deserialize need_promote path. */
         for (unsigned pass = 0; pass < 2; ++pass) {
            struct blob_reader reader;
            blob_reader_init(&reader, blob.data, blob.size);
            struct vk_shader *vk_promoted = NULL;
            VkResult res = hk_device_shader_ops.deserialize(
               &f.dev->vk, &reader,
               hk_shader_binary_version(f.pdev->dev.chip), &f.dev->vk.alloc,
               &vk_promoted);
            CHECK(res == VK_SUCCESS && vk_promoted != NULL);
            struct hk_api_shader *promoted =
               container_of(vk_promoted, struct hk_api_shader, vk);
            CHECK(promoted->min_lod_emulating);
            CHECK(promoted->cover_no_physical_writes == expect_no_writes);
            CHECK(promoted->no_physical_access == expect_no_access);

            struct hk_cmd_pool pool;
            struct hk_cmd_buffer cmd;
            init_minimal_cmd(&f, &pool, &cmd);
            f.dev->cover_physical_writes = false;
            f.dev->cover_physical_writes_causes = 0;
            const mesa_shader_stage stage = MESA_SHADER_FRAGMENT;
            hk_cmd_bind_shaders(&cmd.vk, 1, &stage, &vk_promoted);
            CHECK(f.dev->cover_physical_writes == !expect_no_writes);
            CHECK(f.dev->cover_physical_writes_causes ==
                  (expect_no_writes ? 0u : HK_COVER_PHYS_SHADER));
            CHECK(!!(cmd.state.gfx.physical_write_stages &
                     BITFIELD_BIT(MESA_SHADER_FRAGMENT)) == !expect_no_writes);
            CHECK(!!(cmd.state.gfx.physical_access_stages &
                     BITFIELD_BIT(MESA_SHADER_FRAGMENT)) == !expect_no_access);
            f.dev->cover_physical_writes = false;
            f.dev->cover_physical_writes_causes = 0;

            hk_api_shader_destroy(&f.dev->vk, vk_promoted, &f.dev->vk.alloc);
            disk_cache_wait_for_idle(f.pdev->vk.disk_cache);
         }

         blob_finish(&blob);
         hk_api_shader_destroy(&f.dev->vk, &orig->vk, &f.dev->vk.alloc);
      }

      /* Stale disk-cache twin written with phys_flags = 0 (simulating an
       * unfixed cache entry) must be healed on reload from the clean base
       * shader's flags. */
      {
         p_atomic_set(&f.pdev->border_emulation, 0);
         p_atomic_set(&f.pdev->min_lod_emulation_mask, 0);

         struct hk_api_shader *clean = compile_fs_via_ops(
            &f, build_sampled_fs(&f, false, false, 99u), tex_layout);
         CHECK(clean->min_lod_source != NULL);
         CHECK(clean->cover_no_physical_writes && clean->no_physical_access);

         struct blob clean_blob;
         blob_init(&clean_blob);
         CHECK(clean->vk.ops->serialize(&f.dev->vk, &clean->vk, &clean_blob));
         CHECK(!clean_blob.out_of_memory);

         /* Populate the twin disk cache with a poisoned phys_flags = 0 entry. */
         clean->cover_no_physical_writes = false;
         clean->no_physical_access = false;
         p_atomic_set(&f.pdev->min_lod_emulation_mask, min_lod_2d);
         struct hk_api_shader *poisoned = hk_min_lod_twin(f.dev, clean);
         CHECK(poisoned && poisoned->min_lod_emulating &&
               !poisoned->cover_no_physical_writes &&
               !poisoned->no_physical_access);
         disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

         /* Deserializing the clean base shader hits the cached twin and must
          * restore both flags from the base shader instead of poisoning. */
         struct blob_reader reader;
         blob_reader_init(&reader, clean_blob.data, clean_blob.size);
         struct vk_shader *vk_healed = NULL;
         VkResult res = hk_device_shader_ops.deserialize(
            &f.dev->vk, &reader, hk_shader_binary_version(f.pdev->dev.chip),
            &f.dev->vk.alloc, &vk_healed);
         CHECK(res == VK_SUCCESS && vk_healed != NULL);
         struct hk_api_shader *healed =
            container_of(vk_healed, struct hk_api_shader, vk);
         CHECK(healed->min_lod_emulating);
         CHECK(healed->cover_no_physical_writes && healed->no_physical_access);

         struct hk_cmd_pool pool;
         struct hk_cmd_buffer cmd;
         init_minimal_cmd(&f, &pool, &cmd);
         f.dev->cover_physical_writes = false;
         f.dev->cover_physical_writes_causes = 0;
         const mesa_shader_stage stage = MESA_SHADER_FRAGMENT;
         hk_cmd_bind_shaders(&cmd.vk, 1, &stage, &vk_healed);
         CHECK(!f.dev->cover_physical_writes);
         CHECK(f.dev->cover_physical_writes_causes == 0u);
         CHECK(cmd.state.gfx.physical_write_stages == 0);
         CHECK(cmd.state.gfx.physical_access_stages == 0);

         hk_api_shader_destroy(&f.dev->vk, vk_healed, &f.dev->vk.alloc);
         blob_finish(&clean_blob);
         hk_api_shader_destroy(&f.dev->vk, &clean->vk, &f.dev->vk.alloc);
      }

      free(tex_layout);
      p_atomic_set(&f.pdev->border_emulation, saved_border_emu);
      p_atomic_set(&f.pdev->min_lod_emulation_mask, saved_min_lod_mask);
      f.dev->vk.enabled_features.minLod = saved_min_lod_feat;
      f.dev->vk.enabled_features.customBorderColors = saved_border_feat;
   }

   /* Verify load_global_invocation_id does NOT trigger reads_global_memory,
    * per-shader UBO/SSBO set masks and Set-0 per-binding SSBO read/write
    * masks distinguish RO vs RW SSBOs across compile + serialize/deserialize
    * (including bindings 32..63), real BDA load_global still sets
    * reads_global_memory, and binding >= 64 / phi / texel-buffer fail closed. */
   {
      const uint16_t all_sets = (uint16_t)BITFIELD_MASK(HK_MAX_SETS);
      const VkDescriptorType ssbo_types[2] = {
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      };
      struct hk_descriptor_set_layout *ssbo_layout =
         make_layout(&f, 2, ssbo_types);
      const nir_shader_compiler_options *opts =
         hk_device_shader_ops.get_nir_options(&f.pdev->vk, MESA_SHADER_COMPUTE,
                                              &vk_robustness_disabled);
      const nir_address_format ssbo_fmt = hk_buffer_addr_format(
         vk_robustness_disabled.storage_buffers, false,
         hk_ssbo_addr_has_map(chip), false);
      const unsigned comps = nir_address_format_num_components(ssbo_fmt);
      const unsigned bits = nir_address_format_bit_size(ssbo_fmt);
      const nir_address_format ubo_fmt =
         hk_ubo_addr_format(vk_robustness_disabled.uniform_buffers);
      const unsigned ubo_comps = nir_address_format_num_components(ubo_fmt);
      const unsigned ubo_bits = nir_address_format_bit_size(ubo_fmt);

      /* Case 1: CS reads Set-0 binding 0 (RO) + writes Set-0 binding 1 (RW)
       * using load_global_invocation_id -> cover_no_physical_writes == true,
       * ssbo_write_set0_bindings_mask == BITFIELD_BIT(1) (load_global_invocation_id
       * does not poison buf-sets or set-0 binding tracking). */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_ro_rw_gid");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *idx0 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc0 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx0,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d0 = nir_build_deref_cast_with_alignment(
            &b, desc0, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_def *val = nir_load_deref(&b, d0);

         nir_def *idx1 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc1 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx1,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d1 = nir_build_deref_cast_with_alignment(
            &b, desc1, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d1, nir_iadd(&b, val, nir_channel(&b, gid, 0)), 1);
         nir_shader_gather_info(b.shader, b.impl);

         struct hk_api_shader *api =
            compile_cs_via_ops(&f, b.shader, ssbo_layout);
         struct hk_shader *s = hk_only_variant(api);
         CHECK(api->cover_no_physical_writes);
         CHECK(s->info.writes_external_memory);
         CHECK(s->info.buf_sets_valid);
         CHECK(s->info.buf_sets_mask == BITFIELD_BIT(0));
         CHECK(s->info.ubo_sets_mask == 0);
         CHECK(s->info.ssbo_read_sets_mask == BITFIELD_BIT(0));
         CHECK(s->info.ssbo_write_sets_mask == BITFIELD_BIT(0));
         CHECK(s->info.ssbo_read_set0_bindings_mask ==
               (BITFIELD_BIT(0) | BITFIELD_BIT(1)));
         CHECK(s->info.ssbo_write_set0_bindings_mask == BITFIELD_BIT(1));

         /* Serialize/deserialize roundtrip must preserve the binding mask. */
         struct blob blob;
         blob_init(&blob);
         CHECK(api->vk.ops->serialize(&f.dev->vk, &api->vk, &blob));
         struct blob_reader reader;
         blob_reader_init(&reader, blob.data, blob.size);
         struct vk_shader *vk_deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &f.dev->vk, &reader,
                  hk_shader_binary_version(f.pdev->dev.chip),
                  &f.dev->vk.alloc, &vk_deser) == VK_SUCCESS);
         struct hk_api_shader *deser =
            container_of(vk_deser, struct hk_api_shader, vk);
         struct hk_shader *sd = hk_only_variant(deser);
         CHECK(deser->cover_no_physical_writes);
         CHECK(sd->info.buf_sets_valid);
         CHECK(sd->info.buf_sets_mask == BITFIELD_BIT(0));
         CHECK(sd->info.ubo_sets_mask == 0);
         CHECK(sd->info.ssbo_read_sets_mask == BITFIELD_BIT(0));
         CHECK(sd->info.ssbo_write_sets_mask == BITFIELD_BIT(0));
         CHECK(sd->info.ssbo_read_set0_bindings_mask ==
               (BITFIELD_BIT(0) | BITFIELD_BIT(1)));
         CHECK(sd->info.ssbo_write_set0_bindings_mask == BITFIELD_BIT(1));
         blob_finish(&blob);
         hk_api_shader_destroy(&f.dev->vk, vk_deser, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &api->vk, &f.dev->vk.alloc);
      }

      /* Case 2: CS with load_global_invocation_id AND real BDA load_global
       * still sets reads_global_memory and fails closed on all masks. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_bda_load_global");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                               .base = 0, .range = 8);
         nir_deref_instr *g = nir_build_deref_cast_with_alignment(
            &b, ptr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
         nir_def *v = nir_iadd(&b, nir_load_deref(&b, g),
                               nir_channel(&b, gid, 0));
         nir_def *idx1 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc1 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx1,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d1 = nir_build_deref_cast_with_alignment(
            &b, desc1, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d1, v, 1);
         nir_shader_gather_info(b.shader, b.impl);

         CHECK(hk_shader_reads_global_memory(b.shader));
         struct hk_api_shader *api =
            compile_cs_via_ops(&f, b.shader, ssbo_layout);
         struct hk_shader *s = hk_only_variant(api);
         CHECK(s->info.reads_global_memory);
         CHECK(s->info.buf_sets_valid);
         CHECK(s->info.buf_sets_mask == all_sets);
         CHECK(s->info.ssbo_read_set0_bindings_mask == UINT64_MAX);
         CHECK(s->info.ssbo_write_set0_bindings_mask == UINT64_MAX);
         hk_api_shader_destroy(&f.dev->vk, &api->vk, &f.dev->vk.alloc);
      }

      /* Case 3: Set-0 SSBO bindings 32..63 (BeamNG b32/b37/b38/b57/b63)
       * track exact 64-bit read/write masks through compile and
       * serialize/deserialize. */
      {
         VkDescriptorType ssbo64_types[64];
         for (unsigned i = 0; i < 64; ++i)
            ssbo64_types[i] = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
         struct hk_descriptor_set_layout *ssbo64_layout =
            make_layout(&f, 64, ssbo64_types);

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_high_binding_ssbo_64");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_load_global_invocation_id(&b, 32);

         nir_def *idx57 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 57,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc57 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx57,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d57 = nir_build_deref_cast_with_alignment(
            &b, desc57, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_def *v57 = nir_load_deref(&b, d57);

         nir_def *idx33 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 33,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc33 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx33,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d33 = nir_build_deref_cast_with_alignment(
            &b, desc33, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d33, nir_iadd(&b, v57, nir_channel(&b, gid, 0)), 1);

         nir_def *idx63 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 63,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc63 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx63,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d63 = nir_build_deref_cast_with_alignment(
            &b, desc63, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d63, v57, 1);
         nir_shader_gather_info(b.shader, b.impl);

         const uint64_t exp_rd =
            BITFIELD64_BIT(33) | BITFIELD64_BIT(57) | BITFIELD64_BIT(63);
         const uint64_t exp_wr = BITFIELD64_BIT(33) | BITFIELD64_BIT(63);
         CHECK(hk_shader_reads_ssbo_set0_bindings_mask(b.shader) == exp_rd);
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == exp_wr);

         struct hk_api_shader *api =
            compile_cs_via_ops(&f, b.shader, ssbo64_layout);
         struct hk_shader *s = hk_only_variant(api);
         CHECK(s->info.buf_sets_valid);
         CHECK(s->info.ssbo_read_set0_bindings_mask == exp_rd);
         CHECK(s->info.ssbo_write_set0_bindings_mask == exp_wr);

         struct blob blob;
         blob_init(&blob);
         CHECK(api->vk.ops->serialize(&f.dev->vk, &api->vk, &blob));
         struct blob_reader reader;
         blob_reader_init(&reader, blob.data, blob.size);
         struct vk_shader *vk_deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &f.dev->vk, &reader,
                  hk_shader_binary_version(f.pdev->dev.chip),
                  &f.dev->vk.alloc, &vk_deser) == VK_SUCCESS);
         struct hk_api_shader *deser =
            container_of(vk_deser, struct hk_api_shader, vk);
         struct hk_shader *sd = hk_only_variant(deser);
         CHECK(sd->info.buf_sets_valid);
         CHECK(sd->info.ssbo_read_set0_bindings_mask == exp_rd);
         CHECK(sd->info.ssbo_write_set0_bindings_mask == exp_wr);
         blob_finish(&blob);
         hk_api_shader_destroy(&f.dev->vk, vk_deser, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &api->vk, &f.dev->vk.alloc);
         free(ssbo64_layout);
      }

      /* Case 3b: SSBO write to binding >= 64 fails closed to UINT64_MAX. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_high_binding_ssbo_64_overflow");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *idx = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 64,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc = nir_load_vulkan_descriptor(
            &b, comps, bits, idx,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d = nir_build_deref_cast_with_alignment(
            &b, desc, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d, nir_channel(&b, gid, 0), 1);
         nir_shader_gather_info(b.shader, b.impl);

         CHECK(hk_shader_reads_ssbo_set0_bindings_mask(b.shader) == UINT64_MAX);
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == UINT64_MAX);
         ralloc_free(b.shader);
      }

      /* Case 4: Pure read-only compute NIR using load_global_invocation_id
       * and Set-0 binding 0 reports reads_global_memory == false,
       * ssbo_read_set0_bindings_mask == BITFIELD_BIT(0), and
       * ssbo_write_set0_bindings_mask == 0. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_ro_b0_only");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *idx0 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc0 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx0,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d0 = nir_build_deref_cast_with_alignment(
            &b, desc0, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_deref_instr *d0_el = nir_build_deref_ptr_as_array(
            &b, d0, nir_u2uN(&b, nir_channel(&b, gid, 0), bits));
         (void)nir_load_deref(&b, d0_el);
         nir_shader_gather_info(b.shader, b.impl);
         CHECK(!hk_shader_reads_global_memory(b.shader));
         CHECK(hk_shader_reads_ssbo_sets_mask(b.shader) == BITFIELD_BIT(0));
         CHECK(hk_shader_writes_ssbo_sets_mask(b.shader) == 0);
         CHECK(hk_shader_reads_ssbo_set0_bindings_mask(b.shader) ==
               BITFIELD_BIT(0));
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == 0);
         ralloc_free(b.shader);
      }

      /* Case 5: Fragment shader reading only Set-0 binding 0 (leaving
       * binding 1 untouched) records reads_global_memory == false,
       * ssbo_read_set0_bindings_mask == BITFIELD_BIT(0), and
       * ssbo_write_set0_bindings_mask == 0 across serialize/deserialize. */
      {
         const nir_shader_compiler_options *fs_opts =
            hk_device_shader_ops.get_nir_options(&f.pdev->vk,
                                                 MESA_SHADER_FRAGMENT,
                                                 &vk_robustness_disabled);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_FRAGMENT, fs_opts, "fs_ro_b0_only");
         b.shader->info.internal = false;
         nir_def *idx0 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 0,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc0 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx0,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *d0 = nir_build_deref_cast_with_alignment(
            &b, desc0, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_def *v = nir_u2f32(&b, nir_load_deref(&b, d0));
         nir_variable *out = nir_variable_create(
            b.shader, nir_var_shader_out, glsl_vec4_type(), "color");
         out->data.location = FRAG_RESULT_DATA0;
         nir_store_var(&b, out, nir_vec4(&b, v, v, v, nir_imm_float(&b, 1.0f)),
                       0xf);
         nir_shader_gather_info(b.shader, b.impl);

         struct hk_api_shader *api =
            compile_fs_via_ops(&f, b.shader, ssbo_layout);
         struct hk_shader *s = hk_only_variant(api);
         CHECK(!s->info.reads_global_memory);
         CHECK(s->info.buf_sets_valid);
         CHECK(s->info.ssbo_read_sets_mask == BITFIELD_BIT(0));
         CHECK(s->info.ssbo_write_sets_mask == 0);
         CHECK(s->info.ssbo_read_set0_bindings_mask == BITFIELD_BIT(0));
         CHECK(s->info.ssbo_write_set0_bindings_mask == 0);

         struct blob blob;
         blob_init(&blob);
         CHECK(api->vk.ops->serialize(&f.dev->vk, &api->vk, &blob));
         struct blob_reader reader;
         blob_reader_init(&reader, blob.data, blob.size);
         struct vk_shader *vk_deser = NULL;
         CHECK(hk_device_shader_ops.deserialize(
                  &f.dev->vk, &reader,
                  hk_shader_binary_version(f.pdev->dev.chip),
                  &f.dev->vk.alloc, &vk_deser) == VK_SUCCESS);
         struct hk_api_shader *deser =
            container_of(vk_deser, struct hk_api_shader, vk);
         struct hk_shader *sd = hk_only_variant(deser);
         CHECK(!sd->info.reads_global_memory);
         CHECK(sd->info.buf_sets_valid);
         CHECK(sd->info.ssbo_read_set0_bindings_mask == BITFIELD_BIT(0));
         CHECK(sd->info.ssbo_write_set0_bindings_mask == 0);
         blob_finish(&blob);
         hk_api_shader_destroy(&f.dev->vk, vk_deser, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &api->vk, &f.dev->vk.alloc);
      }

      /* Case 6: Multi-set UBO (set 1, dynamic array index) + SSBO read (set 2)
       * + SSBO write (set 0 binding 3) isolates per-kind set masks and keeps
       * set-0 binding mask exact under dynamic array indexing. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_multiset_dyn_idx");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *dyn_idx = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                                   .base = 0, .range = 4);
         nir_def *u_idx = nir_vulkan_resource_index(
            &b, ubo_comps, ubo_bits, dyn_idx, .desc_set = 1, .binding = 0,
            .desc_type = nir_descriptor_type_uniform_buffer);
         nir_def *u_desc = nir_load_vulkan_descriptor(
            &b, ubo_comps, ubo_bits, u_idx,
            .desc_type = nir_descriptor_type_uniform_buffer);
         nir_deref_instr *u_d = nir_build_deref_cast_with_alignment(
            &b, u_desc, nir_var_mem_ubo, glsl_uint_type(), 4, 4, 0);
         nir_def *uv = nir_load_deref(&b, u_d);

         nir_def *r_idx = nir_vulkan_resource_index(
            &b, comps, bits, dyn_idx, .desc_set = 2, .binding = 7,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *r_desc = nir_load_vulkan_descriptor(
            &b, comps, bits, r_idx,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *r_d = nir_build_deref_cast_with_alignment(
            &b, r_desc, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_def *rv = nir_load_deref(&b, r_d);

         nir_def *w_idx = nir_vulkan_resource_index(
            &b, comps, bits, dyn_idx, .desc_set = 0, .binding = 3,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *w_desc = nir_load_vulkan_descriptor(
            &b, comps, bits, w_idx,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_deref_instr *w_d = nir_build_deref_cast_with_alignment(
            &b, w_desc, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, w_d, nir_iadd(&b, uv, rv), 1);
         nir_shader_gather_info(b.shader, b.impl);

         CHECK(hk_shader_reads_ubo_sets_mask(b.shader) == BITFIELD_BIT(1));
         CHECK(hk_shader_reads_ssbo_sets_mask(b.shader) ==
               (BITFIELD_BIT(0) | BITFIELD_BIT(2)));
         CHECK(hk_shader_writes_ssbo_sets_mask(b.shader) == BITFIELD_BIT(0));
         CHECK(hk_shader_reads_buf_sets_mask(b.shader) ==
               (BITFIELD_BIT(0) | BITFIELD_BIT(1) | BITFIELD_BIT(2)));
         CHECK(hk_shader_reads_ssbo_set0_bindings_mask(b.shader) ==
               BITFIELD64_BIT(3));
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) ==
               BITFIELD64_BIT(3));
         ralloc_free(b.shader);
      }

      /* Case 7: bcsel between two Set-0 SSBO bindings (2 and 5) unions both
       * bindings cleanly, whereas a phi-selected SSBO binding fails closed. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_bcsel_ssbo");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *cond = nir_ine_imm(
            &b,
            nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .range = 4),
            0);
         nir_def *idx2 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 2,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc2 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx2,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *idx5 = nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 5,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *desc5 = nir_load_vulkan_descriptor(
            &b, comps, bits, idx5,
            .desc_type = nir_descriptor_type_storage_buffer);
         nir_def *sel = nir_bcsel(&b, cond, desc2, desc5);
         nir_deref_instr *d = nir_build_deref_cast_with_alignment(
            &b, sel, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d, nir_imm_int(&b, 1), 1);
         nir_shader_gather_info(b.shader, b.impl);

         const uint64_t exp = BITFIELD64_BIT(2) | BITFIELD64_BIT(5);
         CHECK(hk_shader_writes_ssbo_sets_mask(b.shader) == BITFIELD_BIT(0));
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == exp);
         ralloc_free(b.shader);
      }

      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_phi_ssbo_fail_closed");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *cond = nir_ine_imm(
            &b,
            nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                   .base = 0, .range = 4),
            0);
         nir_def *desc2, *desc5;
         nir_push_if(&b, cond);
         {
            nir_def *idx2 = nir_vulkan_resource_index(
               &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 2,
               .desc_type = nir_descriptor_type_storage_buffer);
            desc2 = nir_load_vulkan_descriptor(
               &b, comps, bits, idx2,
               .desc_type = nir_descriptor_type_storage_buffer);
         }
         nir_push_else(&b, NULL);
         {
            nir_def *idx5 = nir_vulkan_resource_index(
               &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 0, .binding = 5,
               .desc_type = nir_descriptor_type_storage_buffer);
            desc5 = nir_load_vulkan_descriptor(
               &b, comps, bits, idx5,
               .desc_type = nir_descriptor_type_storage_buffer);
         }
         nir_pop_if(&b, NULL);
         nir_def *phi = nir_if_phi(&b, desc2, desc5);
         nir_deref_instr *d = nir_build_deref_cast_with_alignment(
            &b, phi, nir_var_mem_ssbo, glsl_uint_type(), 4, 4, 0);
         nir_store_deref(&b, d, nir_imm_int(&b, 1), 1);
         nir_shader_gather_info(b.shader, b.impl);

         CHECK(hk_shader_writes_ssbo_sets_mask(b.shader) == all_sets);
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == UINT64_MAX);
         ralloc_free(b.shader);
      }

      /* Case 8: Pure ALU / push-constant compute shader with
       * load_global_invocation_id reports buf_sets_valid == true, all buffer
       * set/binding masks == 0, and reads_global_memory == false. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_zero_buf");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_def *gid = nir_load_global_invocation_id(&b, 32);
         nir_def *pc = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                              .base = 0, .range = 4);
         (void)nir_iadd(&b, nir_channel(&b, gid, 0), pc);
         nir_shader_gather_info(b.shader, b.impl);

         CHECK(!hk_shader_reads_global_memory(b.shader));
         CHECK(!hk_shader_reads_external_memory(b.shader));
         CHECK(!hk_shader_reads_buffer_memory(b.shader));
         CHECK(hk_shader_reads_buf_sets_mask(b.shader) == 0);
         CHECK(hk_shader_reads_ubo_sets_mask(b.shader) == 0);
         CHECK(hk_shader_reads_ssbo_sets_mask(b.shader) == 0);
         CHECK(hk_shader_writes_ssbo_sets_mask(b.shader) == 0);
         CHECK(hk_shader_reads_ssbo_set0_bindings_mask(b.shader) == 0);
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == 0);

         struct hk_api_shader *api =
            compile_cs_via_ops(&f, b.shader, ssbo_layout);
         struct hk_shader *s = hk_only_variant(api);
         CHECK(s->info.buf_sets_valid);
         CHECK(s->info.buf_sets_mask == 0);
         CHECK(s->info.ubo_sets_mask == 0);
         CHECK(s->info.ssbo_read_sets_mask == 0);
         CHECK(s->info.ssbo_write_sets_mask == 0);
         CHECK(s->info.ssbo_read_set0_bindings_mask == 0);
         CHECK(s->info.ssbo_write_set0_bindings_mask == 0);
         hk_api_shader_destroy(&f.dev->vk, &api->vk, &f.dev->vk.alloc);
      }

      /* Case 9: Texel buffer access fails closed on all buffer masks. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, opts, "cs_texel_buf_fail_closed");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 64;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;
         nir_variable *tbuf = nir_variable_create(
            b.shader, nir_var_uniform,
            glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false,
                              GLSL_TYPE_FLOAT),
            "tbuf");
         tbuf->data.descriptor_set = 0;
         tbuf->data.binding = 0;
         nir_deref_instr *tbuf_deref = nir_build_deref_var(&b, tbuf);
         nir_tex_instr *tex = nir_tex_instr_create(b.shader, 2);
         tex->op = nir_texop_txf;
         tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
         tex->dest_type = nir_type_float32;
         tex->coord_components = 1;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref,
                                           &tbuf_deref->def);
         tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                           nir_imm_int(&b, 0));
         nir_def_init(&tex->instr, &tex->def, 4, 32);
         nir_builder_instr_insert(&b, &tex->instr);
         nir_shader_gather_info(b.shader, b.impl);

         CHECK(hk_shader_reads_buf_sets_mask(b.shader) == all_sets);
         CHECK(hk_shader_reads_ssbo_set0_bindings_mask(b.shader) == UINT64_MAX);
         CHECK(hk_shader_writes_ssbo_set0_bindings_mask(b.shader) == UINT64_MAX);
         ralloc_free(b.shader);
      }

      free(ssbo_layout);
   }

   fixture_fini(&f);
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_chip(AGX_CHIP_G17P);
   check_chip(AGX_CHIP_G17S);
   glsl_type_singleton_decref();
   printf("PASS hk_reads_external_memory\n");
   return 0;
}
