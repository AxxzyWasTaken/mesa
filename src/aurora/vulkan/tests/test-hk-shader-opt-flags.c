/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Regression tests for optimization, barrier, load-elision, loop-bound, and
 * draw-root metadata propagation across primary compilation, emulation twins,
 * Tier-1 background reoptimization, and disk/pipeline cache reloads:
 *  1. Tier-1 live reopt computes any_variant_buf_reads_unsafe after
 *     hk_fs_finalize_reads_external() (false for push-const/UBO/SSBO, true
 *     for global/BDA reads).
 *  2. Emulation twins (live compile, warm disk-cache hit, and eager pipeline
 *     cache promotion) preserve:
 *     - VS/FS reads_external_memory, reads_external_images_only, reads_ubo,
 *       reads_global_memory, and any_variant_buf_reads_unsafe;
 *     - VS draw-coverage metadata (covers_clip_square/mask/winding/z and
 *       UBO-driven position programs without dereferencing NULL set_layouts),
 *       while viewport-remap twins keep clip coverage cleared;
 *     - CS pack_loop_bound trip-count bounds (with work_valid cleared);
 *     - MESH/TASK reads_draw_id and reads_num_workgroups.
 *  3. Primary hk_compile_shaders() scans MESH/TASK reads_draw_id and
 *     reads_num_workgroups before hk_lower_nir_ex() even when
 *     hk_preprocess_nir() already set nir->info.io_lowered.
 *  4. Combined-sampler FS and twins keep any_variant_combined_sampler in sync
 *     across cold compile, twin creation, and deserialization.
 *  5. Deserializing a Tier-0 CS that upgrades from the Tier-1 disk cache
 *     retains pack_loop_bound.
 */

#include <ftw.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "aurora/compiler/agx_compile.h"
#include "aurora/lib/agx_device.h"
#include "aurora/vulkan/hk_agx3_vdm_decode.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"
#include "util/blob.h"
#include "util/disk_cache.h"
#include "vk_graphics_state.h"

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
   memset(f, 0, sizeof(*f));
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
   if (agx_chip_g17_m5(chip))
      pdev->dev.params.features = DRM_ASAHI_FEATURE_TASK_MESH_STORAGE;
   pdev->dev.shader_base = UINT64_C(0x100000000);
   pdev->vk.properties.subgroupSize = 32;
   pdev->vk.properties.minSubgroupSize = 32;
   pdev->vk.properties.maxSubgroupSize = 32;
   pdev->vk.properties.subgroupSupportedOperations = 0x1ff;
   pdev->vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT |
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_MESH_BIT_EXT |
      VK_SHADER_STAGE_TASK_BIT_EXT;
   memset(&pdev->vk.supported_features, 1, sizeof(pdev->vk.supported_features));
   memset(&pdev->vk.supported_extensions, 1,
          sizeof(pdev->vk.supported_extensions));

   dev->vk.base.type = VK_OBJECT_TYPE_DEVICE;
   dev->vk.base.device = &dev->vk;
   dev->vk.shader_ops = &hk_device_shader_ops;
   dev->vk.physical = &pdev->vk;
   dev->vk.alloc = *vk_default_allocator();
   dev->vk.robustness_state = vk_robustness_disabled;
   dev->vk.enabled_features.minLod = true;
   dev->dev = pdev->dev;
   dev->gen1_native_rq = agx_chip_native_agx3(chip);
   dev->m5_native_as = agx_chip_g17_m5(chip);
   CHECK(hk_init_internal_shaders(&dev->prolog_epilog) == VK_SUCCESS);

   char tmpl[] = "/tmp/hk-opt-flags-XXXXXX";
   CHECK(mkdtemp(tmpl) != NULL);
   f->cache_dir = strdup(tmpl);
   CHECK(f->cache_dir != NULL);
   setenv("MESA_SHADER_CACHE_DIR", f->cache_dir, 1);
   unsetenv("MESA_SHADER_CACHE_DISABLE");
   pdev->vk.disk_cache =
      disk_cache_create("hk_opt_flags", agx_chip_name(chip), 0);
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

static struct hk_api_shader *
compile_stage_via_ops(struct fixture *f, mesa_shader_stage stage,
                      nir_shader *nir, VkShaderStageFlags next_stage_mask,
                      const struct vk_graphics_pipeline_state *state,
                      struct hk_descriptor_set_layout *layout)
{
   hk_device_shader_ops.preprocess_nir(&f->pdev->vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered);
   struct vk_descriptor_set_layout *layouts[1] = {
      layout ? &layout->vk : NULL,
   };
   struct vk_shader_compile_info info = {
      .stage = stage,
      .nir = nir,
      .next_stage_mask = next_stage_mask,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = layout ? 1 : 0,
      .set_layouts = layout ? layouts : NULL,
   };
   struct vk_shader *vk_shader = NULL;
   VkResult res = hk_device_shader_ops.compile(
      &f->dev->vk, 1, &info, state, &f->dev->vk.enabled_features,
      &f->dev->vk.alloc, &vk_shader);
   CHECK(res == VK_SUCCESS && vk_shader != NULL);
   return container_of(vk_shader, struct hk_api_shader, vk);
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

static nir_def *
emit_sample_2d(nir_builder *b, unsigned binding, nir_def *coord)
{
   nir_variable *tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex2d");
   tex->data.descriptor_set = 0;
   tex->data.binding = binding;
   nir_deref_instr *deref = nir_build_deref_var(b, tex);

   nir_tex_instr *t = nir_tex_instr_create(b->shader, 3);
   t->op = nir_texop_tex;
   t->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t->dest_type = nir_type_float32;
   t->coord_components = 2;
   t->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   t->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   t->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&t->instr, &t->def, 4, 32);
   nir_builder_instr_insert(b, &t->instr);
   return &t->def;
}

static nir_def *
emit_sample_2d_lod(nir_builder *b, unsigned binding, nir_def *coord,
                   nir_def *lod)
{
   nir_variable *tex = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "tex2d_lod");
   tex->data.descriptor_set = 0;
   tex->data.binding = binding;
   nir_deref_instr *deref = nir_build_deref_var(b, tex);

   nir_tex_instr *t = nir_tex_instr_create(b->shader, 4);
   t->op = nir_texop_txl;
   t->sampler_dim = GLSL_SAMPLER_DIM_2D;
   t->dest_type = nir_type_float32;
   t->coord_components = 2;
   t->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   t->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   t->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   t->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&t->instr, &t->def, 4, 32);
   nir_builder_instr_insert(b, &t->instr);
   return &t->def;
}

/* Fullscreen triangle VS (covers clip square) optionally sampling a 2D image. */
static nir_shader *
build_fullscreen_tri_vs(bool sample_2d, uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fstri vs %u", salt);
   b.shader->info.internal = false;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x_hi = nir_ine_imm(&b, nir_iand_imm(&b, vid, 1), 0);
   nir_def *y_hi = nir_ine_imm(&b, nir_iand_imm(&b, vid, 2), 0);
   nir_def *x = nir_bcsel(&b, x_hi, nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_def *y = nir_bcsel(&b, y_hi, nir_imm_float(&b, 3.0f),
                          nir_imm_float(&b, -1.0f));
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.5f),
                           nir_imm_float(&b, 1.0f));

   nir_variable *pos_var = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "gl_Position");
   pos_var->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos_var, pos, 0xf);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out0");
   out->data.location = VARYING_SLOT_VAR0;
   nir_def *val = nir_vec4(&b, x, y, nir_imm_float(&b, (float)salt),
                           nir_imm_float(&b, 1.0f));
   if (sample_2d)
      val = emit_sample_2d_lod(&b, 0, nir_vec2(&b, x, y),
                               nir_imm_float(&b, 0.0f));
   nir_store_var(&b, out, val, 0xf);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Large vertex shader (> 256 instructions) reading a vertex attribute and
 * optionally sampling a 2D image to exercise VS Tier-0 fast compile,
 * background Tier-1 re-optimization, and warm binary upgrade. */
static nir_shader *
build_big_vs(const nir_shader_compiler_options *nir_opts, bool sample_2d,
             uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, nir_opts, "big vs %u", salt);
   b.shader->info.internal = false;

   nir_variable *attr = nir_variable_create(b.shader, nir_var_shader_in,
                                            glsl_vec4_type(), "in_pos");
   attr->data.location = VERT_ATTRIB_GENERIC0;
   nir_def *p = nir_load_var(&b, attr);
   nir_def *iid = nir_u2f32(&b, nir_load_instance_id(&b));
   nir_def *acc = nir_fadd(&b, nir_channel(&b, p, 0),
                           nir_fmul_imm(&b, iid, 0.001f));

   for (unsigned k = 0; k < 320; ++k) {
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.0001f),
                     nir_imm_float(&b, (float)(k + salt) * 0.0001f + 0.001f));
      acc = nir_fsin(&b, acc);
   }

   nir_def *pos = nir_vec4(&b, acc, nir_channel(&b, p, 1),
                           nir_channel(&b, p, 2), nir_channel(&b, p, 3));
   nir_variable *pos_var = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "gl_Position");
   pos_var->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos_var, pos, 0xf);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out0");
   out->data.location = VARYING_SLOT_VAR0;
   nir_def *val = pos;
   if (sample_2d)
      val = emit_sample_2d_lod(&b, 0, nir_channels(&b, pos, 0x3),
                               nir_imm_float(&b, 0.0f));
   nir_store_var(&b, out, val, 0xf);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Large vertex shader (> 256 instructions) with hoistable push-constant
 * preamble work and no texture sampling so Tier-1 populates preamble_nir on
 * AGX3 (G17P/G17S) and we can verify warm Tier-1 disk-cache round-trip. */
static nir_shader *
build_big_preamble_vs(const nir_shader_compiler_options *nir_opts,
                      uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, nir_opts, "big preamble vs %u", salt);
   b.shader->info.internal = false;

   nir_variable *attr = nir_variable_create(b.shader, nir_var_shader_in,
                                            glsl_vec4_type(), "in_pos");
   attr->data.location = VERT_ATTRIB_GENERIC0;
   nir_def *p = nir_load_var(&b, attr);

   nir_def *pc0 = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                         .base = 0, .range = 32);
   nir_def *pc1 = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 16),
                                         .base = 0, .range = 32);
   nir_def *u = nir_fadd(&b, pc0, pc1);
   for (unsigned k = 0; k < 8; ++k) {
      u = nir_ffma(&b, nir_fsin(&b, u), pc0,
                   nir_fcos(&b, nir_fadd(&b, u, pc1)));
   }

   nir_def *acc = nir_fadd(&b, nir_channel(&b, p, 0), nir_channel(&b, u, 0));
   for (unsigned k = 0; k < 320; ++k) {
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.0001f),
                     nir_imm_float(&b, (float)(k + salt) * 0.0001f + 0.001f));
      acc = nir_fsin(&b, acc);
   }

   nir_def *pos = nir_vec4(&b, acc,
                           nir_fadd(&b, nir_channel(&b, p, 1),
                                    nir_channel(&b, u, 1)),
                           nir_fadd(&b, nir_channel(&b, p, 2),
                                    nir_channel(&b, u, 2)),
                           nir_fadd(&b, nir_channel(&b, p, 3),
                                    nir_channel(&b, u, 3)));
   nir_variable *pos_var = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "gl_Position");
   pos_var->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos_var, pos, 0xf);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Affine UBO-driven quad VS (populates pos->program.loads[0]) that also
 * samples a 2D image so hk_border_twin() runs with info.set_layouts == NULL. */
static nir_shader *
build_ubo_quad_sampling_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "ubo quad sampling vs");
   b.shader->info.internal = false;

   nir_variable *attr = nir_variable_create(b.shader, nir_var_shader_in,
                                            glsl_vec2_type(), "in_pos");
   attr->data.location = VERT_ATTRIB_GENERIC0;
   nir_def *p = nir_load_var(&b, attr);

   const nir_address_format ubo_fmt =
      hk_ubo_addr_format(vk_robustness_disabled.uniform_buffers);
   const unsigned ubo_comps = nir_address_format_num_components(ubo_fmt);
   const unsigned ubo_bits = nir_address_format_bit_size(ubo_fmt);
   nir_def *idx = nir_vulkan_resource_index(
      &b, ubo_comps, ubo_bits, nir_imm_int(&b, 0),
      .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, ubo_comps, ubo_bits, idx,
      .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *ubo = nir_build_deref_cast(&b, desc, nir_var_mem_ubo,
                                               glsl_vec4_type(), 16);
   nir_def *u = nir_load_deref(&b, ubo);

   nir_def *x = nir_ffma(&b, nir_channel(&b, p, 0), nir_channel(&b, u, 0),
                         nir_channel(&b, u, 1));
   nir_def *y = nir_ffma(&b, nir_channel(&b, p, 1), nir_channel(&b, u, 2),
                         nir_channel(&b, u, 3));
   nir_def *pos = nir_vec4(&b, x, y, nir_imm_float(&b, 0.0f),
                           nir_imm_float(&b, 1.0f));

   nir_variable *pos_var = nir_variable_create(b.shader, nir_var_shader_out,
                                               glsl_vec4_type(), "gl_Position");
   pos_var->data.location = VARYING_SLOT_POS;
   nir_store_var(&b, pos_var, pos, 0xf);

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out0");
   out->data.location = VARYING_SLOT_VAR0;
   nir_store_var(&b, out,
                 emit_sample_2d_lod(&b, 0, p, nir_imm_float(&b, 0.0f)), 0xf);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Sampled-image-only FS (eligible for border twin and combined-sampler). */
static nir_shader *
build_sampled_fs(uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "sampled fs %u", salt);
   b.shader->info.internal = false;

   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec2_type(), "uv");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *uv = nir_load_var(&b, in);
   nir_def *c = emit_sample_2d(&b, 0, uv);
   c = nir_fadd(&b, c, nir_imm_vec4(&b, (float)salt * 0.01f, 0.0f, 0.0f, 0.0f));

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, c, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Large FS (>256 NIR instrs) to force Tier-0 + background Tier-1 reopt. */
static nir_shader *
build_big_fs(bool read_global, uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "big fs %u", salt);
   b.shader->info.internal = false;

   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec4_type(), "v_in");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *v = nir_load_var(&b, in);

   nir_def *seed;
   if (read_global) {
      nir_def *addr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
      seed = nir_load_global(&b, 1, 32, addr, .align_mul = 4);
   } else {
      seed = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                    .base = 0, .range = 4);
   }
   nir_def *acc = nir_fadd(&b, nir_channel(&b, v, 0), nir_u2f32(&b, seed));
   nir_def *s = nir_imm_float(&b, (float)(salt & 0xff) * 0.001f + 0.001f);
   for (unsigned i = 0; i < 320; ++i) {
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.0001f),
                     nir_fadd(&b, s, nir_imm_float(&b, (float)i * 0.0001f)));
      acc = nir_fsin(&b, acc);
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out,
                 nir_vec4(&b, acc, nir_channel(&b, v, 1),
                          nir_channel(&b, v, 2), nir_channel(&b, v, 3)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_big_sampled_fs(const nir_shader_compiler_options *nir_opts, uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, nir_opts, "big sampled fs %u", salt);
   b.shader->info.internal = false;

   nir_variable *in = nir_variable_create(b.shader, nir_var_shader_in,
                                          glsl_vec4_type(), "v_in");
   in->data.location = VARYING_SLOT_VAR0;
   nir_def *v = nir_load_var(&b, in);
   nir_def *tex = emit_sample_2d_lod(&b, 0, nir_channels(&b, v, 0x3),
                                     nir_channel(&b, v, 2));

   nir_def *acc = nir_fadd(&b, nir_channel(&b, tex, 0), nir_channel(&b, v, 0));
   nir_def *s = nir_imm_float(&b, (float)(salt & 0xff) * 0.001f + 0.001f);
   for (unsigned i = 0; i < 320; ++i) {
      acc = nir_ffma(&b, acc, nir_imm_float(&b, 1.0001f),
                     nir_fadd(&b, s, nir_imm_float(&b, (float)i * 0.0001f)));
      acc = nir_fsin(&b, acc);
   }

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out_color");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out,
                 nir_vec4(&b, acc, nir_channel(&b, tex, 1),
                          nir_channel(&b, tex, 2), nir_channel(&b, tex, 3)),
                 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Compute shader with a push-constant-bounded loop (0..pc.n), optionally
 * sampling a 2D image (for border twin) and optionally large enough for
 * Tier-0 -> Tier-1 background reopt. */
static nir_shader *
build_bounded_loop_cs(enum agx_chip chip, bool sample_2d, bool make_tier0,
                      uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "loop cs %u", salt);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *n = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 0),
                                       .base = 0, .range = 4);
   nir_def *gid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

   nir_variable *i_var =
      nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_variable *acc_var =
      nir_local_variable_create(b.impl, glsl_float_type(), "acc");
   nir_store_var(&b, i_var, nir_imm_int(&b, 0), 1);
   nir_store_var(&b, acc_var, nir_imm_float(&b, (float)salt * 0.01f), 1);

   nir_push_loop(&b);
   {
      nir_def *i = nir_load_var(&b, i_var);
      nir_push_if(&b, nir_uge(&b, i, n));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);

      nir_def *acc = nir_load_var(&b, acc_var);
      if (sample_2d) {
         nir_def *uv = nir_vec2(&b, nir_u2f32(&b, i), nir_u2f32(&b, gid));
         nir_def *s = emit_sample_2d_lod(&b, 1, uv, nir_imm_float(&b, 0.0f));
         acc = nir_fadd(&b, acc, nir_channel(&b, s, 0));
      } else {
         acc = nir_fadd(&b, acc, nir_u2f32(&b, i));
      }
      nir_store_var(&b, acc_var, acc, 1);
      nir_store_var(&b, i_var, nir_iadd_imm(&b, i, 1), 1);
   }
   nir_pop_loop(&b, NULL);

   nir_def *res = nir_load_var(&b, acc_var);
   if (make_tier0) {
      for (unsigned k = 0; k < 320; ++k) {
         res = nir_ffma(&b, res, nir_imm_float(&b, 1.0001f),
                        nir_imm_float(&b, (float)k * 0.0001f + 0.001f));
         res = nir_fsin(&b, res);
      }
   }

   const nir_address_format ssbo_fmt = hk_buffer_addr_format(
      vk_robustness_disabled.storage_buffers, false, hk_ssbo_addr_has_map(chip),
      false);
   const unsigned ssbo_comps = nir_address_format_num_components(ssbo_fmt);
   const unsigned ssbo_bits = nir_address_format_bit_size(ssbo_fmt);
   nir_def *idx = nir_vulkan_resource_index(
      &b, ssbo_comps, ssbo_bits, nir_imm_int(&b, 0),
      .desc_set = 0, .binding = 0,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_def *desc = nir_load_vulkan_descriptor(
      &b, ssbo_comps, ssbo_bits, idx,
      .desc_type = nir_descriptor_type_storage_buffer);
   nir_deref_instr *ssbo = nir_build_deref_cast(
      &b, desc, nir_var_mem_ssbo, glsl_array_type(glsl_float_type(), 0, 4), 4);
   nir_store_deref(&b, nir_build_deref_array(&b, ssbo, gid), res, 1);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Minimal MESH shader sampling a 2D image and optionally reading draw_id and/or
 * num_workgroups. */
static nir_shader *
build_mesh_shader(bool read_draw_id, bool read_num_wg, uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "mesh %u", salt);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 3;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = 3;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;

   nir_variable *pos = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_vec4_type(), 3, 0), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;

   nir_variable *indices = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 1, 0),
      "gl_PrimitiveTriangleIndices");
   indices->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   indices->data.per_primitive = true;

   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 3),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *f = nir_u2f32(&b, lane);
   nir_def *s = emit_sample_2d_lod(&b, 0, nir_vec2(&b, f, f),
                                   nir_imm_float(&b, 0.0f));
   nir_def *x = nir_fadd(&b, nir_channel(&b, s, 0),
                         nir_imm_float(&b, (float)salt * 0.01f));
   if (read_draw_id)
      x = nir_fadd(&b, x, nir_u2f32(&b, nir_load_draw_id(&b)));
   if (read_num_wg)
      x = nir_fadd(&b, x,
                   nir_u2f32(&b, nir_channel(&b, nir_load_num_workgroups(&b), 0)));

   nir_deref_instr *pos_elem =
      nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lane);
   nir_store_deref(&b, pos_elem,
                   nir_vec4(&b, x, f, nir_imm_float(&b, 0.0f),
                            nir_imm_float(&b, 1.0f)),
                   0xf);

   nir_push_if(&b, nir_ieq_imm(&b, lane, 0));
   nir_deref_instr *idx_elem =
      nir_build_deref_array_imm(&b, nir_build_deref_var(&b, indices), 0);
   nir_store_deref(&b, idx_elem, nir_imm_ivec3(&b, 0, 1, 2), 0x7);
   nir_pop_if(&b, NULL);

   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Minimal TASK shader sampling a 2D image and optionally reading draw_id and/or
 * num_workgroups. */
static nir_shader *
build_task_shader(bool read_draw_id, bool read_num_wg, uint32_t salt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "task %u", salt);
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_variable *payload = nir_variable_create(
      b.shader, nir_var_mem_task_payload, glsl_uint_type(), "payload");
   nir_deref_instr *p_deref = nir_build_deref_var(&b, payload);

   nir_def *s = emit_sample_2d_lod(&b, 0, nir_imm_vec2(&b, 0.25f, 0.75f),
                                   nir_imm_float(&b, 0.0f));
   nir_def *v = nir_f2u32(&b, nir_channel(&b, s, 0));
   v = nir_iadd_imm(&b, v, salt);
   if (read_draw_id)
      v = nir_iadd(&b, v, nir_load_draw_id(&b));
   if (read_num_wg)
      v = nir_iadd(&b, v, nir_channel(&b, nir_load_num_workgroups(&b), 0));
   nir_store_deref(&b, p_deref, v, 1);

   nir_launch_mesh_workgroups_with_payload_deref(
      &b, nir_imm_ivec3(&b, 1, 1, 1), &p_deref->def);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static bool
has_emu_source(const struct hk_api_shader *obj)
{
   return obj->border_source != NULL ||
          (obj->min_lod_source != NULL && obj->min_lod_candidate_mask != 0);
}

static struct hk_api_shader *
build_emu_twin(struct fixture *f, struct hk_api_shader *obj)
{
   if (obj->border_source != NULL) {
      struct hk_api_shader *twin = hk_border_twin(f->dev, obj);
      CHECK(twin != NULL && twin != obj && twin->border_emulating);
      return twin;
   }
   CHECK(obj->min_lod_source != NULL && obj->min_lod_candidate_mask != 0);
   __atomic_store_n(&f->pdev->min_lod_emulation_mask,
                    obj->min_lod_candidate_mask, __ATOMIC_RELEASE);
   struct hk_api_shader *twin = hk_min_lod_twin(f->dev, obj);
   __atomic_store_n(&f->pdev->min_lod_emulation_mask, 0u, __ATOMIC_RELEASE);
   CHECK(twin != NULL && twin != obj && twin->min_lod_emulating);
   return twin;
}

static struct hk_api_shader *
promote_emu_round_trip(struct fixture *f, struct hk_api_shader *obj)
{
   if (obj->border_source != NULL) {
      f->instance->drirc.performance.assume_border_emulation = true;
      struct hk_api_shader *promoted = round_trip(f, obj);
      f->instance->drirc.performance.assume_border_emulation = false;
      CHECK(promoted->border_emulating && !promoted->border_source);
      return promoted;
   }
   CHECK(obj->min_lod_source != NULL && obj->min_lod_candidate_mask != 0);
   __atomic_store_n(&f->pdev->min_lod_emulation_mask,
                    obj->min_lod_candidate_mask, __ATOMIC_RELEASE);
   struct hk_api_shader *promoted = round_trip(f, obj);
   __atomic_store_n(&f->pdev->min_lod_emulation_mask, 0u, __ATOMIC_RELEASE);
   CHECK(promoted->min_lod_emulating && !promoted->min_lod_source);
   return promoted;
}

static void
check_chip(enum agx_chip chip)
{
   struct fixture f;
   fixture_init(&f, chip);

   /* 1. Bug 1: hk_tier1_reopt_compile() computes any_variant_buf_reads_unsafe
    *    AFTER hk_fs_finalize_reads_external():
    *    - push-constant-only FS -> any_variant_buf_reads_unsafe == false
    *    - global/BDA-reading FS -> any_variant_buf_reads_unsafe == true */
   {
      for (unsigned global = 0; global < 2; ++global) {
         struct hk_api_shader *fs = compile_stage_via_ops(
            &f, MESA_SHADER_FRAGMENT,
            build_big_fs(global != 0, 0x100u + global), 0, NULL, NULL);
         CHECK(fs->is_tier0);
         CHECK(fs->variants[0].info.reads_global_memory == (global != 0));
         CHECK(fs->variant_flags_valid);
         CHECK(fs->any_variant_buf_reads_unsafe == (global != 0));

         util_queue_finish(&f.dev->reopt.queue);
         disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

         struct hk_api_shader *t1 =
            __atomic_load_n(&fs->tier1_twin, __ATOMIC_ACQUIRE);
         CHECK(t1 != NULL);
         CHECK(t1->variants[0].info.reads_global_memory == (global != 0));
         CHECK(t1->variant_flags_valid);
         CHECK(t1->any_variant_buf_reads_unsafe == (global != 0));

         hk_api_shader_destroy(&f.dev->vk, &fs->vk, &f.dev->vk.alloc);
      }
   }

   /* 2. Bug 2a + 2b + 2e: Fullscreen-triangle VS sampling a 2D image.
    *    Verify base, live border twin, disk-cached border twin, and eager
    *    pipeline-cache promotion (need_promote) all preserve reads_* flags,
    *    any_variant_buf_reads_unsafe, and vs_cover load-elision metadata. */
   {
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);

      struct hk_api_shader *vs = compile_stage_via_ops(
         &f, MESA_SHADER_VERTEX, build_fullscreen_tri_vs(true, 1),
         VK_SHADER_STAGE_FRAGMENT_BIT, NULL, tex_layout);
      const struct hk_shader_info *bi = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(has_emu_source(vs));
      CHECK(bi->reads_external_memory && bi->reads_external_images_only);
      CHECK(!bi->reads_ubo && !bi->reads_global_memory);
      CHECK(vs->variant_flags_valid && !vs->any_variant_buf_reads_unsafe);
      CHECK(bi->vs.covers_clip_square && bi->vs.covers_clip_mask != 0);

      /* Live emulation twin compile. */
      struct hk_api_shader *twin = build_emu_twin(&f, vs);
      const struct hk_shader_info *ti = &twin->variants[HK_VS_VARIANT_HW].info;
      CHECK(ti->reads_external_memory && ti->reads_external_images_only);
      CHECK(!ti->reads_ubo && !ti->reads_global_memory);
      CHECK(twin->variant_flags_valid && !twin->any_variant_buf_reads_unsafe);
      CHECK(ti->vs.covers_clip_square);
      CHECK(ti->vs.covers_clip_mask == bi->vs.covers_clip_mask);
      CHECK(ti->vs.covers_clip_winding == bi->vs.covers_clip_winding);
      CHECK(ti->vs.covers_clip_z_mask == bi->vs.covers_clip_z_mask);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      /* Warm disk-cache twin hit on a deserialized parent. */
      struct hk_api_shader *vs_rt = round_trip(&f, vs);
      CHECK(has_emu_source(vs_rt));
      struct hk_api_shader *cached_twin = build_emu_twin(&f, vs_rt);
      CHECK(cached_twin != twin);
      const struct hk_shader_info *ci =
         &cached_twin->variants[HK_VS_VARIANT_HW].info;
      CHECK(ci->reads_external_memory && ci->reads_external_images_only);
      CHECK(!ci->reads_ubo && !ci->reads_global_memory);
      CHECK(cached_twin->variant_flags_valid &&
            !cached_twin->any_variant_buf_reads_unsafe);
      CHECK(ci->vs.covers_clip_square);
      CHECK(ci->vs.covers_clip_mask == bi->vs.covers_clip_mask);
      CHECK(ci->vs.covers_clip_winding == bi->vs.covers_clip_winding);
      CHECK(ci->vs.covers_clip_z_mask == bi->vs.covers_clip_z_mask);

      /* Eager pipeline-cache promotion (need_promote). */
      struct hk_api_shader *promoted = promote_emu_round_trip(&f, vs);
      const struct hk_shader_info *pi =
         &promoted->variants[HK_VS_VARIANT_HW].info;
      CHECK(pi->reads_external_memory && pi->reads_external_images_only);
      CHECK(!pi->reads_ubo && !pi->reads_global_memory);
      CHECK(promoted->variant_flags_valid &&
            !promoted->any_variant_buf_reads_unsafe);
      CHECK(pi->vs.covers_clip_square);
      CHECK(pi->vs.covers_clip_mask == bi->vs.covers_clip_mask);

      hk_api_shader_destroy(&f.dev->vk, &promoted->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(tex_layout);
   }

   /* 2b. UBO-driven quad VS + sampled 2D image: verifies hk_border_twin()
    *     does NOT dereference NULL info->set_layouts when pos->program.loads
    *     is non-zero, and preserves position program + push_ubo. */
   {
      const VkDescriptorType types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
         VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
      };
      struct hk_descriptor_set_layout *layout = make_layout(&f, 2, types);
      struct hk_api_shader *vs = compile_stage_via_ops(
         &f, MESA_SHADER_VERTEX, build_ubo_quad_sampling_vs(),
         VK_SHADER_STAGE_FRAGMENT_BIT, NULL, layout);
      const struct hk_shader_info *bi = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(has_emu_source(vs));
      CHECK(bi->reads_ubo && !bi->reads_global_memory);
      CHECK(!vs->any_variant_buf_reads_unsafe);
      CHECK(bi->vs.position.components >= 2);
      CHECK(bi->vs.position.program.loads[0] != 0);

      struct hk_api_shader *twin = build_emu_twin(&f, vs);
      const struct hk_shader_info *ti = &twin->variants[HK_VS_VARIANT_HW].info;
      CHECK(ti->reads_ubo && !ti->reads_global_memory);
      CHECK(!twin->any_variant_buf_reads_unsafe);
      CHECK(ti->vs.position.components == bi->vs.position.components);
      CHECK(ti->vs.position.program.loads[0] ==
            bi->vs.position.program.loads[0]);
      CHECK(ti->vs.position.ubos[0].push_ubo ==
            bi->vs.position.ubos[0].push_ubo);

      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(layout);
   }

   /* 2c. Pure fullscreen-triangle VS with dynamic viewport -> viewport_twin
    *     preserves reads_* == false AND MUST clear clip-square coverage
    *     because viewport remap alters clip XY. */
   {
      struct vk_graphics_pipeline_state state = {0};
      struct vk_input_assembly_state ia = {
         .primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      struct vk_rasterization_state rs = {0};
      struct vk_render_pass_state rp = {0};
      struct vk_multiview_state mv = {0};
      state.ia = &ia;
      state.rs = &rs;
      state.rp = &rp;
      state.mv = &mv;
      BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_VP_VIEWPORTS);
      struct hk_api_shader *vs = compile_stage_via_ops(
         &f, MESA_SHADER_VERTEX, build_fullscreen_tri_vs(false, 2),
         VK_SHADER_STAGE_FRAGMENT_BIT, &state, NULL);
      const struct hk_shader_info *bi = &vs->variants[HK_VS_VARIANT_HW].info;
      CHECK(vs->viewport_source != NULL && !vs->viewport_remap);
      CHECK(!bi->reads_external_memory && !bi->reads_ubo &&
            !bi->reads_global_memory);
      CHECK(!vs->any_variant_buf_reads_unsafe);
      CHECK(bi->vs.covers_clip_square && bi->vs.covers_clip_mask != 0);

      struct hk_api_shader *vp = hk_viewport_twin(f.dev, vs);
      CHECK(vp != NULL && vp->viewport_remap);
      const struct hk_shader_info *vi = &vp->variants[HK_VS_VARIANT_HW].info;
      CHECK(!vi->reads_external_memory && !vi->reads_ubo &&
            !vi->reads_global_memory);
      CHECK(!vp->any_variant_buf_reads_unsafe);
      CHECK(!vi->vs.covers_clip_square && vi->vs.covers_clip_mask == 0);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *vs_rt = round_trip(&f, vs);
      struct hk_api_shader *vp_cached = hk_viewport_twin(f.dev, vs_rt);
      CHECK(vp_cached != NULL && vp_cached->viewport_remap);
      const struct hk_shader_info *vci =
         &vp_cached->variants[HK_VS_VARIANT_HW].info;
      CHECK(!vci->reads_external_memory && !vci->reads_ubo &&
            !vci->reads_global_memory);
      CHECK(!vp_cached->any_variant_buf_reads_unsafe);
      CHECK(!vci->vs.covers_clip_square && vci->vs.covers_clip_mask == 0);

      hk_api_shader_destroy(&f.dev->vk, &vs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
   }

   /* 3. Bug 2a + 2e + 3: Sampled-image FS + live/cached border twin preserve
    *    reads_ubo == false, reads_global_memory == false,
    *    any_variant_buf_reads_unsafe == false, and any_variant_combined_sampler
    *    matching variants[0].info.agx3_combined_sampler_valid. */
   {
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);

      struct hk_api_shader *fs = compile_stage_via_ops(
         &f, MESA_SHADER_FRAGMENT, build_sampled_fs(1), 0, NULL, tex_layout);
      const struct hk_shader_info *bi = &fs->variants[0].info;
      CHECK(has_emu_source(fs));
      CHECK(bi->reads_external_memory && !bi->reads_ubo &&
            !bi->reads_global_memory);
      CHECK(fs->variant_flags_valid && !fs->any_variant_buf_reads_unsafe);
      CHECK(fs->any_variant_combined_sampler ==
            bi->agx3_combined_sampler_valid);

      struct hk_api_shader *twin = build_emu_twin(&f, fs);
      const struct hk_shader_info *ti = &twin->variants[0].info;
      CHECK(ti->reads_external_memory && !ti->reads_ubo &&
            !ti->reads_global_memory);
      CHECK(twin->variant_flags_valid && !twin->any_variant_buf_reads_unsafe);
      CHECK(twin->any_variant_combined_sampler ==
            ti->agx3_combined_sampler_valid);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *fs_rt = round_trip(&f, fs);
      struct hk_api_shader *cached = build_emu_twin(&f, fs_rt);
      CHECK(cached != twin);
      const struct hk_shader_info *ci = &cached->variants[0].info;
      CHECK(ci->reads_external_memory && !ci->reads_ubo &&
            !ci->reads_global_memory);
      CHECK(cached->variant_flags_valid &&
            !cached->any_variant_buf_reads_unsafe);
      CHECK(cached->any_variant_combined_sampler ==
            ci->agx3_combined_sampler_valid);

      hk_api_shader_destroy(&f.dev->vk, &fs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &fs->vk, &f.dev->vk.alloc);
      free(tex_layout);
   }

   /* 4. Bug 2c: CS border twin preserves pack_loop_bound trip-count bound
    *    (with work_valid cleared because emulation can expand loop bodies). */
   {
      const VkDescriptorType types[] = {
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *layout = make_layout(&f, 2, types);
      struct hk_api_shader *cs = compile_stage_via_ops(
         &f, MESA_SHADER_COMPUTE, build_bounded_loop_cs(chip, true, false, 1), 0,
         NULL, layout);
      CHECK(has_emu_source(cs));
      CHECK(cs->variants[0].pack_loop_bound.valid);

      uint32_t push_n = 17;
      uint64_t base_bound = 0, twin_bound = 0, cached_bound = 0;
      CHECK(hk_pack_eval_loop_bound_dispatch(&cs->variants[0].pack_loop_bound,
                                             NULL, &push_n, sizeof(push_n),
                                             NULL, &base_bound));
      CHECK(base_bound >= 17);

      struct hk_api_shader *twin = build_emu_twin(&f, cs);
      CHECK(twin->variants[0].pack_loop_bound.valid);
      CHECK(!twin->variants[0].pack_loop_bound.work_valid);
      CHECK(hk_pack_eval_loop_bound_dispatch(
         &twin->variants[0].pack_loop_bound, NULL, &push_n, sizeof(push_n),
         NULL, &twin_bound));
      CHECK(twin_bound == base_bound);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *cs_rt = round_trip(&f, cs);
      struct hk_api_shader *cached = build_emu_twin(&f, cs_rt);
      CHECK(cached != twin);
      CHECK(cached->variants[0].pack_loop_bound.valid);
      CHECK(!cached->variants[0].pack_loop_bound.work_valid);
      CHECK(hk_pack_eval_loop_bound_dispatch(
         &cached->variants[0].pack_loop_bound, NULL, &push_n, sizeof(push_n),
         NULL, &cached_bound));
      CHECK(cached_bound == base_bound);

      hk_api_shader_destroy(&f.dev->vk, &cs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &cs->vk, &f.dev->vk.alloc);
      free(layout);
   }

   /* 5. Bug 4: Deserializing a Tier-0 CS that upgrades from the Tier-1 disk
    *    cache retains pack_loop_bound. */
   {
      const VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
      struct hk_descriptor_set_layout *layout = make_layout(&f, 1, types);

      mtx_lock(&f.dev->reopt.pause_mtx);
      f.dev->reopt.pause_count = 1;
      mtx_unlock(&f.dev->reopt.pause_mtx);

      struct hk_api_shader *cs = compile_stage_via_ops(
         &f, MESA_SHADER_COMPUTE, build_bounded_loop_cs(chip, false, true, 7), 0,
         NULL, layout);
      CHECK(cs->is_tier0);
      CHECK(cs->variants[0].pack_loop_bound.valid);

      struct blob tier0_blob;
      blob_init(&tier0_blob);
      CHECK(cs->vk.ops->serialize(&f.dev->vk, &cs->vk, &tier0_blob));
      CHECK(!tier0_blob.out_of_memory);

      mtx_lock(&f.dev->reopt.pause_mtx);
      f.dev->reopt.pause_count = 0;
      cnd_broadcast(&f.dev->reopt.pause_cnd);
      mtx_unlock(&f.dev->reopt.pause_mtx);

      util_queue_finish(&f.dev->reopt.queue);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *t1 =
         __atomic_load_n(&cs->tier1_twin, __ATOMIC_ACQUIRE);
      CHECK(t1 != NULL);
      CHECK(t1->variants[0].pack_loop_bound.valid);

      /* Deserializing the Tier-0 blob must upgrade synchronously to Tier-1
       * from the disk cache and keep pack_loop_bound intact. */
      struct blob_reader reader;
      blob_reader_init(&reader, tier0_blob.data, tier0_blob.size);
      struct vk_shader *vk_upgraded = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &f.dev->vk, &reader, hk_shader_binary_version(f.pdev->dev.chip),
               &f.dev->vk.alloc, &vk_upgraded) == VK_SUCCESS);
      blob_finish(&tier0_blob);
      struct hk_api_shader *upgraded =
         container_of(vk_upgraded, struct hk_api_shader, vk);
      CHECK(!upgraded->is_tier0);
      CHECK(upgraded->variants[0].pack_loop_bound.valid);

      uint32_t push_n = 29;
      uint64_t bound = 0;
      CHECK(hk_pack_eval_loop_bound_dispatch(
         &upgraded->variants[0].pack_loop_bound, NULL, &push_n, sizeof(push_n),
         NULL, &bound));
      CHECK(bound >= 29);

      hk_api_shader_destroy(&f.dev->vk, &upgraded->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &cs->vk, &f.dev->vk.alloc);
      free(layout);
   }

   /* 6. Bug 2d + Bug 5: MESH and TASK shaders compiled through the real
    *    hk_device_shader_ops.preprocess_nir() + compile() path AND their
    *    live/cached border twins compute exact reads_draw_id and
    *    reads_num_workgroups. */
   {
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);

      const struct {
         bool read_draw_id;
         bool read_num_wg;
      } cases[] = {
         {false, false},
         {true, false},
         {false, true},
         {true, true},
      };

      for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
         struct hk_api_shader *mesh = compile_stage_via_ops(
            &f, MESA_SHADER_MESH,
            build_mesh_shader(cases[i].read_draw_id, cases[i].read_num_wg,
                              10u + i),
            VK_SHADER_STAGE_FRAGMENT_BIT, NULL, tex_layout);
         CHECK(mesh->variants[0].info.mesh.reads_draw_id ==
               cases[i].read_draw_id);
         CHECK(mesh->variants[0].info.mesh.reads_num_workgroups ==
               cases[i].read_num_wg);

         CHECK(has_emu_source(mesh));
         {
            struct hk_api_shader *twin = build_emu_twin(&f, mesh);
            CHECK(twin->variants[0].info.mesh.reads_draw_id ==
                  cases[i].read_draw_id);
            CHECK(twin->variants[0].info.mesh.reads_num_workgroups ==
                  cases[i].read_num_wg);
            disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

            struct hk_api_shader *mesh_rt = round_trip(&f, mesh);
            struct hk_api_shader *cached = build_emu_twin(&f, mesh_rt);
            CHECK(cached != twin);
            CHECK(cached->variants[0].info.mesh.reads_draw_id ==
                  cases[i].read_draw_id);
            CHECK(cached->variants[0].info.mesh.reads_num_workgroups ==
                  cases[i].read_num_wg);
            hk_api_shader_destroy(&f.dev->vk, &mesh_rt->vk, &f.dev->vk.alloc);
         }

         struct hk_api_shader *task = compile_stage_via_ops(
            &f, MESA_SHADER_TASK,
            build_task_shader(cases[i].read_draw_id, cases[i].read_num_wg,
                              20u + i),
            VK_SHADER_STAGE_MESH_BIT_EXT, NULL, tex_layout);
         CHECK(task->variants[0].info.mesh.reads_draw_id ==
               cases[i].read_draw_id);
         CHECK(task->variants[0].info.mesh.reads_num_workgroups ==
               cases[i].read_num_wg);

         CHECK(has_emu_source(task));
         {
            struct hk_api_shader *twin = build_emu_twin(&f, task);
            CHECK(twin->variants[0].info.mesh.reads_draw_id ==
                  cases[i].read_draw_id);
            CHECK(twin->variants[0].info.mesh.reads_num_workgroups ==
                  cases[i].read_num_wg);
            disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

            struct hk_api_shader *task_rt = round_trip(&f, task);
            struct hk_api_shader *cached = build_emu_twin(&f, task_rt);
            CHECK(cached != twin);
            CHECK(cached->variants[0].info.mesh.reads_draw_id ==
                  cases[i].read_draw_id);
            CHECK(cached->variants[0].info.mesh.reads_num_workgroups ==
                  cases[i].read_num_wg);
            hk_api_shader_destroy(&f.dev->vk, &task_rt->vk, &f.dev->vk.alloc);
         }

         hk_api_shader_destroy(&f.dev->vk, &task->vk, &f.dev->vk.alloc);
         hk_api_shader_destroy(&f.dev->vk, &mesh->vk, &f.dev->vk.alloc);
      }

      free(tex_layout);
   }

   /* 7. Cooperative-matrix compute shaders bypass Tier-0 fast-compile and
    *    compile directly at Tier-1 so first-prompt inference and pre-recorded
    *    command buffers do not run unscheduled Tier-0 GEMM code. */
   {
      const VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER};
      struct hk_descriptor_set_layout *layout = make_layout(&f, 1, types);

      nir_shader *cmat_nir = build_bounded_loop_cs(chip, false, true, 31);
      cmat_nir->info.cs.has_cooperative_matrix = true;
      struct hk_api_shader *cmat_cs = compile_stage_via_ops(
         &f, MESA_SHADER_COMPUTE, cmat_nir, 0, NULL, layout);
      CHECK(!cmat_cs->is_tier0);
      CHECK(__atomic_load_n(&cmat_cs->tier1_reopt, __ATOMIC_ACQUIRE) == NULL);

      /* Contrasting non-cooperative-matrix compute shader still uses Tier-0. */
      struct hk_api_shader *plain_cs = compile_stage_via_ops(
         &f, MESA_SHADER_COMPUTE, build_bounded_loop_cs(chip, false, true, 32),
         0, NULL, layout);
      CHECK(plain_cs->is_tier0);

      hk_api_shader_destroy(&f.dev->vk, &plain_cs->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &cmat_cs->vk, &f.dev->vk.alloc);
      free(layout);
   }

   /* 8. Emulation twins of large fragment shaders use Tier-0 fast compile +
    *    background Tier-1 re-optimization, and warm cache promotion upgrades
    *    directly to the cached Tier-1 binary. */
   {
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);

      const nir_shader_compiler_options *fs_opts = hk_get_nir_options(
         &f.pdev->vk, MESA_SHADER_FRAGMENT, &vk_robustness_disabled);
      struct hk_api_shader *fs = compile_stage_via_ops(
         &f, MESA_SHADER_FRAGMENT, build_big_sampled_fs(fs_opts, 41), 0, NULL,
         tex_layout);
      CHECK(fs->is_tier0 && fs->lod_bias_source != NULL);

      p_atomic_set(&f.pdev->lod_bias_emulation, HK_LOD_BIAS_EMU_ALL);
      struct hk_api_shader *twin = hk_lod_bias_twin(f.dev, fs);
      CHECK(twin != NULL && twin != fs);
      CHECK(twin->lod_bias_emulating && !twin->lod_bias_source);
      CHECK(twin->is_tier0);
      CHECK(__atomic_load_n(&twin->tier1_reopt, __ATOMIC_ACQUIRE) != NULL);

      util_queue_finish(&f.dev->reopt.queue);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *t1 =
         __atomic_load_n(&twin->tier1_twin, __ATOMIC_ACQUIRE);
      CHECK(t1 != NULL && t1->tier0_origin == twin);
      CHECK(t1->lod_bias_emulating && !t1->lod_bias_source);
      CHECK(t1->variant_flags_valid);

      struct hk_api_shader *fs_rt = round_trip(&f, fs);
      CHECK(fs_rt->lod_bias_emulating && !fs_rt->lod_bias_source);
      CHECK(!fs_rt->is_tier0);
      CHECK(fs_rt->variant_flags_valid);

      p_atomic_set(&f.pdev->lod_bias_emulation, 0);
      hk_api_shader_destroy(&f.dev->vk, &fs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &fs->vk, &f.dev->vk.alloc);
      free(tex_layout);
   }

   /* 9. Large vertex shaders use Tier-0 fast compile + background Tier-1
    *    re-optimization, preserving info.vs, reads_external_images_only, and
    *    supporting Tier-0 binary deserialization upgrade via disk cache. */
   {
      const VkDescriptorType tex_types[] = {
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      };
      struct hk_descriptor_set_layout *tex_layout =
         make_layout(&f, 1, tex_types);

      /* Pause worker queue while snapshotting the Tier-0 binary so we exercise
       * deserialization of a Tier-0 VS carrying has_tier1_cache_key. */
      const nir_shader_compiler_options *vs_opts = hk_get_nir_options(
         &f.pdev->vk, MESA_SHADER_VERTEX, &vk_robustness_disabled);
      struct hk_api_shader *vs = compile_stage_via_ops(
         &f, MESA_SHADER_VERTEX, build_big_vs(vs_opts, true, 51),
         VK_SHADER_STAGE_FRAGMENT_BIT, NULL, tex_layout);
      CHECK(vs->is_tier0);
      CHECK(vs->has_tier1_cache_key);
      CHECK(vs->variant_flags_valid);
      CHECK(vs->variants[0].info.vs.attribs_read == BITFIELD_BIT(0));
      CHECK(vs->variants[0].info.reads_external_images_only);

      struct blob tier0_blob;
      blob_init(&tier0_blob);
      CHECK(vs->vk.ops->serialize(&f.dev->vk, &vs->vk, &tier0_blob));
      CHECK(!tier0_blob.out_of_memory);

      util_queue_finish(&f.dev->reopt.queue);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *t1 =
         __atomic_load_n(&vs->tier1_twin, __ATOMIC_ACQUIRE);
      CHECK(t1 != NULL && t1->tier0_origin == vs);
      CHECK(t1->variant_flags_valid);
      CHECK(t1->variants[0].info.vs.attribs_read ==
            vs->variants[0].info.vs.attribs_read);
      CHECK(t1->variants[0].info.vs.use_prolog ==
            vs->variants[0].info.vs.use_prolog);
      CHECK(t1->variants[0].info.vs.instance_index_only ==
            vs->variants[0].info.vs.instance_index_only);
      CHECK(t1->variants[0].info.reads_external_images_only ==
            vs->variants[0].info.reads_external_images_only);

      /* Deserializing the Tier-0 binary upgrades synchronously from disk cache
       * and preserves VS metadata without tripping the FS union check. */
      struct blob_reader reader;
      blob_reader_init(&reader, tier0_blob.data, tier0_blob.size);
      struct vk_shader *vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &f.dev->vk, &reader, hk_shader_binary_version(f.pdev->dev.chip),
               &f.dev->vk.alloc, &vk_deser) == VK_SUCCESS &&
            vk_deser != NULL);
      blob_finish(&tier0_blob);

      struct hk_api_shader *vs_rt =
         container_of(vk_deser, struct hk_api_shader, vk);
      CHECK(!vs_rt->is_tier0);
      CHECK(vs_rt->variant_flags_valid);
      CHECK(vs_rt->variants[0].info.vs.attribs_read == BITFIELD_BIT(0));
      CHECK(vs_rt->variants[0].info.reads_external_images_only);

      hk_api_shader_destroy(&f.dev->vk, &vs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
      free(tex_layout);
   }

   /* 10. VS Tier-1 disk-cache round-trip preserves preamble_nir across both
    *     warm Tier-0 binary deserialization upgrade and warm compile cache
    *     hits, keeping vertex preamble compute hoisting functional. */
   {
      const nir_shader_compiler_options *vs_opts = hk_get_nir_options(
         &f.pdev->vk, MESA_SHADER_VERTEX, &vk_robustness_disabled);

      mtx_lock(&f.dev->reopt.pause_mtx);
      f.dev->reopt.pause_count++;
      mtx_unlock(&f.dev->reopt.pause_mtx);

      struct hk_api_shader *vs = compile_stage_via_ops(
         &f, MESA_SHADER_VERTEX, build_big_preamble_vs(vs_opts, 61),
         VK_SHADER_STAGE_FRAGMENT_BIT, NULL, NULL);
      CHECK(vs->is_tier0);
      CHECK(vs->has_tier1_cache_key);

      struct blob tier0_blob;
      blob_init(&tier0_blob);
      CHECK(vs->vk.ops->serialize(&f.dev->vk, &vs->vk, &tier0_blob));
      CHECK(!tier0_blob.out_of_memory);

      mtx_lock(&f.dev->reopt.pause_mtx);
      f.dev->reopt.pause_count--;
      cnd_broadcast(&f.dev->reopt.pause_cnd);
      mtx_unlock(&f.dev->reopt.pause_mtx);

      util_queue_finish(&f.dev->reopt.queue);
      disk_cache_wait_for_idle(f.pdev->vk.disk_cache);

      struct hk_api_shader *t1 =
         __atomic_load_n(&vs->tier1_twin, __ATOMIC_ACQUIRE);
      CHECK(t1 != NULL && t1->tier0_origin == vs);
      CHECK(t1->variants[0].b.info.has_preamble);
      CHECK(t1->variants[0].b.info.agx3_preamble_hoistable);
      CHECK(t1->variants[0].preamble_nir != NULL);
      CHECK(t1->variants[0].preamble_nir_size > 0);
      CHECK(t1->variants[0].agx3_vdm_state_update_no_cprog.source_layout ==
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT);

      /* Warm Tier-0 binary deserialization upgrade from disk cache. */
      struct blob_reader reader;
      blob_reader_init(&reader, tier0_blob.data, tier0_blob.size);
      struct vk_shader *vk_deser = NULL;
      CHECK(hk_device_shader_ops.deserialize(
               &f.dev->vk, &reader, hk_shader_binary_version(f.pdev->dev.chip),
               &f.dev->vk.alloc, &vk_deser) == VK_SUCCESS &&
            vk_deser != NULL);
      blob_finish(&tier0_blob);

      struct hk_api_shader *vs_rt =
         container_of(vk_deser, struct hk_api_shader, vk);
      CHECK(!vs_rt->is_tier0);
      CHECK(vs_rt->variants[0].preamble_nir != NULL);
      CHECK(vs_rt->variants[0].preamble_nir_size ==
            t1->variants[0].preamble_nir_size);
      CHECK(!memcmp(vs_rt->variants[0].preamble_nir,
                    t1->variants[0].preamble_nir,
                    t1->variants[0].preamble_nir_size));
      CHECK(vs_rt->variants[0].agx3_vdm_state_update_no_cprog.source_layout ==
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT);
      CHECK(hk_shader_get_preamble_cs(f.dev, &vs_rt->variants[0]) != NULL);

      /* Warm compile hit directly via hk_tier1_variant_load(). */
      struct hk_api_shader *vs_warm = compile_stage_via_ops(
         &f, MESA_SHADER_VERTEX, build_big_preamble_vs(vs_opts, 61),
         VK_SHADER_STAGE_FRAGMENT_BIT, NULL, NULL);
      CHECK(!vs_warm->is_tier0);
      CHECK(vs_warm->variants[0].preamble_nir != NULL);
      CHECK(vs_warm->variants[0].preamble_nir_size ==
            t1->variants[0].preamble_nir_size);
      CHECK(!memcmp(vs_warm->variants[0].preamble_nir,
                    t1->variants[0].preamble_nir,
                    t1->variants[0].preamble_nir_size));
      CHECK(vs_warm->variants[0].agx3_vdm_state_update_no_cprog.source_layout ==
            AGX_VDM_STATE_UPDATE_SOURCE_LAYOUT_AGX3_VERTEX_PROGRAM_VARIANT);
      CHECK(hk_shader_get_preamble_cs(f.dev, &vs_warm->variants[0]) != NULL);

      hk_api_shader_destroy(&f.dev->vk, &vs_warm->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs_rt->vk, &f.dev->vk.alloc);
      hk_api_shader_destroy(&f.dev->vk, &vs->vk, &f.dev->vk.alloc);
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
   printf("PASS hk_shader_opt_flags\n");
   return 0;
}
