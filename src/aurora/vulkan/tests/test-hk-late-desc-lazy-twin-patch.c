/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify late-sampled-descriptor (UPDATE_AFTER_BIND / VK_EXT_descriptor_buffer)
 * lazy custom-border and image-view minLod twin compilation plus submit-time
 * command-buffer patching across AGX2 (G14G), native AGX3 (G17P), and M5 (G17S):
 *
 *  1. Before any custom-border sampler or minLod > base image view exists,
 *     late-descriptor CS/VS/FS shaders compile the fast non-emulating twin
 *     (late_desc_lazy_twin == true, zero border/minLod instruction bloat).
 *  2. Recording direct + indirect compute dispatches (including G17P fast
 *     direct-dispatch inline path) BEFORE flipping border_emulation /
 *     min_lod_emulation_mask records exact CDM patch sites; submit-time
 *     hk_submit_patch_lazy_twin_sites() is a no-op until a flag flips, then
 *     cleanly patches every recorded CDM record to the emulating twin's new
 *     program VA / USC address while preserving indirect mode/address words.
 *  3. Simultaneous-use double submit is idempotent (no second patch / pack_gen
 *     bump), and incremental border -> border+minLod upgrades patch cleanly.
 *  4. Graphics VS (AGX2_VDM_VS, AGX3_VDM_VS) and FS (LEGACY_PPP_FS,
 *     HAL200_PPP_FS, HAL300_PPP_FS) patch sites upgrade cleanly on flip.
 *  5. Edge cases: alias_host_wait (vkCmdWaitEvents) eager full patch,
 *     hk_cs_merge_cdm_until() CDM patch-site relocation, and
 *     hk_api_shader_destroy() refcount safety (zero UAF).
 *  6. A patched graphics program loads what the recorded one did, into the
 *     same uniforms: the ray query block of vertex and fragment shaders with
 *     Gen1 native ray queries, the texture and sampler heap pointers, and the
 *     draw parameters. The uniforms of the epilog, the table of spilled render
 *     targets and the blend constants, follow those of the twin instead, which
 *     can have more than the recorded shader.
 *  7. A vertex shader with ray queries that needs all uniform ranges of a
 *     launch records and patches.
 *  8. A patched compute launch with Gen1 native ray queries loads the ray query
 *     block that was uploaded for it, whether it was recorded by a direct or an
 *     indirect dispatch or as a trace-rays template.
 *  9. Indirect dispatches of such a compute shader batch like any others on
 *     native AGX3, and the launches of a batch are patched one by one. The
 *     images they write are flushed before a later dispatch reads them. This
 *     is a test of its own, hk_batch_indirect_late_lazy, which runs this
 *     program with the argument "batched_indirect".
 * 10. A shader that only reads its late-bound texel buffers as floats records
 *     no patch sites. Its indirect dispatches batch, its indirect multi-draws
 *     take the fast loop, and it switches to the twin at the next dispatch.
 */

#undef NDEBUG
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "aurora/compiler/agx3_compute_program.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/genxml/agx3_cmdstream.h"
#include "aurora/lib/agx3_cdm_direct_launch_semantic_core.h"
#include "aurora/lib/agx3_compute_program_core.h"
#include "aurora/lib/agx_device.h"
#include "aurora/lib/agx_ppp_hal200_graphics_core.h"
#include "aurora/lib/agx_ppp_hal300_graphics_core.h"
#include "aurora/lib/agx_vdm_state_core.h"
#include "aurora/vulkan/hk_cmd_buffer.h"
#include "aurora/vulkan/hk_cmd_pool.h"
#include "aurora/vulkan/hk_descriptor_set.h"
#include "aurora/vulkan/hk_descriptor_set_layout.h"
#include "aurora/vulkan/hk_device.h"
#include "aurora/vulkan/hk_entrypoints.h"
#include "aurora/vulkan/hk_nir_vertex_preamble.h"
#include "aurora/vulkan/hk_image_view.h"
#include "aurora/vulkan/hk_instance.h"
#include "aurora/vulkan/hk_nir_lower_image_view_min_lod.h"
#include "aurora/vulkan/hk_physical_device.h"
#include "aurora/vulkan/hk_queue.h"
#include "aurora/vulkan/hk_shader.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_builder.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);       \
         abort();                                                              \
      }                                                                        \
   } while (0)

struct fake_bo_slot {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_bo_slot fake_bos[512];
static unsigned fake_bo_next;

static void
free_fake_bos(void)
{
   for (unsigned i = 0; i < fake_bo_next; ++i) {
      free(fake_bos[i].data);
      fake_bos[i].data = NULL;
   }
   fake_bo_next = 0;
}

static struct agx_bo *
alloc_fake_bo(struct agx_device *dev, size_t size, enum agx_bo_flags flags)
{
   CHECK(fake_bo_next < ARRAY_SIZE(fake_bos));
   const size_t alloc_size = size ? ALIGN_POT(size, 4096) : 4096;
   struct fake_bo_slot *slot = &fake_bos[fake_bo_next++];
   memset(slot, 0, sizeof(*slot));
   slot->data = calloc(1, alloc_size);
   CHECK(slot->data);
   /* Keep LOW_VA / USC BOs within 32-bit offset from shader_base so both AGX2
    * agx_usc_addr() and AGX3 48-bit Ioto VAs stay valid. */
   const uint64_t base =
      (flags & (AGX_BO_LOW_VA | AGX_BO_EXEC)) ? dev->shader_base
                                              : dev->shader_base + 0x20000000ull;
   slot->va.addr = base + 0x100000ull + (uint64_t)fake_bo_next * 0x40000ull;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   slot->bo.flags = flags;
   /* Hold a fixture reference until free_fake_bos() releases storage. */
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
   return alloc_fake_bo(&dev->dev, size, AGX_BO_EXEC | AGX_BO_LOW_VA);
}

struct agx_bo *
__wrap_agx_bo_create(struct agx_device *dev, unsigned size, unsigned align,
                     enum agx_bo_flags flags, const char *label)
{
   (void)align;
   (void)label;
   return alloc_fake_bo(dev, size, flags);
}

VkResult
__wrap_hk_device_ensure_geometry_heap(struct hk_device *dev)
{
   (void)dev;
   return VK_SUCCESS;
}

/* The fragment program that the draw-time link merged, while asked for. */
static bool capture_merged_fs;
static nir_shader *merged_fs;
static bool merged_compiled;

bool __real_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);
bool __wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                                   struct agx_shader_part *out);

bool
__wrap_agx_compile_shader_nir(nir_shader *nir, struct agx_shader_key *key,
                              struct agx_shader_part *out)
{
   const bool capture =
      capture_merged_fs && nir->info.stage == MESA_SHADER_FRAGMENT;
   if (capture) {
      CHECK(!merged_fs && key->fs.reads_own_zs);
      merged_fs = nir_shader_clone(NULL, nir);
   }
   const bool compiled = __real_agx_compile_shader_nir(nir, key, out);
   if (capture) {
      merged_compiled = compiled;
   }
   return compiled;
}

/* What the last generated vertex [0] and fragment [1] programs load. */
static struct captured_ranges {
   struct agx3_ioto_uniform_range ranges[HK_AGX3_G17P_GRAPHICS_MAX_RANGES];
   size_t count;
   unsigned builds;
   bool independent;
} captured[2];

bool __real_hk_agx3_g17p_graphics_program_template_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program);
bool __wrap_hk_agx3_g17p_graphics_program_template_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program);

bool __real_hk_agx3_g17g_basic_graphics_program_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct hk_agx3_g17p_graphics_program *program);
bool __wrap_hk_agx3_g17g_basic_graphics_program_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct hk_agx3_g17p_graphics_program *program);
bool __real_hk_agx3_g18g_graphics_program_template_generate(
   const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program);
bool __wrap_hk_agx3_g18g_graphics_program_template_generate(
   const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program);

static bool
base_groups_all_distinct(const uint8_t *base_groups, size_t count)
{
   if (!base_groups || !count)
      return false;
   for (size_t i = 0; i < count; ++i) {
      for (size_t j = i + 1; j < count; ++j) {
         if (base_groups[i] == base_groups[j])
            return false;
      }
   }
   return true;
}

static void
capture_ranges(const struct hk_agx3_g17p_graphics_program_desc *desc)
{
   struct captured_ranges *c = &captured[desc->fragment];
   CHECK(desc->uniform_range_count <= ARRAY_SIZE(c->ranges));
   c->count = desc->uniform_range_count;
   c->builds++;
   c->independent =
      desc->patchable ||
      base_groups_all_distinct(desc->base_groups, desc->uniform_range_count);
   memcpy(c->ranges, desc->uniform_ranges, c->count * sizeof(c->ranges[0]));
}

bool
__wrap_hk_agx3_g17p_graphics_program_template_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program)
{
   capture_ranges(desc);
   return __real_hk_agx3_g17p_graphics_program_template_generate(chip, desc,
                                                                 program);
}

/* G18G records its programs with the template and patches in twins' programs
 * with the basic generator. */
bool
__wrap_hk_agx3_g17g_basic_graphics_program_generate(
   enum agx_chip chip, const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct hk_agx3_g17p_graphics_program *program)
{
   capture_ranges(desc);
   return __real_hk_agx3_g17g_basic_graphics_program_generate(chip, desc,
                                                              program);
}

bool
__wrap_hk_agx3_g18g_graphics_program_template_generate(
   const struct hk_agx3_g17p_graphics_program_desc *desc,
   struct agx3_g17p_graphics_program_template *program)
{
   capture_ranges(desc);
   return __real_hk_agx3_g18g_graphics_program_template_generate(desc, program);
}

/* The ray query blocks that compute launches uploaded, and what the compute
 * programs generated since the last reset load. */
static struct {
   struct agx3_ioto_uniform_range blocks[8];
   unsigned block_count;
   struct captured_ranges programs[8];
   uint64_t shader_vas[8];
   unsigned program_count;
} captured_compute;

static_assert(ARRAY_SIZE(captured_compute.programs[0].ranges) >=
                 HK_G17P_COMPUTE_MAX_RANGES,
              "a compute program's ranges fit");

bool __real_agx3_g17p_compute_program_generate(
   enum agx_chip chip, const struct agx3_g17p_compute_program_desc *desc,
   struct agx3_g17p_compute_program *program);
bool __wrap_agx3_g17p_compute_program_generate(
   enum agx_chip chip, const struct agx3_g17p_compute_program_desc *desc,
   struct agx3_g17p_compute_program *program);
bool __real_hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd,
                                          uint32_t *context,
                                          unsigned context_words, bool profile,
                                          bool candidates,
                                          struct agx3_ioto_uniform_range *range);
bool __wrap_hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd,
                                          uint32_t *context,
                                          unsigned context_words, bool profile,
                                          bool candidates,
                                          struct agx3_ioto_uniform_range *range);

bool
__wrap_agx3_g17p_compute_program_generate(
   enum agx_chip chip, const struct agx3_g17p_compute_program_desc *desc,
   struct agx3_g17p_compute_program *program)
{
   if (captured_compute.program_count < ARRAY_SIZE(captured_compute.programs)) {
      captured_compute.shader_vas[captured_compute.program_count] =
         desc->shader_va;
      struct captured_ranges *c =
         &captured_compute.programs[captured_compute.program_count++];
      CHECK(desc->uniform_range_count <= ARRAY_SIZE(c->ranges));
      c->count = desc->uniform_range_count;
      c->independent = desc->patchable;
      memcpy(c->ranges, desc->uniform_ranges, c->count * sizeof(c->ranges[0]));
   }
   return __real_agx3_g17p_compute_program_generate(chip, desc, program);
}

bool
__wrap_hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd,
                                     uint32_t *context, unsigned context_words,
                                     bool profile, bool candidates,
                                     struct agx3_ioto_uniform_range *range)
{
   if (!__real_hk_gen1_upload_rq_uniforms_ex(cmd, context, context_words,
                                             profile, candidates, range))
      return false;
   if (captured_compute.block_count < ARRAY_SIZE(captured_compute.blocks))
      captured_compute.blocks[captured_compute.block_count++] = *range;
   return true;
}

/* A layout with one binding for each of `types`. */
static struct hk_descriptor_set_layout *
create_late_layout_bindings(struct hk_physical_device *pdev,
                            const VkDescriptorType *types, uint32_t count,
                            VkDescriptorSetLayoutCreateFlags set_flags,
                            VkDescriptorBindingFlags binding_flags)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + count * sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   layout->vk.flags = set_flags;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = count;
   layout->has_update_after_bind = binding_flags != 0;
   uint32_t size = 0;
   for (uint32_t i = 0; i < count; ++i) {
      uint32_t stride = 0, alignment = 0;
      hk_descriptor_stride_align_for_type(pdev, types[i], NULL, &stride,
                                          &alignment);
      CHECK(stride > 0 && alignment > 0);
      const uint32_t offset = ALIGN_POT(size, alignment);
      layout->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = types[i],
         .flags = binding_flags,
         .array_size = 1,
         .offset = offset,
         .stride = stride,
      };
      size = offset + stride;
   }
   layout->non_variable_descriptor_buffer_size = size;
   layout->max_buffer_size = size;
   return layout;
}

static struct hk_descriptor_set_layout *
create_late_layout(struct hk_physical_device *pdev, VkDescriptorType type,
                   VkDescriptorSetLayoutCreateFlags set_flags,
                   VkDescriptorBindingFlags binding_flags)
{
   return create_late_layout_bindings(pdev, &type, 1, set_flags, binding_flags);
}

static struct hk_descriptor_set_layout *
create_late_sampler_layout(struct hk_physical_device *pdev,
                           VkDescriptorSetLayoutCreateFlags set_flags,
                           VkDescriptorBindingFlags binding_flags)
{
   return create_late_layout(pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                             set_flags, binding_flags);
}

static nir_shader *
build_sampled_2d_compute_shader_wg(uint16_t wg_x, uint16_t wg_y, uint16_t wg_z)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late desc lazy twin cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = wg_x;
   b.shader->info.workgroup_size[1] = wg_y;
   b.shader->info.workgroup_size[2] = wg_z;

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

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *addr = nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)), 1);
   return b.shader;
}

static nir_shader *
build_sampled_2d_compute_shader(void)
{
   return build_sampled_2d_compute_shader_wg(32, 1, 1);
}

static nir_shader *
build_sampled_2d_vertex_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "late desc lazy twin vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "vs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, vid, vid)), 0.125f);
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

   nir_store_var(&b, pos, &txl->def, 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_2d_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "late desc lazy twin fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_trim_vector(&b, fc, 2), 0.015625f);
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

   nir_store_var(&b, out, &txl->def, 0xf);
   return b.shader;
}

/* Fetch from the uniform texel buffer at binding 0. */
static nir_def *
fetch_texel_buffer(nir_builder *b, enum glsl_base_type base_type,
                   nir_def *coord)
{
   nir_variable *var = nir_variable_create(
      b->shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, base_type),
      "texel_buffer");
   var->data.descriptor_set = 0;
   var->data.binding = 0;

   nir_deref_instr *deref = nir_build_deref_var(b, var);
   nir_tex_instr *txf = nir_tex_instr_create(b->shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type =
      base_type == GLSL_TYPE_FLOAT ? nir_type_float32 : nir_type_uint32;
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(b, &txf->instr);
   return &txf->def;
}

static nir_shader *
build_texel_buffer_vertex_shader(enum glsl_base_type base_type)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "late desc texel buffer vs");
   b.shader->info.internal = false;
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *texel = fetch_texel_buffer(&b, base_type, nir_load_vertex_id(&b));
   nir_store_var(&b, pos,
                 base_type == GLSL_TYPE_FLOAT ? texel : nir_u2f32(&b, texel),
                 0xf);
   return b.shader;
}

static struct hk_api_shader *
compile_stage(struct hk_device *dev, mesa_shader_stage stage, nir_shader *nir,
              uint32_t set_layout_count,
              struct vk_descriptor_set_layout *const *set_layouts)
{
   struct vk_shader_compile_info info = {
      .stage = stage,
      .next_stage_mask =
         stage == MESA_SHADER_VERTEX ? VK_SHADER_STAGE_FRAGMENT_BIT : 0,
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

struct patch_fixture {
   struct hk_instance inst;
   struct hk_physical_device pdev;
   struct hk_device dev;
   struct hk_cmd_pool pool;
   struct hk_cmd_buffer cmd;
   struct agx_bo *sampler_bo;
   struct agx_bo *ioto_bo;
   struct agx_bo *main_bo;
   struct agx_bo *root_bo;
   struct agx_bo *usc_bo;
   struct agx_bo *cdm_bo;
   struct agx_bo *vdm_bo;
   struct hk_cs cs;
   struct hk_cs gfx_cs;
};

static void
fixture_init(struct patch_fixture *f, enum agx_chip chip)
{
   memset(f, 0, sizeof(*f));
   const uint64_t shader_base = UINT64_C(0x1000000000);

   vk_object_base_init(NULL, &f->inst.vk.base, VK_OBJECT_TYPE_INSTANCE);
   f->inst.vk.base.client_visible = true;
   f->inst.vk.app_info.api_version = VK_API_VERSION_1_4;
   f->inst.vk.alloc = *vk_default_allocator();
   f->inst.drirc.misc.image_view_min_lod = true;
   list_inithead(&f->inst.vk.debug_utils.callbacks);
   list_inithead(&f->inst.vk.debug_utils.instance_callbacks);
   list_inithead(&f->inst.vk.debug_report.callbacks);
   mtx_init(&f->inst.vk.debug_utils.callbacks_mutex, mtx_plain);

   vk_object_base_init(NULL, &f->pdev.vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   f->pdev.vk.instance = &f->inst.vk;
   f->pdev.dev.chip = chip;
   f->pdev.dev.fd = -1;
   f->pdev.dev.shader_base = shader_base;
   f->pdev.dev.params.num_clusters_total = 1;
   f->pdev.dev.params.num_cores_per_cluster = 10;
   f->pdev.dev.params.core_masks[0] = 0x3ff;
   if (agx_chip_g17_m5(chip)) {
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_RESOURCES |
                                     DRM_ASAHI_FEATURE_RENDER_RESOURCES |
                                     DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   }
   if (agx_chip_is_agx3d(chip)) {
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES |
                                     DRM_ASAHI_FEATURE_G18_GRAPHICS_SCRATCH;
   }
   if (agx_chip_native_g15(chip))
      f->pdev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   f->pdev.vk.properties.subgroupSize = 32;
   f->pdev.vk.properties.minSubgroupSize = 32;
   f->pdev.vk.properties.maxSubgroupSize = 32;
   f->pdev.vk.properties.subgroupSupportedOperations = 0x1ff;
   f->pdev.vk.properties.subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT |
      VK_SHADER_STAGE_FRAGMENT_BIT;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[0] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[1] = 1024;
   f->pdev.vk.properties.maxComputeWorkGroupSize[2] = 1024;
   f->pdev.vk.properties.maxComputeSharedMemorySize = 32768;
   memset(&f->pdev.vk.supported_features, 1,
          sizeof(f->pdev.vk.supported_features));
   memset(&f->pdev.vk.supported_extensions, 1,
          sizeof(f->pdev.vk.supported_extensions));

   vk_object_base_init(&f->dev.vk, &f->dev.vk.base, VK_OBJECT_TYPE_DEVICE);
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.shader_ops = &hk_device_shader_ops;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.vk.robustness_state = vk_robustness_disabled;
   f->dev.vk.enabled_features.customBorderColors = true;
   f->dev.vk.enabled_features.customBorderColorWithoutFormat = true;
   f->dev.vk.enabled_features.minLod = true;
   f->dev.vk.enabled_features.descriptorBuffer = true;
   f->dev.vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
      true;
   f->dev.dev = f->pdev.dev;
   simple_mtx_init(&f->dev.dev.bo_map_lock, mtx_plain);
   simple_mtx_init(&f->dev.dev.bo_mmap_lock, mtx_plain);
   simple_mtx_init(&f->dev.scratch.lock, mtx_plain);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.vs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.fs);
   agx_scratch_init(&f->dev.dev, &f->dev.scratch.cs);
   simple_mtx_init(&f->dev.lazy_twin_patch_lock, mtx_plain);
   u_rwlock_init(&f->dev.host_alias.patch_lock);
   CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);
   hk_cmd_pending_init(&f->dev);

   f->sampler_bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   f->dev.sampled_images.base_va = UINT64_C(0x71000000);
   f->dev.samplers.table.bo = f->sampler_bo;
   f->dev.rodata.indexed_heap_pointers = UINT64_C(0x72000000);

   f->pool.vk.base.device = &f->dev.vk;
   f->pool.vk.alloc = *vk_default_allocator();
   for (unsigned t = 0; t < HK_CMD_BO_TYPE_COUNT; ++t) {
      list_inithead(&f->pool.free_bos[t]);
      for (unsigned b = 0; b < HK_CMD_SPAN_BUCKET_COUNT; ++b)
         list_inithead(&f->pool.free_spans[t][b]);
   }
   list_inithead(&f->pool.free_ioto_spans);
   list_inithead(&f->pool.free_vdm_spans);
   list_inithead(&f->pool.free_cs);

   vk_object_base_init(&f->dev.vk, &f->cmd.vk.base,
                       VK_OBJECT_TYPE_COMMAND_BUFFER);
   f->cmd.vk.pool = &f->pool.vk;
   f->cmd.vk.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
   f->dev.next_pack_gen = 1;
   f->cmd.pack_gen = 1;
   f->cmd.vk.dynamic_graphics_state.vi = &f->cmd.state.gfx._dynamic_vi;
   f->cmd.vk.dynamic_graphics_state.ms.sample_locations =
      &f->cmd.state.gfx._dynamic_sl;
   f->cmd.vk.dynamic_graphics_state.ms.rasterization_samples = 1;
   list_inithead(&f->cmd.uploader.main.bos);
   list_inithead(&f->cmd.uploader.usc.bos);
   list_inithead(&f->cmd.uploader.root.bos);
   list_inithead(&f->cmd.vdm_allocations);
   list_inithead(&f->cmd.control_streams);
   util_dynarray_init(&f->cmd.large_bos, NULL);
   util_dynarray_init(&f->cmd.alias_sites, NULL);
   util_dynarray_init(&f->cmd.sparse_sites, NULL);
   f->cmd.lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   util_dynarray_init(&f->cmd.lazy_twin_bos, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_border_uab_sets, NULL);
   util_dynarray_init(&f->cmd.lazy_twin_minmax_uab_sets, NULL);

   f->ioto_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->main_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->root_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->usc_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->cdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   f->vdm_bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);

   f->cmd.ioto = (struct hk_ioto_arena){
      .bo = f->ioto_bo,
      .map = f->ioto_bo->_map,
      .base = f->ioto_bo->va->addr,
      .capacity = f->ioto_bo->size,
   };
   f->cmd.uploader.main = (struct hk_uploader){
      .map = f->main_bo->_map,
      .base = f->main_bo->va->addr,
      .capacity = f->main_bo->size,
   };
   list_inithead(&f->cmd.uploader.main.bos);
   f->cmd.uploader.root = (struct hk_uploader){
      .map = f->root_bo->_map,
      .base = f->root_bo->va->addr,
      .capacity = f->root_bo->size,
   };
   list_inithead(&f->cmd.uploader.root.bos);
   f->cmd.uploader.usc = (struct hk_uploader){
      .map = f->usc_bo->_map,
      .base = f->usc_bo->va->addr,
      .capacity = f->usc_bo->size,
   };
   list_inithead(&f->cmd.uploader.usc.bos);

   f->cs.cmd = &f->cmd;
   f->cs.type = HK_CS_CDM;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cdm_bo->_map;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   util_dynarray_init(&f->cs.compute_resources, NULL);
   util_dynarray_init(&f->cs.pending_indirect, NULL);
   list_addtail(&f->cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.cs = &f->cs;

   f->gfx_cs.cmd = &f->cmd;
   f->gfx_cs.type = HK_CS_VDM;
   f->gfx_cs.start = f->vdm_bo->_map;
   f->gfx_cs.current = f->vdm_bo->_map;
   f->gfx_cs.end = (uint8_t *)f->vdm_bo->_map + f->vdm_bo->size;
   f->gfx_cs.chunk.cpu = f->vdm_bo->_map;
   f->gfx_cs.chunk.gpu = f->vdm_bo->va->addr;
   util_dynarray_init(&f->gfx_cs.render_resources, NULL);
   list_addtail(&f->gfx_cs.node, &f->cmd.control_streams);
   f->cmd.current_cs.gfx = &f->gfx_cs;
}

static void
fixture_finish(struct patch_fixture *f)
{
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   free(f->cmd.lazy_twin_sites.chunks);
   f->cmd.lazy_twin_sites = (struct hk_lazy_twin_site_store){0};
   for (uint32_t i = 0; i < f->pool.num_free_lazy_twin_chunks; ++i) {
      free(f->pool.free_lazy_twin_chunks[i]);
      f->pool.free_lazy_twin_chunks[i] = NULL;
   }
   f->pool.num_free_lazy_twin_chunks = 0;
   util_dynarray_fini(&f->cmd.lazy_twin_refs);
   util_dynarray_fini(&f->cmd.lazy_twin_bos);
   util_dynarray_fini(&f->cmd.lazy_twin_border_uab_sets);
   util_dynarray_fini(&f->cmd.lazy_twin_minmax_uab_sets);
   util_dynarray_fini(&f->cmd.alias_sites);
   util_dynarray_fini(&f->cmd.sparse_sites);
   hk_gfx_free_caches(&f->cmd.state.gfx);
   util_dynarray_fini(&f->cmd.large_bos);
   util_dynarray_fini(&f->cs.compute_resources);
   util_dynarray_fini(&f->cs.pending_indirect);
   util_dynarray_fini(&f->gfx_cs.render_resources);
   hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
   u_rwlock_destroy(&f->dev.host_alias.patch_lock);
   simple_mtx_destroy(&f->dev.lazy_twin_patch_lock);
   simple_mtx_destroy(&f->dev.scratch.lock);
   simple_mtx_destroy(&f->dev.dev.bo_map_lock);
   simple_mtx_destroy(&f->dev.dev.bo_mmap_lock);
   mtx_destroy(&f->inst.vk.debug_utils.callbacks_mutex);
   free_fake_bos();
}

/* Move a stream twice, with another stream's sites interleaved in the
 * command buffer. The first merge folds a leading barrier, the second has
 * to find both the original and the inherited sites after array growth. */
static void
test_nested_cdm_site_moves(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17S);
   struct hk_lazy_twin_ref *ref = hk_lazy_twin_ref_create(NULL);
   CHECK(ref);

   uint8_t bytes[3][HK_CS_SPACE_PADDING + 256] = {0};
   struct hk_cs streams[3] = {0};
   for (unsigned i = 0; i < ARRAY_SIZE(streams); i++) {
      streams[i].cmd = &f->cmd;
      streams[i].type = HK_CS_CDM;
      streams[i].start = bytes[i];
      streams[i].current = bytes[i] + 64;
      streams[i].end = bytes[i] + sizeof(bytes[i]);
   }
   const size_t skip = AGX3_CDM_BARRIER_SIZE;
   streams[0].strong_flush_end = streams[0].current;
   streams[1].leading_barrier_end = bytes[1] + skip;

   struct hk_lazy_twin_site site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
      .ref = ref,
      .needs_border = true,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(streams); i++) {
      site.cs = &streams[i];
      site.record = bytes[i] + 16;
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   }
   site.cs = &streams[1];
   site.record = bytes[1] + 32;
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   CHECK(hk_cs_merge_cdm(&streams[0], &streams[1]));
   CHECK(streams[0].lazy_twin_sites == 3);

   site.kind = HK_LAZY_TWIN_SITE_HAL300_PPP_FS;
   site.cs = &f->gfx_cs;
   site.record = f->gfx_cs.start;
   for (unsigned i = 0; i < 64; i++)
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);

   uint8_t *dst = f->cs.current;
   CHECK(hk_cs_merge_cdm(&f->cs, &streams[0]));
   CHECK(f->cs.lazy_twin_sites == 3);
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(sites[0].cs == &f->cs && sites[0].record == dst + 16);
   CHECK(sites[1].cs == &f->cs && sites[1].record == dst + 64 + 16 - skip);
   CHECK(sites[2].cs == &streams[2] && sites[2].record == bytes[2] + 16);
   CHECK(sites[3].cs == &f->cs && sites[3].record == dst + 64 + 32 - skip);
   CHECK(sites[4].cs == &f->gfx_cs && sites[4].record == f->gfx_cs.start);

   hk_lazy_twin_ref_unref(ref);
   fixture_finish(f);
   free(f);
}

static uint64_t
decode_agx3_cdm_program_va(const uint8_t *rec)
{
   uint32_t w1, w2;
   memcpy(&w1, rec + 4, 4);
   memcpy(&w2, rec + 8, 4);
   w1 = util_le32_to_cpu(w1);
   w2 = util_le32_to_cpu(w2);
   return (((uint64_t)(w1 >> 22) & 0x3ffu) << 38) | ((uint64_t)w2 << 6);
}

static void
test_compute_end_to_end(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* Reference eager compile with both border and minLod active. */
   f->inst.drirc.performance.assume_border_emulation = true;
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *eager = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   const unsigned eager_instrs = hk_only_variant(eager)->b.info.stats.instrs;

   /* Compile with device flags = 0: must get fast non-emulating lazy twin. */
   f->inst.drirc.performance.assume_border_emulation = false;
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   const unsigned fast_instrs = hk_only_variant(cs_api)->b.info.stats.instrs;
   CHECK(cs_api->late_desc_lazy_twin);
   CHECK(cs_api->lazy_twin_ref != NULL);
   const uint32_t idle_refs = p_atomic_read(&cs_api->lazy_twin_ref->refcnt);
   CHECK(cs_api->border_source != NULL);
   CHECK(cs_api->min_lod_source != NULL);
   CHECK(!cs_api->border_emulating && !cs_api->min_lod_emulating);
   CHECK(fast_instrs < eager_instrs);

   /* Bind shader + descriptor set buffer address and record TWO direct
    * dispatches (exercising steady-state fast direct dispatch on G17P) plus
    * an indirect dispatch BEFORE any custom-border sampler or minLod view. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 8, 1, 1);

   /* Also record an indirect dispatch (local mode so G17P doesn't need a
    * precompiled grid helper shader in this standalone fixture). */
   struct agx_grid ind = {
      .mode = AGX_CDM_MODE_INDIRECT_LOCAL,
      .ptr = UINT64_C(0x76000000),
   };
   struct hk_shader *cs_s = hk_only_variant(cs_api);
   struct agx_workgroup wg =
      agx_workgroup(cs_s->b.info.workgroup_size[0],
                    cs_s->b.info.workgroup_size[1],
                    cs_s->b.info.workgroup_size[2]);
   if (agx_chip_g17_m5(chip)) {
      hk_dispatch_m5_native(&f->cmd, &f->cs, cs_s, ind, wg);
   } else if (agx_chip_is_agx3d(chip)) {
      hk_dispatch_g17g_native(&f->cmd, &f->cs, cs_s, ind, wg);
      CHECK(!f->cs.g18_dispatch_sealed);
      CHECK(f->cs.stats.cmds == 3);
      CHECK((f->cs.g18_compute_resources.flags & ((1u << 0) | (1u << 3))) ==
            ((1u << 0) | (1u << 3)));
      CHECK(f->cs.g18_compute_resources.local_size[0] == 0 &&
            f->cs.g18_compute_resources.local_size[1] == 0 &&
            f->cs.g18_compute_resources.local_size[2] == 0);
   } else if (agx_chip_native_agx3(chip)) {
      hk_dispatch_g17p_native(&f->cmd, &f->cs, cs_s, ind, wg);
   } else {
      f->cs.last_agx2_cdm_launch = NULL;
      hk_dispatch_with_local_size(&f->cmd, &f->cs, cs_s, ind, wg);
      CHECK(f->cs.last_agx2_cdm_launch != NULL);
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX2_CDM,
         .ref = cs_api->lazy_twin_ref,
         .cs = &f->cs,
         .record = f->cs.last_agx2_cdm_launch,
         .needs_border = true,
         .min_lod_unemulated_mask =
            cs_api->min_lod_candidate_mask & ~cs_api->min_lod_emulated_mask,
         .root_gpu = f->cmd.state.cs.descriptors.uploaded_root.gpu,
         .root_cpu = f->cmd.state.cs.descriptors.uploaded_root.cpu,
         .root_size = f->cmd.state.cs.descriptors.uploaded_root_size,
         .comp = {
            .local_size = {wg.x, wg.y, wg.z},
            .cdm_mode = (uint8_t)ind.mode,
         },
      };
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   }

   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   const unsigned n_sites = hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites);
   CHECK(n_sites == 3);
   CHECK(f->cs.lazy_twin_sites == 3);
   /* The command buffer has one reference for all three sites. */
   CHECK(util_dynarray_num_elements(&f->cmd.lazy_twin_refs,
                                    struct hk_lazy_twin_ref *) == 1);
   CHECK(p_atomic_read(&cs_api->lazy_twin_ref->refcnt) == idle_refs + 1);
   CHECK(f->cmd.lazy_twin_needs_border);
   CHECK((f->cmd.lazy_twin_min_lod_mask & min_lod_2d_float) != 0);

   struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   uint8_t before[3][40];
   for (unsigned i = 0; i < 3; ++i)
      memcpy(before[i], sites[i].record, 40);

   /* Submitting before any custom-border sampler or minLod view is a no-op. */
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(memcmp(before[i], sites[i].record, 40) == 0);

   /* Simulate vkCreateSampler(CUSTOM_BORDER) AFTER CB recording. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) == 0);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   CHECK(f->cmd.lazy_twin_bos.size > 0);

   uint8_t after_border[3][40];
   for (unsigned i = 0; i < 3; ++i) {
      memcpy(after_border[i], sites[i].record, 40);
      if (agx_chip_is_agx2(chip)) {
         /* AGX2: word 1 (USC pipeline addr) must point to new patch BO. */
         CHECK(memcmp(before[i] + 4, after_border[i] + 4, 4) != 0);
      } else {
         /* AGX3/M5: decoded Ioto program VA must move to new patch BO. */
         const uint64_t va_before = decode_agx3_cdm_program_va(before[i]);
         const uint64_t va_after = decode_agx3_cdm_program_va(after_border[i]);
         CHECK(va_before != 0 && va_after != 0 && va_after != va_before);
         if (sites[i].kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT) {
            /* Mode bits (top 5 bits of word 0) and indirect pointer words 4..5
             * must remain intact. */
            uint32_t w0_b, w0_a;
            memcpy(&w0_b, before[i], 4);
            memcpy(&w0_a, after_border[i], 4);
            CHECK((util_le32_to_cpu(w0_b) & ~UINT32_C(0x07ffffff)) ==
                  (util_le32_to_cpu(w0_a) & ~UINT32_C(0x07ffffff)));
            CHECK(memcmp(before[i] + 16, after_border[i] + 16, 8) == 0);
         }
      }
   }

   /* Second submit of an already-patched CB is idempotent (no redundant
    * re-patch). */
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
   for (unsigned i = 0; i < 3; ++i)
      CHECK(memcmp(after_border[i], sites[i].record, 40) == 0);

   /* Later vkCreateImageView(minLod > 0) upgrades the already-patched CB. */
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK((p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) &
          min_lod_2d_float) == min_lod_2d_float);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
   for (unsigned i = 0; i < 3; ++i) {
      if (agx_chip_is_agx2(chip)) {
         CHECK(memcmp(after_border[i] + 4, sites[i].record + 4, 4) != 0);
      } else {
         CHECK(decode_agx3_cdm_program_va(after_border[i]) !=
               decode_agx3_cdm_program_va(sites[i].record));
      }
   }

   /* Verify the resolved border+minLod twin matches the eager instruction count. */
   struct hk_api_shader *resolved =
      hk_resolve_emulation_twin(&f->dev, cs_api, false);
   CHECK(resolved && resolved->border_emulating && resolved->min_lod_emulating);
   CHECK(hk_only_variant(resolved)->b.info.stats.instrs == eager_instrs);

   if (agx_chip_is_agx3d(chip)) {
      CHECK(f->cs.g18_compute_resources.version == 2);
      CHECK(f->cs.g18_compute_resources.registers_16 >=
            hk_only_variant(resolved)->only_linked->b.nr_gprs);
      CHECK((f->cs.g18_compute_resources.flags & ((1u << 0) | (1u << 3))) ==
            ((1u << 0) | (1u << 3)));
      CHECK(f->cs.g18_compute_resources.local_size[0] == 0 &&
            f->cs.g18_compute_resources.local_size[1] == 0 &&
            f->cs.g18_compute_resources.local_size[2] == 0);
   }

   fprintf(stderr,
           "chip %u CS late-desc lazy twin: fast=%u eager=%u (-%u instrs), "
           "patched 3 CDM sites OK\n",
           chip, fast_instrs, eager_instrs, eager_instrs - fast_instrs);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &eager->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_graphics_vs_fs_patching(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};
   const uint32_t min_lod_2d_float =
      HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT);

   /* Reference eager compiles. */
   f->inst.drirc.performance.assume_border_emulation = true;
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct hk_api_shader *vs_eager = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_eager = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   const unsigned vs_eager_instrs =
      vs_eager->variants[HK_VS_VARIANT_HW].b.info.stats.instrs;
   const unsigned fs_eager_instrs =
      hk_fs_variant(fs_eager, 1)->b.info.stats.instrs;

   /* Compile VS & FS with device flags = 0 -> fast non-emulating twins. */
   f->inst.drirc.performance.assume_border_emulation = false;
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   const unsigned vs_fast_instrs =
      vs_api->variants[HK_VS_VARIANT_HW].b.info.stats.instrs;
   const unsigned fs_fast_instrs =
      hk_fs_variant(fs_api, 1)->b.info.stats.instrs;
   CHECK(vs_api->late_desc_lazy_twin && vs_api->lazy_twin_ref);
   CHECK(vs_api->border_source && vs_api->min_lod_source);
   CHECK(vs_fast_instrs < vs_eager_instrs);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->lazy_twin_ref);
   CHECK(fs_api->border_source && fs_api->min_lod_source);
   CHECK(fs_fast_instrs < fs_eager_instrs);

   /* Upload a valid graphics root table. */
   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);

   /* Prepare initial VS and FS stream records and register patch sites. */
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));

   struct hk_lazy_twin_site vs_site = {
      .kind = agx_chip_is_agx2(chip) ? HK_LAZY_TWIN_SITE_AGX2_VDM_VS
                                     : HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .min_lod_unemulated_mask =
         vs_api->min_lod_candidate_mask & ~vs_api->min_lod_emulated_mask,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {
            .prolog = {
               .hw = true,
               .sw_index_size_B = 0,
            },
         },
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .provoking = 0,
         .primitive_id = false,
         .ordinary = true,
         .selector_valid = true,
         .selector = 0,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = agx_chip_is_agx2(chip)     ? HK_LAZY_TWIN_SITE_LEGACY_PPP_FS
            : agx_chip_hal300_path(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                         : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .min_lod_unemulated_mask =
         fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = {
            .prolog = {
               .api_sample_mask = 0xff,
               .nr_samples = agx_chip_agx3_path(chip) ? 1 : 0,
            },
            .epilog = {
               .link = hk_fs_variant(fs_api, 1)->info.fs.epilog_key,
               .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
               .blend = {.rt = {{
                  .colormask = 0xf,
                  .mode = agx_pack_blend_standard(
                     PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                     PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                     PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
               }}},
               .nr_samples = 1,
               .native_epilog = agx_chip_agx3_path(chip),
               .g17p_tile_formats = agx_chip_agx3_path(chip),
            },
         },
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
         .hal200_fields = {
            .resource_counts = 0,
            .varying_table = 0,
            .stage_program = f->dev.dev.shader_base + 0x10000,
            .stage_program_template = 0,
            .flags = 0,
         },
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   uint8_t vs_before[sizeof(vs_rec)];
   uint8_t fs_before[sizeof(fs_rec)];
   memcpy(vs_before, vs_rec, sizeof(vs_rec));
   memcpy(fs_before, fs_rec, sizeof(fs_rec));

   /* Flip border_emulation = 1 and min_lod_emulation_mask, then patch. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_2d_float);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   if (agx_chip_is_agx2(chip)) {
      CHECK(memcmp(vs_before, vs_rec, 8) != 0);
      CHECK(memcmp(fs_before, fs_rec, 8) != 0);
   } else if (agx_chip_hal300_path(chip)) {
      CHECK(memcmp(vs_before, vs_rec, AGX_VDM_STATE_UPDATE_LENGTH) != 0);
      /* HAL300 PPP: bytes 0..11 untouched, bytes 12..23 (staging + pair)
       * patched cleanly. */
      CHECK(memcmp(fs_before, fs_rec, 12) == 0);
      CHECK(memcmp(fs_before + 12, fs_rec + 12, 12) != 0);
      if (agx_chip_is_agx3d(chip)) {
         CHECK(f->gfx_cs.g18_render_resources.version == 1u);
         CHECK((f->gfx_cs.g18_render_resources.flags & 3u) == 3u);
         CHECK(f->gfx_cs.g18_render_resources.vertex_registers_16 > 0);
         CHECK(f->gfx_cs.g18_render_resources.fragment_registers_16 > 0);
      }
   } else {
      CHECK(memcmp(vs_before, vs_rec, AGX_VDM_STATE_UPDATE_LENGTH) != 0);
      CHECK(memcmp(fs_before, fs_rec, 28) != 0);
   }

   fprintf(stderr,
           "chip %u VS/FS late-desc lazy twin: VS %u->%u FS %u->%u, "
           "patched VDM+PPP OK\n",
           chip, vs_fast_instrs, vs_eager_instrs, fs_fast_instrs,
           fs_eager_instrs);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_eager->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_eager->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_edge_cases_g17p(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin && cs_api->lazy_twin_ref);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   /* 1. Test hk_cs_merge_cdm_until() moves patch sites to destination CS. */
   struct agx_bo *cdm_b_bo =
      alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs cs_b = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = cdm_b_bo->_map,
      .current = cdm_b_bo->_map,
      .end = (uint8_t *)cdm_b_bo->_map + cdm_b_bo->size,
      .chunk = {.cpu = cdm_b_bo->_map, .gpu = cdm_b_bo->va->addr},
   };
   util_dynarray_init(&cs_b.compute_resources, NULL);
   util_dynarray_init(&cs_b.pending_indirect, NULL);

   f->cmd.current_cs.cs = &cs_b;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(cs_b.lazy_twin_sites == 1);
   struct hk_lazy_twin_site *site =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(site->cs == &cs_b);
   void *old_rec = site->record;

   CHECK(hk_cs_merge_cdm_until(&f->cs, &cs_b, cs_b.current));
   CHECK(f->cs.lazy_twin_sites == 1);
   CHECK(site->cs == &f->cs);
   CHECK(site->record != old_rec);
   CHECK((uint8_t *)site->record >= (uint8_t *)f->cs.start &&
         (uint8_t *)site->record < (uint8_t *)f->cs.current);

   /* 1b. Test hk_cs_merge_cdm_until() jump branch retargets site->cs without
    * moving site->record, and updates a->lazy_twin_sites. */
   struct agx_bo *cdm_jump_bo =
      alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs cs_jump = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = cdm_jump_bo->_map,
      .current = cdm_jump_bo->_map,
      .end = (uint8_t *)cdm_jump_bo->_map + cdm_jump_bo->size,
      .chunk = {.cpu = cdm_jump_bo->_map, .gpu = cdm_jump_bo->va->addr},
      .addr = cdm_jump_bo->va->addr,
      .stream_linked = true,
   };
   util_dynarray_init(&cs_jump.compute_resources, NULL);
   util_dynarray_init(&cs_jump.pending_indirect, NULL);

   f->cmd.current_cs.cs = &cs_jump;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(cs_jump.lazy_twin_sites == 1);
   struct hk_lazy_twin_site *jump_site =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 1);
   CHECK(jump_site->cs == &cs_jump);
   void *jump_old_rec = jump_site->record;

   CHECK(hk_cs_merge_cdm_until(&f->cs, &cs_jump, cs_jump.current));
   CHECK(f->cs.stream_linked);
   CHECK(f->cs.lazy_twin_sites == 2);
   CHECK(jump_site->cs == &f->cs);
   CHECK(jump_site->record == jump_old_rec);

   /* 2. Test alias_host_wait eager full patch while device flags are still 0. */
   site = hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   const uint64_t va_before = decode_agx3_cdm_program_va(site->record);
   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(&f->cmd, true) == VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   CHECK(decode_agx3_cdm_program_va(site->record) != va_before);

   /* 2b. Test SIMULTANEOUS_USE CB eagerly patches at vkEndCommandBuffer() and
    * performs zero in-place patching at submit time. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.stream_linked = false;
   f->cs.start = f->cdm_bo->_map;
   f->cs.current = f->cdm_bo->_map;
   f->cs.end = (uint8_t *)f->cdm_bo->_map + f->cdm_bo->size;
   f->cs.chunk.cpu = f->cdm_bo->_map;
   f->cs.chunk.gpu = f->cdm_bo->va->addr;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.current_cs.gfx = NULL;
   f->cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   f->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 1);
   struct hk_lazy_twin_site *sim_site =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   const uint64_t sim_va_before = decode_agx3_cdm_program_va(sim_site->record);
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&f->cmd)) == VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   const uint64_t sim_va_after = decode_agx3_cdm_program_va(sim_site->record);
   CHECK(sim_va_after != 0 && sim_va_after != sim_va_before);

   uint8_t sim_rec_snapshot[40];
   memcpy(sim_rec_snapshot, sim_site->record, sizeof(sim_rec_snapshot));
   const uint32_t sim_gen = p_atomic_read(&f->cmd.pack_gen);
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   p_atomic_set(&f->pdev.min_lod_emulation_mask,
                HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT));
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == sim_gen);
   CHECK(memcmp(sim_rec_snapshot, sim_site->record, sizeof(sim_rec_snapshot)) ==
         0);

   /* 2c. Test cross-CB and cross-queue pending host-wait tracking forces full
    * patch until the host-wait submission's timeline point is signalled. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.border_desc_buffer_used, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.usage_flags = 0;
   f->cmd.state.alias_host_wait = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   struct hk_queue q = {0};
   struct hk_queue q_other = {0};
   list_inithead(&f->dev.vk.queues);
   list_addtail(&q.vk.link, &f->dev.vk.queues);
   list_addtail(&q_other.vk.link, &f->dev.vk.queues);
   p_atomic_set(&q.drm.signalled_value, 3);
   p_atomic_set(&q.drm.pending_host_wait_point, 5);
   CHECK(hk_queue_has_pending_host_wait(&f->dev, &q));
   CHECK(hk_queue_has_pending_host_wait(&f->dev, &q_other));
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, true) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);
   hk_queue_note_signalled(&q, 5);
   CHECK(!hk_queue_has_pending_host_wait(&f->dev, &q_other));
   CHECK(!hk_queue_has_pending_host_wait(&f->dev, &q));
   CHECK(p_atomic_read(&q.drm.pending_host_wait_point) == 0);
   list_inithead(&f->dev.vk.queues);

   /* 3. Test shader destruction before patching (zero UAF). */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 1);
   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);

   /* Patching after shader destruction must skip cleanly with zero UAF. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   util_dynarray_fini(&cs_jump.compute_resources);
   util_dynarray_fini(&cs_jump.pending_indirect);
   util_dynarray_fini(&cs_b.compute_resources);
   util_dynarray_fini(&cs_b.pending_indirect);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_no_helper_scratch(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);

   /* Pre-resolve emulating twins and force spill sizes on all stages to verify
    * AGX3/M5 patching NEVER sets cs->scratch.{cs,vs,fs}.{main,preamble}. */
   struct hk_api_shader *cs_twin =
      hk_resolve_emulation_twin(&f->dev, cs_api, true);
   struct hk_api_shader *vs_twin =
      hk_resolve_emulation_twin(&f->dev, vs_api, true);
   struct hk_api_shader *fs_twin =
      hk_resolve_emulation_twin(&f->dev, fs_api, true);
   CHECK(cs_twin && vs_twin && fs_twin);
   hk_only_variant(cs_twin)->b.info.scratch_size = 64;
   hk_only_variant(cs_twin)->b.info.preamble_scratch_size = 32;
   vs_twin->variants[HK_VS_VARIANT_HW].b.info.scratch_size = 64;
   vs_twin->variants[HK_VS_VARIANT_HW].b.info.preamble_scratch_size = 32;
   hk_fs_variant(fs_twin, 1)->b.info.scratch_size = 64;
   hk_fs_variant(fs_twin, 1)->b.info.preamble_scratch_size = 32;

   /* Record CS dispatch site. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);

   /* Record VS and FS sites. */
   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));
   struct hk_lazy_twin_site vs_site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {.prolog = {.hw = true}},
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .ordinary = true,
         .selector_valid = true,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = agx_chip_g17_m5(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                    : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = {
            .prolog = {.api_sample_mask = 0xff, .nr_samples = 1},
            .epilog = {
               .link = hk_fs_variant(fs_api, 1)->info.fs.epilog_key,
               .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
               .blend = {.rt = {{
                  .colormask = 0xf,
                  .mode = agx_pack_blend_standard(
                     PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE,
                     PIPE_BLENDFACTOR_ZERO, PIPE_BLEND_ADD,
                     PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
               }}},
               .nr_samples = 1,
               .native_epilog = true,
               .g17p_tile_formats = true,
            },
         },
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
         .hal200_fields = {
            .stage_program = f->dev.dev.shader_base + 0x10000,
         },
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   /* AGX3/M5 must NEVER set helper scratch flags on control streams. */
   CHECK(!f->cs.scratch.cs.main && f->cs.scratch.cs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.fs.main && f->gfx_cs.scratch.fs.preamble == 0);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_g17p_fast_direct_set_rebind(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin);

   const uint64_t set_a_va = UINT64_C(0x75000000);
   const uint64_t set_b_va = UINT64_C(0x76000000);

   /* Dispatch 1 with descriptor set A: arms the G17P fast direct dispatch
    * cache. Because late_lazy disables want_set_dma, desc_rebind_ready must
    * NOT be falsely armed when set_mask != 0. */
   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = set_a_va;
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

   /* Rebind descriptor set B and dispatch again. */
   f->cmd.state.cs.descriptors.root.sets[0] = set_b_va;
   f->cmd.state.cs.descriptors.non_push_generation++;
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 2);
   struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);

   /* Both sites must have their own root_cpu reflecting set A and set B
    * respectively (never stale set A on dispatch 2). */
   CHECK(sites[0].root_cpu != NULL && sites[1].root_cpu != NULL);
   const struct hk_root_descriptor_table *root0 = sites[0].root_cpu;
   const struct hk_root_descriptor_table *root1 = sites[1].root_cpu;
   CHECK(root0->sets[0] == set_a_va);
   CHECK(root1->sets[0] == set_b_va);
   CHECK(sites[0].root_gpu != sites[1].root_gpu);

   /* The emitted CDM program VA for dispatch 2 must differ from dispatch 1's
    * IOTO/root binding (different uploaded root / IOTO table). */
   const uint64_t va0 = decode_agx3_cdm_program_va(sites[0].record);
   const uint64_t va1 = decode_agx3_cdm_program_va(sites[1].record);
   CHECK(va0 != 0 && va1 != 0 && va0 != va1);

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
decode_cdm_direct_grid_local(enum agx_chip chip, const uint8_t *rec,
                             uint32_t global_out[3], uint32_t local_out[3])
{
   const size_t global_off = agx_chip_is_agx2(chip)
                                ? (chip == AGX_CHIP_G14X ? 12u : 8u)
                                : 16u;
   const size_t local_off = global_off + 12u;
   for (unsigned i = 0; i < 3; ++i) {
      uint32_t g, l;
      memcpy(&g, rec + global_off + i * 4u, 4);
      memcpy(&l, rec + local_off + i * 4u, 4);
      global_out[i] = util_le32_to_cpu(g);
      local_out[i] = util_le32_to_cpu(l);
   }
}

static void
test_compute_workgroup_split_mismatch(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   /* Case A: original fast shader launches with workgroup-split launch_size
    * (16x16x1 for API 16x32x1), while the compiled emulation twin is unsplit
    * (launch_size == {0,0,0}) and must launch with full 16x32x1. */
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_split = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_compute_shader_wg(16, 32, 1), 1, layouts);
   CHECK(cs_split->late_desc_lazy_twin);
   struct hk_shader *orig_split = hk_only_variant(cs_split);
   CHECK(orig_split->b.info.workgroup_size[0] == 16 &&
         orig_split->b.info.workgroup_size[1] == 32 &&
         orig_split->b.info.workgroup_size[2] == 1);
   if (agx_chip_agx3bc_path(chip)) {
      CHECK(orig_split->b.info.launch_size[0] == 16 &&
            orig_split->b.info.launch_size[1] == 16 &&
            orig_split->b.info.launch_size[2] == 1);
   } else {
      orig_split->b.info.launch_size[0] = 16;
      orig_split->b.info.launch_size[1] = 16;
      orig_split->b.info.launch_size[2] = 1;
   }

   f->cmd.state.cs.shader = cs_split;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   /* Two dispatches so G17P exercises both hk_dispatch_g17p_native() and the
    * steady-state fast direct dispatch path. */
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 3, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 2);

   struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(sites[i].comp.split_local);
      CHECK(sites[i].comp.local_size[0] == 16 &&
            sites[i].comp.local_size[1] == 32 &&
            sites[i].comp.local_size[2] == 1);
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 16u && l[2] == 1u);
   }

   /* Flip border_emulation, resolve the twin, and disqualify workgroup
    * splitting on it before submit-time patching. */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   struct hk_api_shader *twin_unsplit =
      hk_resolve_emulation_twin(&f->dev, cs_split, false);
   CHECK(twin_unsplit != NULL && twin_unsplit != cs_split);
   struct hk_shader *twin_unsplit_s = hk_only_variant(twin_unsplit);
   twin_unsplit_s->b.info.launch_size[0] = 0;
   twin_unsplit_s->b.info.launch_size[1] = 0;
   twin_unsplit_s->b.info.launch_size[2] = 0;

   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 32u && l[2] == 1u);
   }

   /* Case B (reverse): original fast shader is unsplit (launch_size == {0}),
    * while the emulating twin has launch_size == {16, 16, 1}. Patching must
    * switch the CDM local_size to the twin's split launch_size. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.g17p_cs_fast.valid = false;
   hk_g17p_cs_cache_mru(&f->cmd)->valid = false;
   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.border_desc_buffer_used, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   struct hk_api_shader *cs_unsplit = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_compute_shader_wg(16, 32, 1), 1, layouts);
   CHECK(cs_unsplit->late_desc_lazy_twin);
   struct hk_shader *orig_unsplit = hk_only_variant(cs_unsplit);
   orig_unsplit->b.info.launch_size[0] = 0;
   orig_unsplit->b.info.launch_size[1] = 0;
   orig_unsplit->b.info.launch_size[2] = 0;
   orig_unsplit->info.agx3_root_reads &= ~HK_ROOT_PROVEN_WG_COALESCE_SAFE;

   f->cmd.state.cs.shader = cs_unsplit;
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 3, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 2);

   sites = hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(!sites[i].comp.split_local);
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 32u && l[2] == 1u);
   }

   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   struct hk_api_shader *twin_split =
      hk_resolve_emulation_twin(&f->dev, cs_unsplit, false);
   CHECK(twin_split != NULL && twin_split != cs_unsplit);
   struct hk_shader *twin_split_s = hk_only_variant(twin_split);
   twin_split_s->b.info.launch_size[0] = 16;
   twin_split_s->b.info.launch_size[1] = 16;
   twin_split_s->b.info.launch_size[2] = 1;

   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   for (unsigned i = 0; i < 2; ++i) {
      uint32_t g[3], l[3];
      decode_cdm_direct_grid_local(chip, sites[i].record, g, l);
      CHECK(g[0] == (i == 0 ? 32u : 48u) && g[1] == 32u && g[2] == 1u);
      CHECK(l[0] == 16u && l[1] == 16u && l[2] == 1u);
   }

   hk_api_shader_destroy(&f->dev.vk, &cs_split->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_unsplit->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_unsignaled_external_wait_patching(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   CHECK(cs_api->late_desc_lazy_twin);

   struct hk_queue q = {0};
   struct hk_queue q_other = {0};
   list_inithead(&f->dev.vk.queues);
   list_addtail(&q.vk.link, &f->dev.vk.queues);
   list_addtail(&q_other.vk.link, &f->dev.vk.queues);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
   f->cmd.usage_flags = 0;
   f->cmd.state.alias_host_wait = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 1);

   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   struct vk_queue_submit submit_plain = {
      .command_buffer_count = 1,
      .command_buffers = &cmd_vk,
   };
   bool has_host = true, has_ext = true;
   CHECK(!hk_submit_has_external_wait(&f->dev, &submit_plain));
   CHECK(!hk_submit_forces_full_lazy_twins(&f->dev, &q, &submit_plain,
                                           &has_host, &has_ext));
   CHECK(!has_host && !has_ext);

   /* 1. Direct submit with an unsignaled timeline semaphore wait must set
    *    submit_has_external_wait = true and force full lazy-twin patching. */
   struct vk_sync_type tl_type = {
      .size = sizeof(struct vk_sync),
      .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_CPU_WAIT,
   };
   struct vk_sync unsignaled_tl = {
      .type = &tl_type,
      .flags = VK_SYNC_IS_TIMELINE,
   };
   struct vk_sync_wait tl_wait = {
      .sync = &unsignaled_tl,
      .wait_value = 1,
   };
   struct vk_queue_submit submit_wait = {
      .wait_count = 1,
      .waits = &tl_wait,
      .command_buffer_count = 1,
      .command_buffers = &cmd_vk,
   };
   CHECK(hk_submit_has_external_wait(&f->dev, &submit_wait));
   const bool force_direct = hk_submit_forces_full_lazy_twins(
      &f->dev, &q, &submit_wait, &has_host, &has_ext);
   CHECK(force_direct && !has_host && has_ext);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_direct) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);

   /* 2. Subsequent submit on the same or another queue while q's external-wait
    *    timeline point is still unsignaled must also force full patching. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->cs.lazy_twin_sites = 0;
   f->cs.current = f->cs.start;
   f->cmd.current_cs.cs = &f->cs;
   f->cmd.g17p_cs_fast.valid = false;
   hk_g17p_cs_cache_mru(&f->cmd)->valid = false;
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);

   p_atomic_set(&q.drm.signalled_value, 4);
   p_atomic_set(&q.drm.pending_external_wait_point, 7);
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q_other));
   const bool force_cross = hk_submit_forces_full_lazy_twins(
      &f->dev, &q_other, &submit_plain, &has_host, &has_ext);
   CHECK(force_cross && !has_host && !has_ext);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_cross) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) ==
         f->cmd.lazy_twin_min_lod_mask);

   /* Once q's pending external-wait timeline point retires, the pending point
    * clears atomically and subsequent submits stop forcing full patching. */
   hk_queue_note_signalled(&q, 7);
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q_other));
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(p_atomic_read(&q.drm.pending_external_wait_point) == 0);
   CHECK(!hk_submit_forces_full_lazy_twins(&f->dev, &q_other, &submit_plain,
                                           &has_host, &has_ext));

   /* Empty wait-only external wait point also forces full patching across
    * queues until cleared. */
   p_atomic_set(&q.drm.pending_empty_external_wait_point, 2);
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q));
   CHECK(hk_device_has_pending_external_wait(&f->dev, &q_other));
   CHECK(hk_submit_forces_full_lazy_twins(&f->dev, &q_other, &submit_plain,
                                          &has_host, &has_ext));
   p_atomic_set(&q.drm.pending_empty_external_wait_point, 0);
   CHECK(!hk_device_has_pending_external_wait(&f->dev, &q_other));

   list_inithead(&f->dev.vk.queues);
   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static struct hk_descriptor_set_layout *
create_late_sampler_and_dynbuf_layout(struct hk_physical_device *pdev)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + 2 * sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &stride,
      &alignment);
   CHECK(stride > 0);
   layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 2;
   layout->non_variable_descriptor_buffer_size = stride;
   layout->max_buffer_size = stride;
   layout->has_update_after_bind = true;
   layout->vk.dynamic_descriptor_count = 1;
   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = stride,
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
      .array_size = 1,
      .dynamic_buffer_index = 0,
      .stride = 16,
   };
   return layout;
}

static nir_shader *
build_sampled_2d_dynbuf_push_vertex_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options,
      "late desc lazy twin dynbuf push vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "vs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_u2f32(&b, nir_vec2(&b, vid, vid)), 0.125f);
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

   nir_def *ubo_idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *ubo_desc = nir_load_vulkan_descriptor(
      &b, 4, 32, ubo_idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *ubo_deref = nir_build_deref_cast_with_alignment(
      &b, ubo_desc, nir_var_mem_ubo, glsl_vec4_type(), 16, 16, 0);
   nir_def *ubo_val = nir_load_deref_with_access(
      &b, ubo_deref, ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *push_val = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                              .base = 0, .range = 16);
   nir_def *out = nir_fadd(&b, nir_fadd(&b, &txl->def, ubo_val), push_val);
   nir_store_var(&b, pos, out, 0xf);
   return b.shader;
}

static nir_shader *
build_sampled_2d_mesh_per_prim_fragment_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      "late desc lazy twin mesh prim fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *prim_in = nir_variable_create(
      b.shader, nir_var_shader_in, glsl_vec4_type(), "prim_color");
   prim_in->data.location = VARYING_SLOT_VAR0;
   prim_in->data.per_primitive = true;
   prim_in->data.interpolation = INTERP_MODE_FLAT;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_trim_vector(&b, fc, 2), 0.015625f);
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

   nir_def *prim = nir_load_var(&b, prim_in);
   nir_store_var(&b, out, nir_fadd(&b, &txl->def, prim), 0xf);
   return b.shader;
}

static struct hk_fast_link_key_fs
make_rgba8_fs_link_key(const struct hk_shader *fs)
{
   return (struct hk_fast_link_key_fs){
      .prolog = {.api_sample_mask = 0xff, .nr_samples = 1},
      .epilog = {
         .link = fs->info.fs.epilog_key,
         .rt_formats = {PIPE_FORMAT_R8G8B8A8_UNORM},
         .blend = {.rt = {{
            .colormask = 0xf,
            .mode = agx_pack_blend_standard(
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO,
               PIPE_BLEND_ADD, PIPE_BLENDFACTOR_ONE, PIPE_BLENDFACTOR_ZERO),
         }}},
         .nr_samples = 1,
         .native_epilog = true,
         .g17p_tile_formats = true,
      },
   };
}

static void
test_m5_graphics_spilling_twin_render_resources(bool v2)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17S);
   if (!v2) {
      f->pdev.dev.params.features &= ~DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
      f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_RENDER_RESOURCES_V2;
   }

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   CHECK(vs_api->late_desc_lazy_twin && fs_api->late_desc_lazy_twin);

   /* Pre-resolve border twins (matching border_emulation=1 with min_lod=0)
    * and mark them spilling on M5 (primary + preamble). */
   struct hk_api_shader *vs_twin = hk_border_twin(&f->dev, vs_api);
   struct hk_api_shader *fs_twin = hk_border_twin(&f->dev, fs_api);
   CHECK(vs_twin && fs_twin);
   struct hk_shader *vs_twin_s = &vs_twin->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs_twin_s = hk_fs_variant(fs_twin, 1);
   vs_twin_s->b.info.scratch_size = 128;
   vs_twin_s->b.info.preamble_scratch_size = 32;
   fs_twin_s->b.info.scratch_size = 256;

   f->gfx_cs.tile_resources.threadgroup_bytes = 64;
   f->gfx_cs.tile_resources.imageblock_bytes = 128;
   f->gfx_cs.tile_resources.multisample_bytes = 32;
   CHECK(!f->gfx_cs.m5_vertex_tps);
   CHECK(f->gfx_cs.render_resources.size == 0);

   struct hk_root_descriptor_table *root_cpu = f->root_bo->_map;
   memset(root_cpu, 0, sizeof(*root_cpu));
   root_cpu->root_desc_addr = f->root_bo->va->addr;
   root_cpu->sets[0] = UINT64_C(0x75000000);

   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH];
   uint8_t fs_rec[32];
   memset(vs_rec, 0xaa, sizeof(vs_rec));
   memset(fs_rec, 0x55, sizeof(fs_rec));
   struct hk_lazy_twin_site vs_site = {
      .kind = HK_LAZY_TWIN_SITE_AGX3_VDM_VS,
      .ref = vs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = vs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .vs = {
         .link_key = {.prolog = {.hw = true}},
         .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
         .rasterization_enabled = true,
         .ordinary = true,
         .selector_valid = true,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);

   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   struct agx_tilebuffer_layout tib =
      agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   struct hk_lazy_twin_site fs_site = {
      .kind = HK_LAZY_TWIN_SITE_HAL300_PPP_FS,
      .ref = fs_api->lazy_twin_ref,
      .cs = &f->gfx_cs,
      .record = fs_rec,
      .needs_border = true,
      .root_gpu = f->root_bo->va->addr,
      .root_cpu = root_cpu,
      .root_size = sizeof(*root_cpu),
      .fs = {
         .link_key = make_rgba8_fs_link_key(hk_fs_variant(fs_api, 1)),
         .samples = 1,
         .pass_type = AGX_PASS_TYPE_OPAQUE,
         .tilebuffer = tib,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &fs_site);

   p_atomic_set(&f->pdev.border_emulation, 1);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   /* M5 must set m5_vertex_tps and append VS + FS render_resources records
    * without touching AGX2 helper scratch flags. */
   CHECK(f->gfx_cs.m5_vertex_tps);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);
   CHECK(!f->gfx_cs.scratch.fs.main && f->gfx_cs.scratch.fs.preamble == 0);

   const size_t entry_bytes = v2 ? sizeof(struct drm_asahi_render_program_v2)
                                 : sizeof(struct drm_asahi_render_program);
   CHECK(f->gfx_cs.render_resources.size == 2 * entry_bytes);
   bool saw_vs = false, saw_fs = false;
   for (size_t off = 0; off < f->gfx_cs.render_resources.size;
        off += entry_bytes) {
      struct drm_asahi_render_program leg;
      memcpy(&leg, (const uint8_t *)f->gfx_cs.render_resources.data + off,
             sizeof(leg));
      if (leg.stage == 0) {
         CHECK(leg.primary_bytes >= 128);
         CHECK(leg.secondary_bytes > 0);
         saw_vs = true;
      } else if (leg.stage == 1) {
         CHECK(leg.primary_bytes >= 256);
         CHECK(leg.threadgroup_bytes == 64);
         CHECK(leg.imageblock_bytes == 128);
         CHECK(leg.multisample_bytes == 32);
         saw_fs = true;
      }
   }
   CHECK(saw_vs && saw_fs);

   /* Preamble-only VS scratch (primary == 0, preamble_scratch_size > 0) must
    * still set cs->m5_vertex_tps = true on M5. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   f->gfx_cs.lazy_twin_sites = 0;
   f->gfx_cs.m5_vertex_tps = false;
   util_dynarray_clear(&f->gfx_cs.render_resources);
   vs_twin_s->b.info.scratch_size = 0;
   vs_twin_s->b.info.preamble_scratch_size = 32;
   if (vs_twin_s->only_linked) {
      vs_twin_s->only_linked->b.scratch_size = 0;
      vs_twin_s->only_linked->b.agx3_spectpr_scratch_size = 0;
   }
   struct hk_fast_link_key_vs vs_k = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, vs_twin_s, &vs_k);
   CHECK(linked_vs);
   linked_vs->b.scratch_size = 0;
   linked_vs->b.agx3_spectpr_scratch_size = 0;
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &vs_site);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(f->gfx_cs.m5_vertex_tps);
   CHECK(!f->gfx_cs.scratch.vs.main && f->gfx_cs.scratch.vs.preamble == 0);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(enum agx_chip chip,
                                                    bool force_dma_launch)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   if (chip == AGX_CHIP_G15G) {
      /* Legacy G15 without spill-launch disables graphics preambles, compiling
       * sampled FS directly with AGX3_UNIFORM_DMA_POINTER (root_dirty_deps == 0
       * && !root_sets_only). */
      f->pdev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
   }

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   CHECK(fs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_fast_link_key_fs fs_key = make_rgba8_fs_link_key(fs);
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   struct hk_linked_shader *linked_fs =
      hk_get_fast_linked(&f->dev, fs, &fs_key);
   CHECK(linked_vs && linked_fs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = linked_fs;
   gfx->fast_link_fs.key = fs_key;
   gfx->fast_link_fs.valid = true;

   const uint64_t set_a_va = UINT64_C(0x75000000);
   const uint64_t set_b_va = UINT64_C(0x76000000);
   const uint64_t set_c_va = UINT64_C(0x77000000);
   const enum hk_lazy_twin_site_kind site_kind =
      agx_chip_g17_m5(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                            : HK_LAZY_TWIN_SITE_HAL200_PPP_FS;

   /* Draw 1 (Set A): slow path calls hk_agx3_fragment_root(), populating
    * gfx->fs_root = R1 and caching the FS launch (root_dirty_deps == 0). */
   desc->root.sets[0] = set_a_va;
   desc->buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0 && gfx->root_cpu != NULL);
   hk_root_mark_clean(desc);
   const uint64_t r1 = gfx->root;
   const struct hk_root_descriptor_table *r1_cpu = gfx->root_cpu;
   const uint32_t r1_size = gfx->root_size;

   const uint64_t vs_prog1 = hk_upload_usc_words(&f->cmd, hw_vs, linked_vs);
   const uint64_t fs_prog1 = hk_upload_usc_words(&f->cmd, fs, linked_fs);
   CHECK(vs_prog1 != 0 && fs_prog1 != 0);
   CHECK(gfx->fs_root == r1 && gfx->lazy_fs_root_gpu == r1);

   /* Find the active FS launch slot. */
   struct hk_ioto_launch *fs_launch = NULL;
   for (unsigned s = 0; s < ARRAY_SIZE(gfx->g17p_launch[1]); ++s) {
      if (hk_ioto_launch_slot_valid(gfx, 1, s)) {
         fs_launch = &gfx->g17p_launch[1][s];
         break;
      }
   }
   CHECK(fs_launch != NULL);
   if (force_dma_launch) {
      /* Exercise the direct-DMA replay case where hk_agx3_fragment_root() is
       * skipped and gfx->root is passed directly. */
      fs_launch->root_dirty_deps = 0;
      fs_launch->root_sets_only = false;
      fs_launch->set_mask |= BITFIELD_BIT(0);
   } else if (chip == AGX_CHIP_G15G) {
      CHECK(fs_launch->root_dirty_deps == 0 && !fs_launch->root_sets_only);
      CHECK(fs_launch->set_mask & BITFIELD_BIT(0));
   }
   const bool skips_fs_root =
      fs_launch->root_dirty_deps == 0 && !fs_launch->root_sets_only;

   uint8_t rec1[32] = {0}, rec2[32] = {0}, rec3[32] = {0};
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs, site_kind, rec1, NULL);

   /* Draw 2 (Set B): upload R2 and re-upload FS through the launch replay fast
    * path, which skips hk_agx3_fragment_root() when root_dirty_deps == 0 and
    * !root_sets_only. The site must record R2 (Set B), NEVER stale R1 (Set A). */
   desc->root.sets[0] = set_b_va;
   hk_root_mark_sets_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0 && gfx->root != r1 && gfx->root_cpu != r1_cpu);
   hk_root_mark_clean(desc);
   const uint64_t r2 = gfx->root;
   const struct hk_root_descriptor_table *r2_cpu = gfx->root_cpu;

   const uint64_t fs_prog2 = hk_upload_usc_words(&f->cmd, fs, linked_fs);
   CHECK(fs_prog2 != 0);
   if (skips_fs_root)
      CHECK(gfx->fs_root == 0);
   else
      CHECK(gfx->fs_root == r2);
   CHECK(gfx->lazy_fs_root_gpu == r2 && gfx->lazy_fs_root_cpu == r2_cpu);
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs, site_kind, rec2, NULL);

   /* Draw 3 (Set C): exercise hk_agx3_fast_desc_rebind_programs() with stale
    * gfx->fs_root seeded to R1. Must invalidate stale fs_root (when skipping
    * hk_agx3_fragment_root()) and record R3 (Set C). */
   gfx->fs_root = r1;
   gfx->fs_root_cpu = r1_cpu;
   gfx->fs_root_size = r1_size;
   desc->root.sets[0] = set_c_va;
   desc->fast_sets_dirty = BITFIELD_BIT(0);
   hk_root_mark_sets_dirty(desc);

   struct hk_agx3_direct_draw_fast fast = {
      .hw_vs = hw_vs,
      .linked_vs = linked_vs,
      .fs = fs,
      .linked_fs = linked_fs,
      .last_vs_program = vs_prog1,
      .root_growth_ok = true,
   };
   uint64_t vs_prog3 = 0, fs_prog3 = 0;
   bool uploaded_root = false;
   CHECK(hk_agx3_fast_desc_rebind_programs(&f->cmd, &fast, false, false, false,
                                           fs_prog2, &vs_prog3, &fs_prog3,
                                           &uploaded_root));
   CHECK(uploaded_root && fs_prog3 != 0 && fs_prog3 != fs_prog2);
   CHECK(gfx->root != r1 && gfx->root != r2);
   if (skips_fs_root)
      CHECK(gfx->fs_root == 0);
   else
      CHECK(gfx->fs_root == gfx->root);
   CHECK(gfx->lazy_fs_root_gpu == gfx->root &&
         gfx->lazy_fs_root_cpu == gfx->root_cpu);
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs, site_kind, rec3, NULL);

   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 3);
   struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(sites[0].root_gpu == r1 &&
         ((const struct hk_root_descriptor_table *)sites[0].root_cpu)->sets[0] ==
            set_a_va);
   CHECK(sites[1].root_gpu == r2 &&
         ((const struct hk_root_descriptor_table *)sites[1].root_cpu)->sets[0] ==
            set_b_va);
   CHECK(sites[2].root_gpu == gfx->root &&
         ((const struct hk_root_descriptor_table *)sites[2].root_cpu)->sets[0] ==
            set_c_va);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

/* The output store that the shader ends with. */
static nir_intrinsic_instr *
final_store(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_instr *last = nir_block_last_instr(nir_impl_last_block(impl));
   CHECK(last && last->type == nir_instr_type_intrinsic);
   nir_intrinsic_instr *store = nir_instr_as_intrinsic(last);
   CHECK(store->intrinsic == nir_intrinsic_store_deref);
   return store;
}

/* Trace a ray and add the hit distance to the shader's output. */
static nir_shader *
add_ray_query(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_intrinsic_instr *store = final_store(nir);
   nir->info.ray_queries = 1;

   nir_builder b = nir_builder_at(nir_before_instr(&store->instr));
   nir_variable *q = nir_local_variable_create(impl, glsl_uint_type(), "rq");
   q->data.ray_query = true;
   nir_def *rq = &nir_build_deref_var(&b, q)->def;
   nir_rq_initialize(&b, rq, nir_imm_int64(&b, 0x100000000ull),
                     nir_imm_int(&b, 0), nir_imm_int(&b, 0xff),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 0.0f),
                     nir_imm_float(&b, 0.001f),
                     nir_imm_vec3(&b, 0.0f, 0.0f, 1.0f),
                     nir_imm_float(&b, 100.0f));
   nir_push_loop(&b);
   nir_push_if(&b, nir_inot(&b, nir_rq_proceed(&b, 1, rq)));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_pop_loop(&b, NULL);
   nir_def *hit = nir_rq_load(
      &b, 1, 32, rq, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_t);
   nir_src_rewrite(&store->src[1], nir_fadd(&b, store->src[1].ssa, hit));
   return nir;
}

static void
enable_gen1_ray_queries(struct patch_fixture *f)
{
   f->dev.gen1_native_rq = true;
   f->dev.gen1_rq_state = alloc_fake_bo(&f->dev.dev, 4096, 0);
   f->dev.gen1_rq_compact_state = alloc_fake_bo(&f->dev.dev, 4096, 0);
   f->dev.gen1_rq_code = alloc_fake_bo(&f->dev.dev, 4096, 0);
   f->dev.gen1_rq_ift = alloc_fake_bo(&f->dev.dev, 4096, 0);
   f->dev.gen1_as_table_pages.va = alloc_fake_bo(&f->dev.dev, 4096, 0)->va;
}

static const struct agx3_ioto_uniform_range *
find_range(const struct captured_ranges *c, uint64_t address)
{
   for (unsigned i = 0; i < c->count; ++i) {
      if (c->ranges[i].address == address)
         return &c->ranges[i];
   }
   return NULL;
}

static void
check_disjoint_ranges(const struct captured_ranges *c)
{
   for (unsigned i = 0; i < c->count; ++i) {
      const struct agx3_ioto_uniform_range *a = &c->ranges[i];
      for (unsigned j = 0; j < i; ++j) {
         const struct agx3_ioto_uniform_range *b = &c->ranges[j];
         CHECK(a->start_halfs + a->size_halfs <= b->start_halfs ||
               b->start_halfs + b->size_halfs <= a->start_halfs);
      }
   }
}

/* The twin's program must load `address` into the uniforms that the recorded
 * program loaded it into, and no range may overwrite another. */
static void
check_twin_loads(const struct captured_ranges *recorded,
                 const struct captured_ranges *twin, const char *name,
                 uint64_t address)
{
   const struct agx3_ioto_uniform_range *r = find_range(recorded, address);
   const struct agx3_ioto_uniform_range *t = find_range(twin, address);
   CHECK(r);
   if (!t) {
      fprintf(stderr, "FAIL: the twin does not load the %s\n", name);
      abort();
   }
   if (t->start_halfs != r->start_halfs || t->size_halfs != r->size_halfs) {
      fprintf(stderr,
              "FAIL: the twin loads the %s into halves %u+%u, not %u+%u\n",
              name, t->start_halfs, t->size_halfs, r->start_halfs,
              r->size_halfs);
      abort();
   }
   check_disjoint_ranges(twin);
}

/* Draw with late-bound descriptors and ray queries in both stages, then need
 * the emulating twins at submit. */
static void
test_agx3_ray_query_twin_uniforms(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   enable_gen1_ray_queries(f);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX,
                    add_ray_query(build_sampled_2d_vertex_shader()), 1, layouts);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT,
                    add_ray_query(build_sampled_2d_fragment_shader()), 1,
                    layouts);
   CHECK(vs_api->late_desc_lazy_twin && vs_api->border_source);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->border_source);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   CHECK(hw_vs->info.agx3_gen1_fragment_rq);
   CHECK(fs->info.agx3_gen1_fragment_rq);
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_fast_link_key_fs fs_key = make_rgba8_fs_link_key(fs);
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   struct hk_linked_shader *linked_fs =
      hk_get_fast_linked(&f->dev, fs, &fs_key);
   CHECK(linked_vs && linked_fs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = linked_fs;
   gfx->fast_link_vs.key = vs_key;
   gfx->fast_link_vs.valid = true;
   gfx->fast_link_fs.key = fs_key;
   gfx->fast_link_fs.valid = true;
   gfx->draw_params = UINT64_C(0x73000000);
   gfx->descriptors.root.sets[0] = UINT64_C(0x75000000);
   gfx->descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->root =
      hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(&gfx->descriptors);

   memset(captured, 0, sizeof(captured));
   CHECK(hk_upload_usc_words(&f->cmd, hw_vs, linked_vs) != 0);
   CHECK(hk_upload_usc_words(&f->cmd, fs, linked_fs) != 0);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   const struct captured_ranges recorded_vs = captured[0];
   const struct captured_ranges recorded_fs = captured[1];

   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH] = {0};
   uint8_t fs_rec[32] = {0};
   const struct hk_g17p_vdm_update_key vdm_key = {
      .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
      .rasterization_enabled = true,
      .ordinary = true,
      .selector_valid = true,
   };
   const struct agx_ppp_hal200_fragment_fields fs_fields = {
      .stage_program = f->dev.dev.shader_base + 0x10000,
   };
   hk_cmd_note_vs_lazy_twin_site(&f->cmd, &f->gfx_cs,
                                 HK_LAZY_TWIN_SITE_AGX3_VDM_VS, vs_rec,
                                 &vdm_key);
   hk_cmd_note_fs_lazy_twin_site(&f->cmd, &f->gfx_cs,
                                 HK_LAZY_TWIN_SITE_HAL200_PPP_FS, fs_rec,
                                 &fs_fields);

   memset(captured, 0, sizeof(captured));
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   const uint32_t main_offset = f->cmd.uploader.main.offset;
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   /* Submission must not allocate from the command buffer's own pool. */
   CHECK(f->cmd.uploader.main.offset == main_offset);

   const uint64_t heaps = f->dev.rodata.indexed_heap_pointers;
   /* Each stage has a block of its own, in halves 0..39. */
   const struct agx3_ioto_uniform_range *vs_rq = &recorded_vs.ranges[0];
   const struct agx3_ioto_uniform_range *fs_rq = &recorded_fs.ranges[0];
   CHECK(vs_rq->start_halfs == 0 &&
         vs_rq->size_halfs == HK_NATIVE_QUERY_STATE_HALFS);
   CHECK(fs_rq->start_halfs == 0 &&
         fs_rq->size_halfs == HK_NATIVE_QUERY_STATE_HALFS);
   CHECK(vs_rq->address != fs_rq->address);
   check_twin_loads(&recorded_vs, &captured[0], "vertex ray query block",
                    vs_rq->address);
   check_twin_loads(&recorded_fs, &captured[1], "fragment ray query block",
                    fs_rq->address);
   check_twin_loads(&recorded_vs, &captured[0], "vertex heap pointers", heaps);
   check_twin_loads(&recorded_fs, &captured[1], "fragment heap pointers",
                    heaps);
   check_twin_loads(&recorded_vs, &captured[0], "draw parameters",
                    gfx->draw_params);
   fprintf(stderr, "chip %u graphics ray query uniforms survive the twin patch "
                   "OK\n", chip);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

/* Stands in for the device's grid helper, which hk_init_g17p_grid_helper()
 * builds: it writes the launch geometry of an indirect dispatch. */
static struct hk_api_shader *
compile_grid_helper(struct hk_device *dev)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "grid helper");
   b.shader->info.workgroup_size[0] = 1;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *geometry = nir_load_global(
      &b, 1, 64,
      nir_iadd_imm(&b, nir_load_root_agx(&b),
                   hk_root_descriptor_offset(cs.grid_helper_geometry_addr)),
      .align_mul = 8);
   nir_store_global(&b, nir_imm_ivec3(&b, 32, 1, 1), geometry, .align_mul = 4);
   return compile_stage(dev, MESA_SHADER_COMPUTE, b.shader, 0, NULL);
}

/* Record every kind of compute launch that can have a lazy twin, from a shader
 * with late-bound descriptors and a ray query, then need the emulating twin at
 * submit. The traversal reads its context and the table of acceleration
 * structures from the ray query block, so each new program must load the block
 * of the launch it replaces. */
static void
test_agx3_compute_ray_query_twin_uniforms(enum agx_chip chip)
{
   enum { DIRECT, DIRECT_AGAIN, TRACE_RAYS, INDIRECT, SITES };
   static const char *const names[SITES] = {
      [DIRECT] = "direct dispatch",
      [DIRECT_AGAIN] = "second direct dispatch",
      [TRACE_RAYS] = "trace-rays template",
      [INDIRECT] = "indirect dispatch",
   };

   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   enable_gen1_ray_queries(f);
   f->dev.g17p_grid_helper = compile_grid_helper(&f->dev);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};
   struct hk_api_shader *api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      add_ray_query(build_sampled_2d_compute_shader()), 1, layouts);
   CHECK(api->late_desc_lazy_twin && api->border_source);
   struct hk_shader *s = hk_only_variant(api);
   CHECK(s->b.info.uses_ray_traversal);

   f->cmd.state.cs.shader = api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   memset(&captured_compute, 0, sizeof(captured_compute));
   VkCommandBuffer cb = hk_cmd_buffer_to_handle(&f->cmd);
   hk_CmdDispatchBase(cb, 0, 0, 0, 4, 1, 1);
   CHECK(captured_compute.program_count == 1);
   const struct captured_ranges recorded = captured_compute.programs[0];
   hk_CmdDispatchBase(cb, 0, 0, 0, 8, 1, 1);

   uint8_t capture[AGX3_G17P_NATIVE_COMPUTE_DISPATCH_SIZE] = {0};
   f->cmd.m5_rt_capture = capture;
   hk_CmdDispatchBase(cb, 0, 0, 0, 1, 1, 1);
   f->cmd.m5_rt_capture = NULL;
   CHECK(f->cmd.m5_rt_captured);

   const struct agx_grid indirect = {
      .mode = AGX_CDM_MODE_INDIRECT_GLOBAL,
      .ptr = UINT64_C(0x76000000),
   };
   hk_dispatch_g17p_native(&f->cmd, &f->cs, s, indirect,
                           agx_workgroup(s->b.info.workgroup_size[0],
                                         s->b.info.workgroup_size[1],
                                         s->b.info.workgroup_size[2]));
   /* The indirect launch waits in a batch until the stream moves on. */
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == SITES);
   CHECK(captured_compute.block_count == SITES);
   const struct agx3_ioto_uniform_range *blocks = captured_compute.blocks;
   uint64_t recorded_va[SITES];
   for (unsigned i = 0; i < SITES; ++i) {
      CHECK(sites[i].kind == (i == INDIRECT
                                 ? HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT
                                 : HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT));
      CHECK(blocks[i].start_halfs == 0 &&
            blocks[i].size_halfs == HK_NATIVE_QUERY_STATE_HALFS);
      for (unsigned j = 0; j < i; ++j)
         CHECK(blocks[i].address != blocks[j].address);
      recorded_va[i] = decode_agx3_cdm_program_va(sites[i].record);
   }

   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   /* Compiling the twin also builds launch templates for it, without a ray
    * query block. Get that done before capturing what the patch builds. */
   CHECK(hk_resolve_emulation_twin(&f->dev, api, false) != api);
   captured_compute.program_count = 0;
   const uint32_t main_offset = f->cmd.uploader.main.offset;
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   /* Submission must not allocate from the command buffer's own pool. */
   CHECK(f->cmd.uploader.main.offset == main_offset);
   CHECK(captured_compute.block_count == SITES);
   CHECK(captured_compute.program_count == SITES);

   const uint64_t heaps = f->dev.rodata.indexed_heap_pointers;
   for (unsigned i = 0; i < SITES; ++i) {
      CHECK(decode_agx3_cdm_program_va(sites[i].record) != recorded_va[i]);
      const struct captured_ranges *twin = &captured_compute.programs[i];
      const struct agx3_ioto_uniform_range *block =
         find_range(twin, blocks[i].address);
      if (!block || block->start_halfs != blocks[i].start_halfs ||
          block->size_halfs != blocks[i].size_halfs) {
         fprintf(stderr,
                 "FAIL: chip %u: the twin of the %s does not load its ray "
                 "query block\n",
                 chip, names[i]);
         abort();
      }
      check_twin_loads(&recorded, twin, "compute heap pointers", heaps);
   }
   check_twin_loads(&recorded, &captured_compute.programs[DIRECT],
                    "compute ray query block", blocks[DIRECT].address);
   fprintf(stderr, "chip %u compute ray query uniforms survive the twin patch "
                   "OK\n", chip);

   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &f->dev.g17p_grid_helper->vk,
                         &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

/* Write the shader's colour to `count` render targets. */
static void
broadcast_colour(nir_shader *nir, unsigned count)
{
   nir_def *colour = final_store(nir)->src[1].ssa;
   nir_builder b =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));
   for (unsigned rt = 1; rt < count; ++rt) {
      nir_variable *out =
         nir_variable_create(nir, nir_var_shader_out, glsl_vec4_type(), "col");
      out->data.location = FRAG_RESULT_DATA0 + rt;
      nir_store_var(&b, out, colour, 0xf);
   }
}

/* Give the main shader constants in uniforms. M5 refuses an inline program that
 * puts constants in uniforms the main shader does not have. One that writes
 * spilled targets would, unless the main shader has constants of its own: then
 * it uses only those. */
static nir_shader *
use_uniform_constants(nir_shader *nir)
{
   nir_intrinsic_instr *store = final_store(nir);
   nir_builder b = nir_builder_at(nir_before_instr(&store->instr));
   nir_def *colour = store->src[1].ssa;
   for (unsigned i = 0; i < 4; ++i)
      colour = nir_fadd_imm(&b, nir_fmul_imm(&b, colour, 0.7f), 0.3f);
   nir_src_rewrite(&store->src[1], colour);
   return nir;
}

/* The tilebuffer layout that a pass with RGBA32F targets gets. */
static struct agx_tilebuffer_layout
rgba32f_tilebuffer(enum agx_chip chip, unsigned count, unsigned samples)
{
   enum pipe_format formats[HK_MAX_RTS];
   for (unsigned rt = 0; rt < ARRAY_SIZE(formats); ++rt)
      formats[rt] = PIPE_FORMAT_R32G32B32A32_FLOAT;

   if (agx_chip_is_agx3d(chip)) {
      return agx_build_tilebuffer_layout_resident(formats, count, samples,
                                                  false, 48, 98304, 2048, 0);
   }
   if (agx_chip_hal300_path(chip)) {
      return agx_build_tilebuffer_layout_resident(
         formats, count, samples, false, AGX_MAX_RENDER_TARGETS * 16, 65536,
         2048, 0);
   }
   return agx_build_tilebuffer_layout_with_limits_resident(
      formats, count, samples, false, AGX_G17P_MAX_BYTES_PER_SAMPLE,
      AGX_NATIVE_TILE_BUFFER_BYTES, 2048, 0);
}

enum epilog_uniforms {
   /* The blend constants alone. */
   EPILOG_BLEND_CONSTANTS,
   /* The table of spilled render targets, and the blend constants. */
   EPILOG_SPILL_TABLE,
   /* The table in a program that has its epilog inline, as M5 needs for eight
    * shaded samples of six targets. It takes halves 8..11, which every fragment
    * shader leaves free. */
   EPILOG_INLINE_SPILL_TABLE,
};

/* The program must load `address`, which only its epilog reads, into uniforms
 * that its main shader does not have. */
static void
check_epilog_uniforms(enum agx_chip chip, const struct hk_shader *fs,
                      const struct captured_ranges *loads, const char *name,
                      uint64_t address, unsigned size_halfs)
{
   const struct agx_shader_info *info = &fs->b.info;
   const bool in_gap = fs->info.fs.m5_inline_sample_shading;
   const struct agx3_ioto_uniform_range *r = find_range(loads, address);
   CHECK(r && r->size_halfs == size_halfs);
   /* What the main shader reads is not recorded on M5 and later, so there the
    * size of its uniforms alone has to do. */
   CHECK(info->agx3_uniform_halfs_valid || agx_chip_hal300_path(chip));
   /* Halves 8..11 are free only if the root pointer follows them. */
   CHECK(!in_gap || fs->info.agx3_root_uniform == AGX_ABI_FUNI_ROOT);

   unsigned read = 0;
   for (unsigned half = r->start_halfs; half < r->start_halfs + size_halfs;
        ++half)
      read += (info->agx3_uniform_halfs[half / 64] >> (half % 64)) & 1;

   if ((in_gap ? r->start_halfs != 8 : r->start_halfs < info->push_count) ||
       read) {
      fprintf(stderr,
              "FAIL: chip %u: the %s in halves %u..%u overlap the uniforms "
              "0..%u of the main shader, known to read %u of them\n",
              chip, name, r->start_halfs, r->start_halfs + size_halfs - 1,
              info->push_count - 1, read);
      abort();
   }
   check_disjoint_ranges(loads);
}

/* Record what a draw with `fs` needs to get its linked fragment program, to
 * `rt_count` RGBA32F targets of `samples` samples. An inline epilog has no
 * blend constants, so it blends only on request and by one and one. */
static struct hk_linked_shader *
link_to_rgba32f_targets(struct patch_fixture *f, struct hk_image_view *rt,
                        struct hk_api_shader *vs_api,
                        struct hk_api_shader *fs_api, unsigned rt_count,
                        unsigned samples, bool blend_inline,
                        struct hk_fast_link_key_fs *fs_key)
{
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct vk_dynamic_graphics_state *dyn = &f->cmd.vk.dynamic_graphics_state;
   rt->planes[0].emrt_pbe_valid = true;
   rt->planes[0].emrt_read_heap_index = 1;
   gfx->render.tilebuffer =
      rgba32f_tilebuffer(f->dev.dev.chip, rt_count, samples);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->render.color_att_count = rt_count;
   const unsigned all_rts = BITFIELD_MASK(rt_count);
   gfx->render.active_color_mask = all_rts;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   dyn->ms.rasterization_samples = samples;
   dyn->ms.sample_mask = BITFIELD_MASK(samples);
   dyn->cb.attachment_count = rt_count;
   dyn->cb.color_write_enables = all_rts;
   for (unsigned i = 0; i < ARRAY_SIZE(dyn->cal.color_map); ++i)
      dyn->cal.color_map[i] = i < rt_count ? i : MESA_VK_ATTACHMENT_UNUSED;
   const bool inline_samples = fs->info.fs.m5_inline_sample_shading;
   for (unsigned i = 0; i < rt_count; ++i) {
      gfx->render.color_att[i].iview = rt;
      gfx->render.color_att[i].vk_format = VK_FORMAT_R32G32B32A32_SFLOAT;
      dyn->cb.attachments[i] = (struct vk_color_blend_attachment_state){
         .blend_enable = !inline_samples || blend_inline,
         .src_color_blend_factor = inline_samples
                                      ? VK_BLEND_FACTOR_ONE
                                      : VK_BLEND_FACTOR_CONSTANT_COLOR,
         .src_alpha_blend_factor = inline_samples
                                      ? VK_BLEND_FACTOR_ONE
                                      : VK_BLEND_FACTOR_CONSTANT_ALPHA,
         .dst_color_blend_factor = VK_BLEND_FACTOR_ONE,
         .dst_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
         .color_blend_op = VK_BLEND_OP_ADD,
         .alpha_blend_op = VK_BLEND_OP_ADD,
         .write_mask = 0xf,
      };
   }

   /* Record the fragment program as a draw does. */
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   CHECK(hk_fill_fast_link_key_fs(
      &f->cmd, fs, &vs_api->variants[HK_VS_VARIANT_HW], fs_key, true));
   struct hk_linked_shader *linked_fs = hk_get_fast_linked(&f->dev, fs, fs_key);
   CHECK(linked_fs);
   gfx->linked[MESA_SHADER_FRAGMENT] = linked_fs;
   gfx->fast_link_fs.key = *fs_key;
   gfx->fast_link_fs.valid = true;
   return linked_fs;
}

/* Draw a late-bound texture to RGBA32F targets with an epilog that has uniforms
 * of its own, then need the emulating twin at submit. */
static void
test_agx3_epilog_twin_uniforms(enum agx_chip chip, enum epilog_uniforms mode)
{
   const bool inline_samples = mode == EPILOG_INLINE_SPILL_TABLE;
   const bool spills = mode != EPILOG_BLEND_CONSTANTS;
   const unsigned rt_count = inline_samples ? 6 : spills ? 8 : 1;
   /* M5 and later spill eight such targets only if they are multisampled. */
   const unsigned samples = inline_samples                          ? 8
                            : spills && agx_chip_hal300_path(chip) ? 4
                                                                    : 1;
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX,
                    build_sampled_2d_vertex_shader(), 1, layouts);
   nir_shader *fs_nir = build_sampled_2d_fragment_shader();
   if (inline_samples)
      use_uniform_constants(fs_nir)->info.fs.uses_sample_shading = true;
   broadcast_colour(fs_nir, rt_count);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, fs_nir, 1, layouts);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->border_source);
   CHECK(hk_fs_build_sample_variant(&f->dev, fs_api, samples) == VK_SUCCESS);
   struct hk_shader *fs = hk_fs_variant(fs_api, samples);
   CHECK(fs->info.fs.m5_inline_sample_shading == inline_samples);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   struct hk_fast_link_key_fs fs_key;
   struct hk_linked_shader *linked_fs = link_to_rgba32f_targets(
      f, rt, vs_api, fs_api, rt_count, samples, false, &fs_key);
   CHECK(agx_tilebuffer_spills(&gfx->render.tilebuffer) == spills);
   CHECK(fs_key.epilog.native_spills == spills);
   gfx->descriptors.root.sets[0] = UINT64_C(0x75000000);
   gfx->descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->root =
      hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(&gfx->descriptors);

   memset(captured, 0, sizeof(captured));
   CHECK(hk_upload_usc_words(&f->cmd, fs, linked_fs) != 0);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   const struct captured_ranges recorded = captured[1];

   uint8_t fs_rec[32] = {0};
   const struct agx_ppp_hal200_fragment_fields fs_fields = {
      .stage_program = f->dev.dev.shader_base + 0x10000,
   };
   hk_cmd_note_fs_lazy_twin_site(
      &f->cmd, &f->gfx_cs,
      agx_chip_hal300_path(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                                 : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      fs_rec, &fs_fields);

   memset(captured, 0, sizeof(captured));
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);

   struct hk_api_shader *twin_api = hk_border_twin(&f->dev, fs_api);
   CHECK(twin_api);
   const struct hk_shader *twin = hk_fs_variant(twin_api, samples);
   const uint64_t blend =
      gfx->root + hk_root_descriptor_offset(draw.blend_constant);
   const uint64_t table = gfx->g17p_spilled_rt_descs.pointer;
   const uint64_t first = spills ? table : blend;
   CHECK(find_range(&recorded, first) && find_range(&captured[1], first));
   fprintf(stderr,
           "chip %u, %u targets with %u samples: epilog uniforms from %u, "
           "main shader 0..%u; twin from %u, main shader 0..%u\n",
           chip, rt_count, samples, find_range(&recorded, first)->start_halfs,
           fs->b.info.push_count - 1,
           find_range(&captured[1], first)->start_halfs,
           twin->b.info.push_count - 1);

   check_twin_loads(&recorded, &captured[1], "fragment heap pointers",
                    f->dev.rodata.indexed_heap_pointers);
   if (spills) {
      check_epilog_uniforms(chip, fs, &recorded, "spill table", table, 4);
      check_epilog_uniforms(chip, twin, &captured[1], "spill table", table, 4);
   }
   if (!inline_samples) {
      check_epilog_uniforms(chip, fs, &recorded, "blend constants", blend, 8);
      check_epilog_uniforms(chip, twin, &captured[1], "blend constants", blend,
                            8);
   }

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(rt);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

/* Write the texel of this sample, as a feedback loop reads its own depth. With
 * `conditional`, only some pixels read it, so the read cannot run first. */
static nir_shader *
build_sample_fetch_fragment_shader(bool conditional)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "feedback loop fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_MS, false, false, GLSL_TYPE_FLOAT),
      "fs_attachment");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *out = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *coord =
      nir_f2i32(&b, nir_trim_vector(&b, nir_load_frag_coord(&b), 2));
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_def *none = nir_imm_vec4(&b, 0, 0, 0, 0);
   if (conditional)
      nir_push_if(&b, nir_ilt_imm(&b, nir_channel(&b, coord, 0), 8));
   nir_def *texel =
      nir_txf_ms(&b, coord, nir_load_sample_id(&b), .texture_deref = deref);
   if (conditional) {
      nir_pop_if(&b, NULL);
      texel = nir_if_phi(&b, texel, none);
   }
   nir_store_var(&b, out, texel, 0xf);
   return b.shader;
}

/* The program that M5 merges for eight shaded samples of six targets is one
 * schedule for every sample, so all of them must read the attachment before
 * any of them writes it, and no colour may be accessed before that. With a
 * read that cannot run first, each sample still reads before its own write. */
static void
test_m5_inline_feedback_loop_read_order(enum agx_chip chip, bool blend,
                                        bool conditional)
{
   const unsigned rt_count = 6, samples = 8;
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX,
                    build_sampled_2d_vertex_shader(), 1, layouts);
   nir_shader *fs_nir =
      use_uniform_constants(build_sample_fetch_fragment_shader(conditional));
   fs_nir->info.fs.uses_sample_shading = true;
   broadcast_colour(fs_nir, rt_count);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, fs_nir, 1, layouts);
   struct hk_api_shader *twin = hk_fbl_twin(&f->dev, fs_api);
   CHECK(twin != NULL && twin != fs_api);
   CHECK(hk_fs_build_sample_variant(&f->dev, twin, samples) == VK_SUCCESS);
   CHECK(hk_fs_variant(twin, samples)->info.fs.m5_inline_sample_shading);

   struct hk_image_view *rt = calloc(1, sizeof(*rt));
   CHECK(rt);
   struct hk_fast_link_key_fs fs_key;
   capture_merged_fs = true;
   link_to_rgba32f_targets(f, rt, vs_api, twin, rt_count, samples, blend,
                           &fs_key);
   capture_merged_fs = false;

   CHECK(merged_fs && merged_compiled);
   merged_compiled = false;
   unsigned index = 0, reads = 0, writes = 0;
   unsigned last_read = 0, first_write = 0, last_write = 0, first_colour = 0;
   unsigned target_loads = 0;
   bool read_before_own_write = true;
   nir_foreach_block(block, nir_shader_get_entrypoint(merged_fs)) {
      nir_foreach_instr(instr, block) {
         ++index;
         if (instr->type == nir_instr_type_tex) {
            last_read = index;
            reads++;
         }
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         switch (nir_instr_as_intrinsic(instr)->intrinsic) {
         case nir_intrinsic_store_zs_agx:
            read_before_own_write &= reads > writes;
            first_write = writes++ ? first_write : index;
            last_write = index;
            break;
         case nir_intrinsic_bindless_image_load:
            target_loads++;
            FALLTHROUGH;
         case nir_intrinsic_bindless_image_store:
         case nir_intrinsic_load_local_pixel_agx:
         case nir_intrinsic_store_local_pixel_agx:
            first_colour = first_colour ? first_colour : index;
            break;
         default:
            break;
         }
      }
   }
   fprintf(stderr,
           "M5 merged feedback loop%s%s: %u reads, last at %u; %u depth writes "
           "at %u..%u; %u target loads, first colour access at %u\n",
           conditional ? " with a conditional read" : "",
           blend ? " with blending" : "", reads, last_read, writes, first_write,
           last_write, target_loads, first_colour);
   CHECK(reads == samples && writes == samples && first_colour);
   /* Blending loads the spilled targets, and those loads stay where they are. */
   CHECK(!target_loads == !blend);
   CHECK(read_before_own_write);
   if (!conditional) {
      CHECK(last_read < first_write);
      CHECK(last_write < first_colour);
   }

   ralloc_free(merged_fs);
   merged_fs = NULL;
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(rt);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

/* A vertex shader that needs every uniform range a launch can have: the ray
 * query block, an attribute's base and clamp, the first vertex, the draw ID,
 * a texture, root data at a run time offset, constants that are no immediates,
 * and as many uniform DMA spans as have two ranges, each of a buffer that ends
 * inside it. */
#define SHORT_UBOS (AGX3_UNIFORM_DMA_MAX_RANGES / 2)

static nir_shader *
build_all_ranges_vertex_shader(void)
{
   nir_shader *nir = build_sampled_2d_vertex_shader();
   nir_intrinsic_instr *store = final_store(nir);
   nir_builder b = nir_builder_at(nir_before_instr(&store->instr));

   nir_variable *attr =
      nir_variable_create(nir, nir_var_shader_in, glsl_vec4_type(), "attr");
   attr->data.location = VERT_ATTRIB_GENERIC0;
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *push = nir_load_push_constant(
      &b, 1, 32, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 15), 2), .base = 0,
      .range = 64);
   nir_def *pos = nir_fadd(&b, store->src[1].ssa, nir_load_var(&b, attr));
   pos = nir_ffma(&b, pos, nir_imm_vec4(&b, 1.2345f, 2.3456f, 3.4567f, 4.5678f),
                  nir_vec4(&b, nir_u2f32(&b, nir_load_draw_id(&b)), push, push,
                           push));

   const nir_address_format fmt =
      hk_ubo_addr_format(vk_robustness_disabled.uniform_buffers);
   const unsigned comps = nir_address_format_num_components(fmt);
   const unsigned bits = nir_address_format_bit_size(fmt);
   for (unsigned i = 0; i < SHORT_UBOS; ++i) {
      nir_def *desc = nir_load_vulkan_descriptor(
         &b, comps, bits,
         nir_vulkan_resource_index(
            &b, comps, bits, nir_imm_int(&b, 0), .desc_set = 1, .binding = i,
            .desc_type = nir_descriptor_type_uniform_buffer),
         .desc_type = nir_descriptor_type_uniform_buffer);
      nir_deref_instr *base = nir_build_deref_cast(
         &b, desc, nir_var_mem_ubo, glsl_float_type(), 4);
      for (unsigned v = 0; v < 2; ++v) {
         nir_def *val = nir_load_deref(
            &b, nir_build_deref_ptr_as_array(&b, base, nir_imm_int(&b, v)));
         pos = nir_fadd(&b, pos, nir_vec4(&b, val, val, val, val));
      }
   }
   nir_src_rewrite(&store->src[1], pos);
   return add_ray_query(nir);
}

static struct hk_descriptor_set_layout *
create_dynamic_ubo_layout(struct hk_physical_device *pdev, unsigned count)
{
   struct hk_descriptor_set_layout *layout =
      calloc(1, sizeof(*layout) + count * sizeof(layout->binding[0]));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = count;
   layout->vk.dynamic_descriptor_count = count;
   for (unsigned i = 0; i < count; ++i) {
      layout->binding[i] = (struct hk_descriptor_set_binding_layout){
         .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
         .array_size = 1,
         .dynamic_buffer_index = i,
      };
   }
   return layout;
}

#define SHORT_UBO_ADDRESS UINT64_C(0x76000000)

/* Bind buffers of one float with the given distance between them. */
static void
bind_short_ubos(struct patch_fixture *f, uint64_t distance)
{
   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   for (unsigned i = 0; i < SHORT_UBOS; ++i) {
      gfx->descriptors.root.dynamic_buffers[i] = (struct hk_buffer_address){
         .base_addr = SHORT_UBO_ADDRESS + i * distance,
         .size = 4,
      };
   }
   gfx->descriptors.dynamic_buffer_end = SHORT_UBOS;
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->root =
      hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(&gfx->descriptors);
}

static void
test_agx3_all_ranges_ray_query_vertex(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   enable_gen1_ray_queries(f);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
      VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
   struct hk_descriptor_set_layout *ubo_layout =
      create_dynamic_ubo_layout(&f->pdev, SHORT_UBOS);
   struct vk_descriptor_set_layout *layouts[2] = {&late_layout->vk,
                                                  &ubo_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX,
                    build_all_ranges_vertex_shader(), 2, layouts);
   CHECK(vs_api->late_desc_lazy_twin && vs_api->border_source);
   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   CHECK(hw_vs->info.agx3_gen1_fragment_rq);
   CHECK(hw_vs->info.agx3_indexed_sampler_valid);
   CHECK(hw_vs->b.info.rodata.size_16 != 0);
   CHECK(hw_vs->b.info.agx3_uniform_dma_count == SHORT_UBOS);
   /* The budget counts the block and a hoisted preamble as one range. */
   CHECK(!hw_vs->b.info.agx3_preamble_hoistable);

   struct hk_fast_link_key_vs vs_key = {
      .prolog = {
         .attribs[0] = {.format = PIPE_FORMAT_R32G32B32A32_FLOAT, .stride = 16},
         .hw = true,
         .uniform_base =
            AGX_ABI_G17P_TEXTURE_POINTER_HALFS + HK_NATIVE_QUERY_STATE_HALFS,
      },
   };
   BITSET_COPY(vs_key.prolog.component_mask,
               hw_vs->info.vs.attrib_components_read);
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   CHECK(linked_vs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->fast_link_vs.key = vs_key;
   gfx->fast_link_vs.valid = true;
   gfx->draw_params = UINT64_C(0x73000000);
   gfx->draw_id_ptr = UINT64_C(0x74000000);
   struct hk_descriptor_set uab_set = {0};
   gfx->descriptors.sets[0] = &uab_set;
   gfx->descriptors.root.sets[0] = UINT64_C(0x75000000);
   gfx->descriptors.uab_sets_mask = BITFIELD_BIT(0);
   bind_short_ubos(f, 0x400);

   memset(captured, 0, sizeof(captured));
   if (!hk_upload_usc_words(&f->cmd, hw_vs, linked_vs)) {
      fprintf(stderr, "FAIL: a vertex program with %u uniform ranges is "
                      "refused\n", HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
      abort();
   }
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(captured[0].count == HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
   const struct captured_ranges recorded = captured[0];
   const uint64_t root = gfx->root;

   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH] = {0};
   const struct hk_g17p_vdm_update_key vdm_key = {
      .draw_path = AGX_VDM_STATE_UPDATE_DRAW_DIRECT_NONINDEXED,
      .rasterization_enabled = true,
      .ordinary = true,
      .selector_valid = true,
   };
   hk_cmd_note_vs_lazy_twin_site(&f->cmd, &f->gfx_cs,
                                 HK_LAZY_TWIN_SITE_AGX3_VDM_VS, vs_rec,
                                 &vdm_key);

   /* With lockstep base_groups, independent buffers already receive distinct
    * base groups on the initial draw so moving them against each other reuses
    * that single loader with zero extra builds. */
   CHECK(captured[0].independent);
   const unsigned builds_before_drift = captured[0].builds;
   for (unsigned i = 1; i < 8; ++i) {
      bind_short_ubos(f, 0x400 + 0x40 * i);
      CHECK(hk_upload_usc_words(&f->cmd, hw_vs, linked_vs) != 0);
      CHECK(captured[0].count == HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
   }
   CHECK(captured[0].builds == builds_before_drift);

   /* Also verify that a 64-range all-independent loader still fits when high
    * VAs (hi >= 128) widen short LDIMMs. */
   for (unsigned i = 0; i < SHORT_UBOS; ++i) {
      gfx->descriptors.root.dynamic_buffers[i] = (struct hk_buffer_address){
         .base_addr = (UINT64_C(0x90) << 32) + SHORT_UBO_ADDRESS + i * 0x400,
         .size = 4,
      };
   }
   gfx->descriptors.dynamic_buffer_end = SHORT_UBOS;
   hk_root_mark_dirty(&gfx->descriptors);
   gfx->root =
      hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(&gfx->descriptors);
   gfx->draw_params = (UINT64_C(0x91) << 32) | UINT64_C(0x73000000);
   gfx->draw_id_ptr = (UINT64_C(0x92) << 32) | UINT64_C(0x74000000);
   CHECK(hk_upload_usc_words(&f->cmd, hw_vs, linked_vs) != 0);
   CHECK(captured[0].count == HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
   CHECK(captured[0].independent);
   gfx->draw_params = UINT64_C(0x73000000);
   gfx->draw_id_ptr = UINT64_C(0x74000000);

   memset(captured, 0, sizeof(captured));
   p_atomic_set(&f->pdev.border_emulation, 1);
   __atomic_store_n(&uab_set.border_sampler_flags, HK_BORDER_SAMPLER_CUSTOM,
                    __ATOMIC_RELEASE);
   p_atomic_inc(&f->pdev.border_desc_update_gen);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   check_twin_loads(&recorded, &captured[0], "ray query block",
                    recorded.ranges[0].address);
   check_twin_loads(&recorded, &captured[0], "heap pointers",
                    f->dev.rodata.indexed_heap_pointers);
   check_twin_loads(&recorded, &captured[0], "attribute bases",
                    root + hk_root_descriptor_offset(draw.attrib_base));
   check_twin_loads(&recorded, &captured[0], "attribute clamps",
                    root + hk_root_descriptor_offset(draw.attrib_clamps));
   check_twin_loads(&recorded, &captured[0], "draw parameters",
                    gfx->draw_params);
   check_twin_loads(&recorded, &captured[0], "draw ID", gfx->draw_id_ptr);
   for (unsigned i = 0; i < SHORT_UBOS; ++i) {
      check_twin_loads(&recorded, &captured[0], "uniform buffers",
                       SHORT_UBO_ADDRESS + i * 0x400);
   }
   /* With the zero tails of the buffers. */
   CHECK(captured[0].count == HK_AGX3_G17P_GRAPHICS_MAX_RANGES);
   fprintf(stderr, "chip %u ray query vertex program with %u uniform ranges "
                   "OK\n", chip, HK_AGX3_G17P_GRAPHICS_MAX_RANGES);

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(ubo_layout);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_indirect_multi_declines_late_lazy_vs(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_vertex_shader(), 1,
      layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
      layouts);
   CHECK(vs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   CHECK(linked_vs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   f->cmd.vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

   const uint64_t indirect_buf = UINT64_C(0x78000000);
   const uint32_t stride = sizeof(VkDrawIndirectCommand);
   struct agx_draw tpl = agx_draw_indirect(indirect_buf);

   /* Both AGX3/M5 multi-draw indirect fast paths must decline when a
    * late_desc_lazy_twin VS is bound (including when republishing). */
   linked_vs->b.uses_base_param = true;
   CHECK(hk_agx3_emit_indirect_multi(&f->cmd, &tpl, indirect_buf, stride, 1, 4,
                                     NULL) == 1);
   CHECK(!hk_agx3_draw_indirect_gpu(&f->cmd, indirect_buf, 0, 8, stride, false,
                                    false));
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   /* Also verify non-republishing indirect multi-draw declines cleanly. */
   linked_vs->b.uses_base_param = false;
   CHECK(hk_agx3_emit_indirect_multi(&f->cmd, &tpl, indirect_buf, stride, 1, 4,
                                     NULL) == 1);
   CHECK(!hk_agx3_draw_indirect_gpu(&f->cmd, indirect_buf, 0, 8, stride, false,
                                    false));
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

/* A vertex shader that only reads its late-bound texel buffer as floats leaves
 * nothing to patch, so indirect multi-draws keep the fast loop that the integer
 * one has to leave. */
static void
test_agx3_indirect_multi_late_texel_buffer_vs(enum agx_chip chip, bool integer)
{
   enum { START = 1, DRAWS = 4 };
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *layout = create_late_layout(
      &f->pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   p_atomic_set(&f->pdev.long_texel_buffer, 0);
   struct hk_api_shader *vs =
      compile_stage(&f->dev, MESA_SHADER_VERTEX,
                    build_texel_buffer_vertex_shader(integer ? GLSL_TYPE_UINT
                                                             : GLSL_TYPE_FLOAT),
                    1, layouts);
   CHECK(vs->long_texel_source && !vs->long_texel_lowered);
   CHECK(vs->late_desc_lazy_twin == integer);

   struct hk_shader *hw_vs = &vs->variants[HK_VS_VARIANT_HW];
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   CHECK(linked_vs);
   linked_vs->b.uses_base_param = false;

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   gfx->shaders[MESA_SHADER_VERTEX] = vs;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->fast_link_vs.key = vs_key;
   gfx->fast_link_vs.valid = true;
   gfx->topology = AGX_PRIMITIVE_TRIANGLES;
   f->cmd.vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   /* An earlier draw left nothing to emit but the draws themselves. */
   f->gfx_cs.g17p_bind_tail.valid = true;

   /* The record of the vertex program */
   uint8_t vs_rec[AGX_VDM_STATE_UPDATE_LENGTH] = {0};
   const struct hk_g17p_vdm_update_key vdm_key = {
      .draw_path = AGX_VDM_STATE_UPDATE_DRAW_INDIRECT_NONINDEXED,
      .rasterization_enabled = true,
      .ordinary = true,
      .selector_valid = true,
   };
   hk_cmd_note_vs_lazy_twin_site(
      &f->cmd, &f->gfx_cs, HK_LAZY_TWIN_SITE_AGX3_VDM_VS, vs_rec, &vdm_key);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == integer);

   const uint64_t buffer = UINT64_C(0x78000000);
   const uint32_t stride = sizeof(VkDrawIndirectCommand);
   const struct agx_draw draw = agx_draw_indirect(buffer);
   const uint8_t *before = f->gfx_cs.current;
   const uint32_t next = hk_agx3_emit_indirect_multi(
      &f->cmd, &draw, buffer, stride, START, START + DRAWS, NULL);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(next == (integer ? START : START + DRAWS));
   CHECK(f->gfx_cs.stats.cmds == (integer ? 0 : DRAWS));
   CHECK(((const uint8_t *)f->gfx_cs.current == before) == integer);

   hk_api_shader_destroy(&f->dev.vk, &vs->vk, &f->dev.vk.alloc);
   free(layout);
   fixture_finish(f);
   free(f);
}

static void
test_agx3_push_only_vs_declines_dynbuf_for_late_lazy(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_dynbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_dynbuf_push_vertex_shader(),
      1, layouts);
   CHECK(vs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   CHECK(linked_vs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;

   desc->root.sets[0] = UINT64_C(0x75000000);
   desc->buffer_active = BITFIELD_BIT(0);
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x79000000),
      .size = 256,
   };
   memset(desc->root.push, 0x11, 16);
   hk_root_mark_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);

   /* Warm the VS launch cache via slow upload. */
   CHECK(hk_upload_usc_words(&f->cmd, hw_vs, linked_vs) != 0);

   /* 1. Push-only dirty still succeeds for late_desc_lazy_twin VS (push is
    *    snapshotted in gfx->lazy_vs_bypass). */
   memset(desc->root.push, 0x22, 16);
   hk_root_mark_push_dirty_range(desc, 0, 16);
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) != 0);
   CHECK(gfx->lazy_vs_bypass.active);
   hk_root_mark_clean(desc);

   /* 2. HK_ROOT_DIRTY_DYNBUF must be declined for late_desc_lazy_twin VS so
    *    the updated dynamic buffer descriptor is uploaded into a fresh root. */
   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x7a000000);
   hk_root_mark_dynbuf_dirty(desc, 1ull);
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) == 0);

   /* 3. Combined PUSH + DYNBUF must also be declined. */
   hk_root_mark_push_dirty_range(desc, 0, 16);
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) == 0);

   /* 4. Control: without late_desc_lazy_twin, DYNBUF-only bypass succeeds,
    *    proving our guard is what declined the late_desc_lazy_twin VS. */
   hk_root_mark_clean(desc);
   hk_root_mark_dynbuf_dirty(desc, 1ull);
   vs_api->late_desc_lazy_twin = false;
   CHECK(hk_agx3_try_push_only_vs_program(&f->cmd, hw_vs, linked_vs) != 0);
   vs_api->late_desc_lazy_twin = true;

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static nir_shader *
build_sampled_2d_dynbuf_push_fragment_shader(void)
{
   nir_shader *nir = build_sampled_2d_fragment_shader();
   nir_intrinsic_instr *store = final_store(nir);
   nir_builder b = nir_builder_at(nir_before_instr(&store->instr));

   nir_def *ubo_idx = nir_vulkan_resource_index(
      &b, 4, 32, nir_imm_int(&b, 0), .desc_set = 0, .binding = 1,
      .desc_type = nir_descriptor_type_uniform_buffer,
      .resource_type = nir_resource_type_uniform_buffer);
   nir_def *ubo_desc = nir_load_vulkan_descriptor(
      &b, 4, 32, ubo_idx, .desc_type = nir_descriptor_type_uniform_buffer);
   nir_deref_instr *ubo_deref = nir_build_deref_cast_with_alignment(
      &b, ubo_desc, nir_var_mem_ubo, glsl_vec4_type(), 16, 16, 0);
   nir_def *ubo_val = nir_load_deref_with_access(
      &b, ubo_deref, ACCESS_NON_WRITEABLE | ACCESS_CAN_REORDER);
   nir_def *push_val = nir_load_push_constant(&b, 4, 32, nir_imm_int(&b, 0),
                                              .base = 32, .range = 16);
   nir_src_rewrite(&store->src[1],
                   nir_fadd(&b, nir_fadd(&b, store->src[1].ssa, ubo_val),
                            push_val));
   return nir;
}

/* A fragment program that reads its push constants from a copy
 * (hk_agx3_try_root_bypass_fs_program()): the root of its lazy twin holds the
 * copied bytes, not the ones uploaded before. Dynamic buffers are not recorded
 * with the site, so a change to one must upload the root. */
static void
test_agx3_root_bypass_fs_with_late_lazy(enum agx_chip chip)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_dynbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
   struct hk_api_shader *vs_api = compile_stage(
      &f->dev, MESA_SHADER_VERTEX, build_sampled_2d_dynbuf_push_vertex_shader(),
      1, layouts);
   struct hk_api_shader *fs_api = compile_stage(
      &f->dev, MESA_SHADER_FRAGMENT,
      build_sampled_2d_dynbuf_push_fragment_shader(), 1, layouts);
   CHECK(fs_api->late_desc_lazy_twin);

   struct hk_shader *hw_vs = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs = hk_fs_variant(fs_api, 1);
   struct hk_fast_link_key_vs vs_key = {.prolog = {.hw = true}};
   struct hk_fast_link_key_fs fs_key = make_rgba8_fs_link_key(fs);
   struct hk_linked_shader *linked_vs =
      hk_get_fast_linked(&f->dev, hw_vs, &vs_key);
   struct hk_linked_shader *linked_fs =
      hk_get_fast_linked(&f->dev, fs, &fs_key);
   CHECK(linked_vs && linked_fs);

   struct hk_graphics_state *gfx = &f->cmd.state.gfx;
   struct hk_descriptor_state *desc = &gfx->descriptors;
   enum pipe_format rt0_fmt = PIPE_FORMAT_R8G8B8A8_UNORM;
   gfx->render.tilebuffer = agx_build_tilebuffer_layout(&rt0_fmt, 1, 1, false);
   gfx->render.g17p_rt0_layout_supported = true;
   gfx->effective_fragment_pass_type = AGX_PASS_TYPE_OPAQUE;
   gfx->shaders[MESA_SHADER_VERTEX] = vs_api;
   gfx->shaders[MESA_SHADER_FRAGMENT] = fs_api;
   gfx->linked[MESA_SHADER_VERTEX] = linked_vs;
   gfx->linked[MESA_SHADER_FRAGMENT] = linked_fs;
   gfx->fast_link_fs.key = fs_key;
   gfx->fast_link_fs.valid = true;

   const uint64_t set_va = UINT64_C(0x75000000);
   desc->root.sets[0] = set_va;
   desc->buffer_active = BITFIELD_BIT(0);
   desc->root.dynamic_buffers[0] = (struct hk_buffer_address){
      .base_addr = UINT64_C(0x79000000),
      .size = 256,
   };
   memset(desc->root.push, 0x11, 64);
   hk_root_mark_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   CHECK(gfx->root != 0);
   hk_root_mark_clean(desc);
   const uint64_t root = gfx->root;

   CHECK(hk_upload_usc_words(&f->cmd, hw_vs, linked_vs) != 0);
   const uint64_t prog1 = hk_upload_usc_words(&f->cmd, fs, linked_fs);
   CHECK(prog1 != 0 && !gfx->fs_root_slice.launched);

   memset(desc->root.push + 32, 0x22, 16);
   hk_root_mark_push_dirty_range(desc, 32, 16);
   const uint64_t prog2 =
      hk_agx3_try_root_bypass_fs_program(&f->cmd, fs, linked_fs, hw_vs);
   CHECK(prog2 != 0 && prog2 != prog1);
   CHECK(gfx->root == root && gfx->fs_root_slice.launched);

   uint8_t rec[32] = {0};
   hk_cmd_note_fs_lazy_twin_site(
      &f->cmd, &f->gfx_cs,
      agx_chip_g17_m5(chip) ? HK_LAZY_TWIN_SITE_HAL300_PPP_FS
                            : HK_LAZY_TWIN_SITE_HAL200_PPP_FS,
      rec, NULL);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 1);
   const struct hk_lazy_twin_site *site =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(site->root_gpu == root);

   /* What the application sets for later draws is not in this one. */
   memset(desc->root.push + 32, 0x33, 16);

   struct hk_lazy_twin_patch_alloc alloc = {.dev = &f->dev, .cmd = &f->cmd};
   const struct hk_root_descriptor_table *twin_root = NULL;
   CHECK(hk_lazy_twin_patch_build_root(&alloc, site, fs, MESA_SHADER_FRAGMENT,
                                       &twin_root) != 0);
   CHECK(twin_root && twin_root->sets[0] == set_va);
   for (unsigned i = 0; i < 64; ++i)
      CHECK(twin_root->push[i] == (i >= 32 && i < 48 ? 0x22 : 0x11));

   /* A program over the uploaded root again: so is its twin. */
   memset(desc->root.push, 0x44, 64);
   hk_root_mark_dirty(desc);
   gfx->root = hk_cmd_buffer_upload_root(&f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS);
   hk_root_mark_clean(desc);
   CHECK(hk_upload_usc_words(&f->cmd, fs, linked_fs) != 0);
   CHECK(!gfx->fs_root_slice.launched);

   desc->root.dynamic_buffers[0].base_addr = UINT64_C(0x7a000000);
   hk_root_mark_dynbuf_dirty(desc, 1ull);
   CHECK(hk_agx3_try_root_bypass_fs_program(&f->cmd, fs, linked_fs, hw_vs) == 0);
   fs_api->late_desc_lazy_twin = false;
   CHECK(hk_agx3_try_root_bypass_fs_program(&f->cmd, fs, linked_fs, hw_vs) != 0);
   fs_api->late_desc_lazy_twin = true;

   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_fbl_and_mesh_fs_twins_preserve_layout_on_late_lazy(void)
{
   /* Part A: Feedback-loop (zs_self_dep) twin on G17P and G17S. */
   const enum agx_chip fbl_chips[] = {AGX_CHIP_G17P, AGX_CHIP_G17S};
   for (unsigned c = 0; c < ARRAY_SIZE(fbl_chips); ++c) {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, fbl_chips[c]);

      struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
         &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      struct hk_api_shader *fs_api = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT, build_sampled_2d_fragment_shader(), 1,
         layouts);
      CHECK(fs_api->late_desc_lazy_twin);
      CHECK(fs_api->border_source != NULL && fs_api->min_lod_source != NULL);
      CHECK(fs_api->fbl_source != NULL);
      CHECK(!hk_fs_variant(fs_api, 1)->info.fs.may_kill);

      struct hk_api_shader *fbl_twin = hk_fbl_twin(&f->dev, fs_api);
      CHECK(fbl_twin != NULL && fbl_twin != fs_api);
      CHECK(!fbl_twin->late_desc_lazy_twin);
      CHECK(fbl_twin->border_source == NULL && fbl_twin->min_lod_source == NULL);
      CHECK(fbl_twin->border_emulating && fbl_twin->min_lod_emulating);
      CHECK(fbl_twin->min_lod_emulated_mask == fbl_twin->min_lod_candidate_mask);
      /* zs_self_dep inserts nir_discard_if(false), setting may_kill. */
      CHECK(hk_fs_variant(fbl_twin, 1)->info.fs.may_kill);

      /* Flipping minLod/border or calling hk_resolve_emulation_twin(..., true)
       * must never replace fbl_twin with a non-zs_self_dep shader. */
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.min_lod_emulation_mask,
                   fbl_twin->min_lod_candidate_mask);
      struct hk_api_shader *resolved =
         hk_resolve_emulation_twin(&f->dev, fbl_twin, true);
      CHECK(resolved == fbl_twin);
      CHECK(hk_fs_variant(resolved, 1)->info.fs.may_kill);

      hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }

   /* Part B: Gen1 mesh per-primitive FS twin on G17P. */
   {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, AGX_CHIP_G17P);
      f->dev.vk.enabled_features.meshShader = true;

      struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
         &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      struct hk_api_shader *fs_api = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_sampled_2d_mesh_per_prim_fragment_shader(), 1, layouts);
      CHECK(fs_api->late_desc_lazy_twin);
      CHECK(fs_api->border_source != NULL && fs_api->min_lod_source != NULL);
      CHECK(fs_api->mesh_source != NULL);

      struct hk_shader fake_mesh = {0};
      fake_mesh.g17p_mesh_primitive_comps[VARYING_SLOT_VAR0] = 4;
      struct hk_api_shader *mesh_twin = NULL;
      CHECK(hk_mesh_fs_twin(&f->dev, fs_api, &fake_mesh, &mesh_twin) ==
            VK_SUCCESS);
      CHECK(mesh_twin != NULL && mesh_twin != fs_api);
      CHECK(!mesh_twin->late_desc_lazy_twin);
      CHECK(mesh_twin->mesh_source == NULL);
      CHECK(mesh_twin->border_source == NULL &&
            mesh_twin->min_lod_source == NULL);
      CHECK(mesh_twin->border_emulating && mesh_twin->min_lod_emulating);
      CHECK(mesh_twin->min_lod_emulated_mask ==
            mesh_twin->min_lod_candidate_mask);

      /* Flipping minLod/border or calling hk_resolve_emulation_twin(..., true)
       * must never replace mesh_twin with a non-mesh-layout shader. */
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.min_lod_emulation_mask,
                   mesh_twin->min_lod_candidate_mask);
      struct hk_api_shader *resolved =
         hk_resolve_emulation_twin(&f->dev, mesh_twin, true);
      CHECK(resolved == mesh_twin);

      hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }
}

static nir_shader *
build_plain_fullscreen_vs(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "fs2cs plain vs");
   b.shader->info.internal = false;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *uv_out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec2_type(), "uv");
   uv_out->data.location = VARYING_SLOT_VAR0;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *y = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *p = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, x, 2.0f), -1.0f),
                         nir_fadd_imm(&b, nir_fmul_imm(&b, y, 2.0f), -1.0f),
                         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_var(&b, pos, p, 0xf);
   nir_store_var(&b, uv_out, nir_vec2(&b, x, y), 0x3);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_fs2cs_sampled_and_tbuf_fs(bool two_rt)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs2cs late lazy fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *tbuf = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, GLSL_TYPE_UINT),
      "fs_tbuf");
   tbuf->data.descriptor_set = 0;
   tbuf->data.binding = 1;

   nir_variable *uv_in =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec2_type(), "uv");
   uv_in->data.location = VARYING_SLOT_VAR0;
   uv_in->data.interpolation = INTERP_MODE_SMOOTH;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_variable *out1 = NULL;
   if (two_rt) {
      out1 = nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(),
                                 "col1");
      out1->data.location = FRAG_RESULT_DATA1;
   }

   nir_def *uv = nir_load_var(&b, uv_in);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *smp = nir_tex_instr_create(b.shader, 3);
   smp->op = nir_texop_tex;
   smp->sampler_dim = GLSL_SAMPLER_DIM_2D;
   smp->coord_components = 2;
   smp->dest_type = nir_type_float32;
   smp->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   smp->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   smp->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   nir_def_init(&smp->instr, &smp->def, 4, 32);
   nir_builder_instr_insert(&b, &smp->instr);

   nir_deref_instr *tbuf_deref = nir_build_deref_var(&b, tbuf);
   nir_def *idx = nir_f2u32(&b, nir_channel(&b, uv, 0));
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type = nir_type_uint32;
   txf->src[0] =
      nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tbuf_deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, idx);
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_def *sum = nir_fadd(&b, &smp->def, nir_u2f32(&b, &txf->def));
   nir_store_var(&b, out, sum, 0xf);
   if (out1)
      nir_store_var(&b, out1, nir_fmul_imm(&b, sum, 0.5f), 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static struct hk_descriptor_set_layout *
create_late_sampler_and_tbuf_layout(struct hk_physical_device *pdev)
{
   struct hk_descriptor_set_layout *layout = calloc(
      1, sizeof(*layout) + 2 * sizeof(struct hk_descriptor_set_binding_layout));
   CHECK(layout);
   vk_object_base_init(NULL, &layout->vk.base,
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   uint32_t s_stride = 0, s_align = 0, t_stride = 0, t_align = 0;
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, NULL, &s_stride,
      &s_align);
   hk_descriptor_stride_align_for_type(
      pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, NULL, &t_stride, &t_align);
   CHECK(s_stride > 0 && t_stride > 0);
   const uint32_t b1_off = ALIGN_POT(s_stride, MAX2(t_align, 1u));
   const uint32_t total = b1_off + t_stride;
   layout->vk.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
   layout->descriptor_generation = agx_chip_descriptor_generation(pdev->dev.chip);
   layout->binding_count = 2;
   layout->non_variable_descriptor_buffer_size = total;
   layout->max_buffer_size = total;
   layout->has_update_after_bind = true;

   layout->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = 0,
      .stride = s_stride,
   };
   layout->binding[1] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      .flags = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
      .array_size = 1,
      .offset = b1_off,
      .stride = t_stride,
   };
   return layout;
}

static void
test_fs2cs_late_desc_lazy_twin_patch_for_chip_ex(
   enum agx_chip chip, enum hk_fs2cs_block_fmt block_fmt,
   enum hk_fs2cs_block_fmt block_fmt1)
{
   const bool two_rt = block_fmt1 != HK_FS2CS_BLOCK_NONE;
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   hk_fs2cs_cache_init(&f->dev);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_tbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.minmax_emulation, 0);
   p_atomic_set(&f->pdev.lod_bias_emulation, 0);
   p_atomic_set(&f->pdev.long_texel_buffer, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   /* Plain fullscreen VS (no lazy_twin_ref initially) + late-desc lazy-twin FS
    * with border, min_lod, minmax, and long_texel sources. */
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_plain_fullscreen_vs(), 1,
                    layouts);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT,
                    build_fs2cs_sampled_and_tbuf_fs(two_rt), 1, layouts);
   const bool agx2 = agx_chip_is_agx2(chip);
   CHECK(!vs_api->late_desc_lazy_twin && vs_api->lazy_twin_ref == NULL);
   CHECK(fs_api->late_desc_lazy_twin && fs_api->lazy_twin_ref != NULL);
   CHECK(fs_api->border_source != NULL);
   CHECK(fs_api->min_lod_source != NULL);
   if (!agx2)
      CHECK(fs_api->long_texel_source != NULL);
   CHECK(vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir != NULL);
   CHECK(fs_api->variants[0].fs2cs_nir != NULL);

   /* hk_fs2cs_get_bound_shaders() MUST admit the late-desc lazy-twin FS! */
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_VERTEX, vs_api);
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_FRAGMENT, fs_api);
   struct hk_shader *vs_s = NULL, *fs_s = NULL;
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(vs_s == &vs_api->variants[HK_VS_VARIANT_HW] &&
         fs_s == &fs_api->variants[0]);

   /* Build FS2CS key, compile fast FS2CS compute shader, and emit an M5 CDM
    * direct dispatch + HK_LAZY_TWIN_SITE_FS2CS. */
   struct hk_fs2cs_key key = {0};
   key.vs_id = vs_s->fs2cs_id;
   key.fs_id = fs_s->fs2cs_id;
   key.num_verts = 3;
   key.topology = HK_FS2CS_TOPO_TRI_LIST;
   key.rt_count = two_rt ? 2 : 1;
   key.pbe_set = 1;
   key.block_fmt = (uint8_t)block_fmt;
   key.block_fmt1 = (uint8_t)block_fmt1;
   key.rts[0].base_type = HK_FS2CS_RT_FLOAT;
   key.rts[0].clamp_mode =
      (block_fmt == HK_FS2CS_BLOCK_F16_4 ||
       block_fmt == HK_FS2CS_BLOCK_RG11B10F)
         ? HK_FS2CS_CLAMP_NONE
         : HK_FS2CS_CLAMP_UNORM;
   key.rts[0].write_mask = 0xf;
   key.rts[0].fs_loc = 0;
   if (two_rt) {
      key.rts[1].base_type = HK_FS2CS_RT_FLOAT;
      key.rts[1].clamp_mode =
         (block_fmt1 == HK_FS2CS_BLOCK_F16_4 ||
          block_fmt1 == HK_FS2CS_BLOCK_F16_1 ||
          block_fmt1 == HK_FS2CS_BLOCK_RG11B10F)
            ? HK_FS2CS_CLAMP_NONE
            : HK_FS2CS_CLAMP_UNORM;
      key.rts[1].write_mask = 0xf;
      key.rts[1].fs_loc = 1;
   }

   struct hk_shader *fs2cs_cs =
      hk_fs2cs_get_or_compile(&f->dev, vs_s, fs_s, &key, NULL);
   CHECK(fs2cs_cs != NULL && fs2cs_cs->only_linked != NULL);
   if (hk_fs2cs_key_uses_block_store(&key)) {
      uint8_t expected_stride = 0;
      CHECK(hk_fs2cs_block_layout(&key, NULL, &expected_stride));
      CHECK(fs2cs_cs->b.info.imageblock_stride == expected_stride);
   }

   struct agx_ptr root_alloc =
      hk_pool_alloc(&f->cmd, sizeof(struct hk_root_descriptor_table), 64);
   CHECK(root_alloc.cpu && root_alloc.gpu);
   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = root_alloc.gpu;
   root_copy.sets[0] = UINT64_C(0x75000000);
   root_copy.sets[1] = UINT64_C(0x76000000);
   root_copy.draw.geometry_params = UINT64_C(0x77000000);
   memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

   void *record = NULL;
   const uint32_t tiles_x = 8, tiles_y = 8;
   const uint32_t wg_sz = block_fmt != HK_FS2CS_BLOCK_NONE ? 16 : 8;
   if (agx2) {
      CHECK(hk_fs2cs_dispatch_agx2(&f->cmd, &f->cs, fs2cs_cs, root_alloc.gpu,
                                   tiles_x, tiles_y, wg_sz, &record));
      CHECK(record != NULL && record == f->cs.last_agx2_cdm_launch);
   } else if (agx_chip_hal300_path(chip)) {
      CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                 root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                 &record));
   } else {
      CHECK(hk_fs2cs_dispatch_g17p(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                   root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                   &record));
   }
   CHECK(record != NULL);

   struct hk_lazy_twin_ref *vs_ref = hk_api_shader_get_lazy_twin_ref(vs_api);
   struct hk_lazy_twin_ref *fs_ref = hk_api_shader_get_lazy_twin_ref(fs_api);
   CHECK(vs_ref != NULL && fs_ref != NULL && vs_ref != fs_ref);

   const uint32_t min_lod_mask =
      fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask;
   CHECK(min_lod_mask != 0);

   struct hk_lazy_twin_site site = {
      .kind = HK_LAZY_TWIN_SITE_FS2CS,
      .cs = &f->cs,
      .record = record,
      .needs_border = fs_api->border_source != NULL,
      .needs_minmax = fs_api->minmax_source != NULL,
      .lod_bias_trigger_mask = fs_api->lod_bias_source ? fs_api->lod_bias_trigger_mask : 0,
      .long_texel_trigger_mask = fs_api->long_texel_source ? fs_api->long_texel_trigger_mask : 0,
      .min_lod_unemulated_mask = min_lod_mask,
      .root_gpu = root_alloc.gpu,
      .root_cpu = root_alloc.cpu,
      .root_size = sizeof(root_copy),
      .fs2cs = {
         .vs_ref = vs_ref,
         .fs_ref = fs_ref,
         .key = key,
         .global_size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
         .local_size = {wg_sz, wg_sz, 1u},
         .fs_lod_bias_trigger_mask =
            fs_api->lod_bias_source ? fs_api->lod_bias_trigger_mask : 0,
         .fs_long_texel_trigger_mask =
            fs_api->long_texel_source ? fs_api->long_texel_trigger_mask : 0,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 1);
   CHECK(f->cs.lazy_twin_sites == 1);
   CHECK(f->cmd.lazy_twin_needs_border);
   if (!agx2)
      CHECK(f->cmd.lazy_twin_long_texel_mask == HK_LONG_TEXEL_SAMPLED);
   CHECK((f->cmd.lazy_twin_min_lod_mask & min_lod_mask) == min_lod_mask);

   const size_t rec_sz = agx2 ? 32u : AGX3_CDM_DIRECT_LAUNCH_SIZE;
   uint8_t before[AGX3_CDM_DIRECT_LAUNCH_SIZE];
   memcpy(before, record, rec_sz);
   const uint64_t va_before =
      agx2 ? (uint64_t)((const uint32_t *)before)[1]
           : decode_agx3_cdm_program_va(before);
   CHECK(va_before != 0);

   /* 1. Fast path: submitting before any emulation flag activates is a no-op. */
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   CHECK(memcmp(before, record, rec_sz) == 0);

   /* 2. On AGX3, a long storage view AFTER vkEndCommandBuffer() does not
    * concern the fragment shader's fetch, while a long sampled view patches
    * the FS2CS CDM dispatch to the long-texel promoted twin cleanly. */
   uint64_t va_long = va_before;
   uint32_t expected_gen = gen0;
   if (!agx2) {
      p_atomic_set(&f->pdev.long_texel_buffer, HK_LONG_TEXEL_STORAGE);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
      CHECK(memcmp(before, record, rec_sz) == 0);
      p_atomic_set(&f->pdev.long_texel_buffer, HK_LONG_TEXEL_MASK);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_long_texel_mask) ==
            HK_LONG_TEXEL_SAMPLED);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 0);
      expected_gen = gen0 + 1;
      CHECK(p_atomic_read(&f->cmd.pack_gen) == expected_gen);
      CHECK(f->cmd.lazy_twin_bos.size > 0);
      uint8_t after_long[AGX3_CDM_DIRECT_LAUNCH_SIZE];
      memcpy(after_long, record, rec_sz);
      va_long = decode_agx3_cdm_program_va(after_long);
      CHECK(va_long != 0 && va_long != va_before);

      /* Idempotent repeat submit. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == expected_gen);
      CHECK(memcmp(after_long, record, rec_sz) == 0);
   }

   /* 3. Flip border_emulation + min_lod_emulation_mask later: upgrades the
    * FS2CS site (exercising nir_tex_src_lod_bias_min_agx lowering in
    * hk_nir_fs2cs.c end-to-end on both AGX2 and AGX3!). */
   p_atomic_set(&f->pdev.border_emulation, 1);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_mask);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_border) == 1);
   CHECK((p_atomic_read(&f->cmd.lazy_twin_patched_min_lod_mask) &
          min_lod_mask) == min_lod_mask);
   expected_gen++;
   CHECK(p_atomic_read(&f->cmd.pack_gen) == expected_gen);
   CHECK(f->cmd.lazy_twin_bos.size > 0);
   uint8_t after_full[AGX3_CDM_DIRECT_LAUNCH_SIZE];
   memcpy(after_full, record, rec_sz);
   const uint64_t va_full =
      agx2 ? (uint64_t)((const uint32_t *)after_full)[1]
           : decode_agx3_cdm_program_va(after_full);
   CHECK(va_full != 0 && va_full != va_before &&
         (agx2 || va_full != va_long));

   /* Idempotent repeat submit after full patch. */
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == expected_gen);
   CHECK(memcmp(after_full, record, rec_sz) == 0);

   if (agx2) {
      /* Negative guard: AGX2 FS2CS dst_read without raw_tex_desc must fail
       * closed in hk_patch_fs2cs_lazy_twin_site(). */
      struct hk_lazy_twin_site bad_site = site;
      bad_site.fs2cs.key.needs_dst_read = 1;
      bad_site.fs2cs.key.raw_tex_desc = 0;
      struct hk_lazy_twin_patch_alloc bad_alloc = {
         .dev = &f->dev,
         .cmd = &f->cmd,
      };
      struct hk_lazy_twin_staged_patch bad_out = {0};
      CHECK(!hk_patch_fs2cs_lazy_twin_site(&f->dev, &bad_alloc, &bad_site,
                                           vs_api, fs_api, &bad_out));
   }

   /* 4. Stream move/retarget helper updates HK_LAZY_TWIN_SITE_FS2CS too. */
   uint8_t moved_buf[256] = {0};
   struct hk_cs dst_cs = {0};
   const size_t rec_off = (uint8_t *)record - (uint8_t *)f->cs.start;
   memcpy(moved_buf, (uint8_t *)f->cs.start + rec_off, rec_sz);
   hk_cmd_buffer_move_lazy_twin_sites(&dst_cs, &f->cs, moved_buf,
                                      rec_off + rec_sz, rec_off);
   struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(sites[0].cs == &dst_cs && sites[0].record == moved_buf);

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   hk_fs2cs_cache_finish(&f->dev);
   fixture_finish(f);
   free(f);
}

static void
test_fs2cs_block_store_lazy_twin_cap_crossing(
   enum agx_chip chip, enum hk_fs2cs_block_fmt block_fmt,
   enum hk_fs2cs_block_fmt block_fmt1, bool force_full)
{
   const bool two_rt = block_fmt1 != HK_FS2CS_BLOCK_NONE;
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, chip);
   hk_fs2cs_cache_init(&f->dev);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_tbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.minmax_emulation, 0);
   p_atomic_set(&f->pdev.lod_bias_emulation, 0);
   p_atomic_set(&f->pdev.long_texel_buffer, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_plain_fullscreen_vs(), 1,
                    layouts);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT,
                    build_fs2cs_sampled_and_tbuf_fs(two_rt), 1, layouts);
   struct hk_shader *vs_s = &vs_api->variants[HK_VS_VARIANT_HW];
   struct hk_shader *fs_s = &fs_api->variants[0];
   CHECK(vs_s->fs2cs_nir != NULL && fs_s->fs2cs_nir != NULL);

   struct hk_fs2cs_key key = {0};
   key.vs_id = vs_s->fs2cs_id;
   key.fs_id = fs_s->fs2cs_id;
   key.num_verts = 3;
   key.topology = HK_FS2CS_TOPO_TRI_LIST;
   key.rt_count = two_rt ? 2 : 1;
   key.pbe_set = 1;
   key.block_fmt = (uint8_t)block_fmt;
   key.block_fmt1 = (uint8_t)block_fmt1;
   key.no_compute_cprog = agx_chip_native_g15(chip) ? 1 : 0;
   key.rts[0].base_type = HK_FS2CS_RT_FLOAT;
   key.rts[0].clamp_mode = HK_FS2CS_CLAMP_NONE;
   key.rts[0].write_mask = 0xf;
   key.rts[0].fs_loc = 0;
   if (two_rt) {
      key.rts[1].base_type = HK_FS2CS_RT_FLOAT;
      key.rts[1].clamp_mode = HK_FS2CS_CLAMP_NONE;
      key.rts[1].write_mask = 0xf;
      key.rts[1].fs_loc = 1;
   }

   struct hk_shader *fs2cs_cs =
      hk_fs2cs_get_or_compile(&f->dev, vs_s, fs_s, &key, NULL);
   CHECK(fs2cs_cs != NULL && fs2cs_cs->only_linked != NULL);

   struct agx_ptr root_alloc =
      hk_pool_alloc(&f->cmd, sizeof(struct hk_root_descriptor_table), 64);
   CHECK(root_alloc.cpu && root_alloc.gpu);
   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = root_alloc.gpu;
   root_copy.sets[0] = UINT64_C(0x75000000);
   root_copy.sets[1] = UINT64_C(0x76000000);
   root_copy.draw.geometry_params = UINT64_C(0x77000000);
   memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

   void *record = NULL;
   const uint32_t tiles_x = 8, tiles_y = 8, wg_sz = 16;
   CHECK(hk_fs2cs_dispatch_g17p(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                root_alloc.gpu, tiles_x, tiles_y, wg_sz,
                                &record));
   CHECK(record != NULL);

   struct hk_lazy_twin_ref *vs_ref = hk_api_shader_get_lazy_twin_ref(vs_api);
   struct hk_lazy_twin_ref *fs_ref = hk_api_shader_get_lazy_twin_ref(fs_api);
   const uint32_t min_lod_mask =
      fs_api->min_lod_candidate_mask & ~fs_api->min_lod_emulated_mask;
   CHECK(vs_ref != NULL && fs_ref != NULL && min_lod_mask != 0);

   struct hk_lazy_twin_site site = {
      .kind = HK_LAZY_TWIN_SITE_FS2CS,
      .cs = &f->cs,
      .record = record,
      .needs_border = fs_api->border_source != NULL,
      .needs_minmax = fs_api->minmax_source != NULL,
      .lod_bias_trigger_mask =
         fs_api->lod_bias_source ? fs_api->lod_bias_trigger_mask : 0,
      .long_texel_trigger_mask =
         fs_api->long_texel_source ? fs_api->long_texel_trigger_mask : 0,
      .min_lod_unemulated_mask = min_lod_mask,
      .root_gpu = root_alloc.gpu,
      .root_cpu = root_alloc.cpu,
      .root_size = sizeof(root_copy),
      .fs2cs = {
         .vs_ref = vs_ref,
         .fs_ref = fs_ref,
         .key = key,
         .global_size = {tiles_x * wg_sz, tiles_y * wg_sz, 1u},
         .local_size = {wg_sz, wg_sz, 1u},
         .fs_lod_bias_trigger_mask =
            fs_api->lod_bias_source ? fs_api->lod_bias_trigger_mask : 0,
         .fs_long_texel_trigger_mask =
            fs_api->long_texel_source ? fs_api->long_texel_trigger_mask : 0,
      },
   };
   hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);

   /* Activate full emulation (or force_full) so the promoted twin uses more
    * registers than the base shader. Patching MUST succeed (VK_SUCCESS) even
    * if the twin FS/CS crosses block-store performance GPR caps. */
   if (!force_full) {
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, min_lod_mask);
      p_atomic_set(&f->pdev.long_texel_buffer, HK_LONG_TEXEL_MASK);
   }
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_full) ==
         VK_SUCCESS);

   /* Also verify direct patching when the promoted twin FS nr_gprs is above
    * every block-store performance cap (e.g. 120 > 104 / 48 / 32): it must
    * still patch cleanly and never fail into device loss. */
   struct hk_api_shader *fs_twin =
      hk_resolve_emulation_twin_ex(&f->dev, fs_api, force_full, true, false);
   CHECK(fs_twin != NULL);
   fs_twin->variants[0].b.info.nr_gprs = 120;
   struct hk_lazy_twin_patch_alloc palloc = {.dev = &f->dev, .cmd = &f->cmd};
   struct hk_lazy_twin_staged_patch staged = {0};
   CHECK(hk_patch_fs2cs_lazy_twin_site(&f->dev, &palloc, &site, vs_api, fs_twin,
                                       &staged));
   if (!two_rt && agx_chip_native_agx3(chip) && !agx_chip_native_g15(chip)) {
      struct hk_fs2cs_key rolled_key = site.fs2cs.key;
      rolled_key.vs_id = vs_s->fs2cs_id;
      rolled_key.fs_id = fs_twin->variants[0].fs2cs_id;
      rolled_key.roll_block_fast_loop = 1;
      const uint32_t entries_before = f->dev.fs2cs.ht->entries;
      struct hk_shader *cached = hk_fs2cs_get_or_compile(
         &f->dev, vs_s, &fs_twin->variants[0], &rolled_key, NULL);
      CHECK(cached != NULL);
      CHECK(f->dev.fs2cs.ht->entries == entries_before);
   }

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   hk_fs2cs_cache_finish(&f->dev);
   fixture_finish(f);
   free(f);
}

static void
test_fs2cs_late_desc_lazy_twin_patch_for_chip(enum agx_chip chip,
                                              enum hk_fs2cs_block_fmt block_fmt)
{
   test_fs2cs_late_desc_lazy_twin_patch_for_chip_ex(chip, block_fmt,
                                                    HK_FS2CS_BLOCK_NONE);
}

/* On G18G, agx_chip_direct_compute_uniform_dma() is true, so FS2CS must skip
 * compute-bind-point DMA spans in hk_g17p_compute_uniform_ranges() and append
 * each graphics-bind-point DMA span exactly once. */
static void
test_g18g_fs2cs_uniform_dma_no_duplicate(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G18G);
   CHECK(agx_chip_direct_compute_uniform_dma(f->dev.dev.chip));

   struct hk_shader shader = {0};
   shader.info.stage = MESA_SHADER_COMPUTE;
   shader.info.agx3_root_uniform = 0;
   shader.b.info.agx3_uniform_dma_count = 1;
   shader.b.info.agx3_uniform_dma[0] = (struct agx3_uniform_dma_span){
      .source = AGX3_UNIFORM_DMA_POINTER,
      .pointer = 4, /* root + 4 -> descriptor set 0 */
      .offset_B = 16,
      .dest = 32,
      .halfs = 8,
   };

   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = UINT64_C(0x74000000);
   root_copy.sets[0] = UINT64_C(0x77000000);
   f->cmd.state.gfx.descriptors.root.sets[0] = UINT64_C(0x77000000);

   const uint64_t compute_cases[2] = {0, UINT64_C(0x55000000)};
   for (unsigned ci = 0; ci < 2; ++ci) {
      f->cmd.state.cs.descriptors.root.sets[0] = compute_cases[ci];

      struct agx3_ioto_uniform_range ranges[16];
      size_t count = 0;
      CHECK(hk_fs2cs_build_uniform_ranges(&f->cmd, &root_copy, &shader,
                                          root_copy.root_desc_addr, 0, ranges,
                                          ARRAY_SIZE(ranges), &count));

      unsigned dma_matches = 0;
      for (unsigned i = 0; i < count; ++i) {
         if (ranges[i].start_halfs == 32) {
            dma_matches++;
            CHECK(ranges[i].size_halfs == 8);
            CHECK(ranges[i].address == UINT64_C(0x77000010));
         }
      }
      CHECK(dma_matches == 1);
   }

   fixture_finish(f);
   free(f);
}

/* On G18G, consecutive independent FS2CS dispatches elide the preceding
 * launch's trailing flags=5 CDM barrier, matching standalone G18G app
 * dispatches (#3227) and M5 FS2CS. Clearing app_dispatch_end (barrier or
 * overlapping attachment) or pinning the barrier (alias_pin) preserves it, and
 * hitting HK_AGX3D_BATCH_LAUNCHES seals the stream and disarms app_dispatch_end. */
static void
test_g18g_fs2cs_barrier_elision(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G18G);
   CHECK(agx_chip_elide_app_dispatch_barrier(f->dev.dev.chip));

   struct agx_bo *code_bo =
      alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_EXEC | AGX_BO_LOW_VA);
   struct hk_linked_shader linked = {0};
   linked.b.bo = code_bo;
   linked.b.size = 64;
   linked.b.nr_gprs = 16;

   struct hk_shader shader = {0};
   shader.info.stage = MESA_SHADER_COMPUTE;
   shader.b.info.stage = MESA_SHADER_COMPUTE;
   shader.b.info.agx3_staging_known = true;
   shader.info.agx3_root_uniform = 0;
   shader.only_linked = &linked;

   struct agx_ptr root_alloc =
      hk_pool_alloc(&f->cmd, sizeof(struct hk_root_descriptor_table), 64);
   CHECK(root_alloc.cpu && root_alloc.gpu);
   struct hk_root_descriptor_table root_copy = {0};
   root_copy.root_desc_addr = root_alloc.gpu;
   memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

   /* 1. First FS2CS dispatch emits launch + trailing flags=5 strong barrier and
    *    arms app_dispatch_end. */
   void *rec1 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec1));
   CHECK(rec1 == f->cs.start);
   uint8_t *after1 = (uint8_t *)f->cs.current;
   const size_t one_len = (size_t)(after1 - (uint8_t *)f->cs.start);
   CHECK(one_len > AGX3_CDM_BARRIER_SIZE);
   CHECK(f->cs.strong_flush_end == after1);
   CHECK(f->cs.app_dispatch_end == after1);
   CHECK(f->cs.memory_flush_end == NULL);
   CHECK(f->cs.stats.cmds == 1);

   /* 2. Consecutive independent FS2CS dispatch rewinds the 4-byte trailing
    *    barrier from dispatch 1 and re-arms app_dispatch_end. */
   void *rec2 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec2));
   CHECK(rec2 == after1 - AGX3_CDM_BARRIER_SIZE);
   uint8_t *after2 = (uint8_t *)f->cs.current;
   CHECK((size_t)(after2 - after1) == one_len - AGX3_CDM_BARRIER_SIZE);
   CHECK(f->cs.strong_flush_end == after2);
   CHECK(f->cs.app_dispatch_end == after2);
   CHECK(f->cs.stats.cmds == 2);

   /* 3. Disarming app_dispatch_end (as a barrier or overlapping FS2CS pass
    *    does) keeps dispatch 2's trailing flags=5 barrier intact. */
   f->cs.app_dispatch_end = NULL;
   void *rec3 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec3));
   CHECK(rec3 == after2);
   uint8_t *after3 = (uint8_t *)f->cs.current;
   CHECK((size_t)(after3 - after2) == one_len);
   CHECK(f->cs.strong_flush_end == after3);
   CHECK(f->cs.app_dispatch_end == after3);
   CHECK(f->cs.stats.cmds == 3);

   /* 4. Pinning the trailing barrier with alias_pin also preserves it. */
   f->cs.alias_pin = after3;
   void *rec4 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec4));
   CHECK(rec4 == after3);
   uint8_t *after4 = (uint8_t *)f->cs.current;
   CHECK((size_t)(after4 - after3) == one_len);
   CHECK(f->cs.strong_flush_end == after4);
   CHECK(f->cs.app_dispatch_end == after4);
   CHECK(f->cs.stats.cmds == 4);

   /* 5. Reaching HK_AGX3D_BATCH_LAUNCHES seals the stream, appends terminate,
    *    and disarms app_dispatch_end. */
   f->cs.stats.cmds = HK_AGX3D_BATCH_LAUNCHES - 1;
   void *rec5 = NULL;
   CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, &shader, &root_copy,
                              root_alloc.gpu, 4, 4, 8, &rec5));
   CHECK(rec5 == after4 - AGX3_CDM_BARRIER_SIZE);
   CHECK(f->cs.g18_dispatch_sealed);
   CHECK(f->cs.app_dispatch_end == NULL);
   CHECK((uint8_t *)f->cs.current ==
         (uint8_t *)f->cs.strong_flush_end + AGX3_CDM_STREAM_TERMINATE_SIZE);

   fixture_finish(f);
   free(f);
}

static void
test_g18g_preamble_hoist_dispatch(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G18G);
   f->dev.dev.params.features |= DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION |
                                 DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;

   struct agx_bo *code_bo =
      alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_EXEC | AGX_BO_LOW_VA);
   struct hk_linked_shader linked = {0};
   linked.b.bo = code_bo;
   linked.b.size = 64;
   linked.b.nr_gprs = 16;

   struct hk_shader preamble_cs = {0};
   preamble_cs.info.stage = MESA_SHADER_COMPUTE;
   preamble_cs.b.info.stage = MESA_SHADER_COMPUTE;
   preamble_cs.b.info.agx3_staging_known = true;
   preamble_cs.b.info.agx3_staging_halfs = 8;
   preamble_cs.only_linked = &linked;

   f->cmd.current_cs.pre_gfx = &f->cs;
   const uint64_t root_va = UINT64_C(0x76000000);
   const uint64_t out_va = UINT64_C(0x76001000);

   /* 1. With visible completion, G18G emits a memory-scoped flags=5 strong
    *    flush, marks pre_gfx_writes_preamble, and merges g18 resources. */
   CHECK(hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.stats.cmds == 1);
   CHECK(f->cs.strong_flush_end == f->cs.current);
   CHECK(f->cs.memory_flush_end == f->cs.strong_flush_end);
   CHECK(f->cs.pre_gfx_writes_preamble);
   CHECK(f->cs.g18_compute_resources.version == 2);
   CHECK(f->cs.g18_compute_resources.registers_16 == 16);
   CHECK(f->cs.g18_compute_resources.staging_16 == 8);
   CHECK(f->cs.g18_compute_resources.local_size[0] == 1 &&
         f->cs.g18_compute_resources.local_size[1] == 1 &&
         f->cs.g18_compute_resources.local_size[2] == 1);
   CHECK(!f->cs.g18_dispatch_sealed);

   /* 2. Without visible completion or alias scope, memory_flush_end stays NULL
    *    while strong_flush_end still tracks the trailing barrier. */
   f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_COMPUTE_VISIBLE_COMPLETION;
   CHECK(hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.stats.cmds == 2);
   CHECK(f->cs.strong_flush_end == f->cs.current);
   CHECK(f->cs.memory_flush_end == NULL);

   /* 3. Scratch without DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES is refused. */
   linked.b.scratch_size = 256;
   f->dev.dev.params.features &= ~DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;
   CHECK(!hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.stats.cmds == 2);
   linked.b.scratch_size = 0;
   f->dev.dev.params.features |= DRM_ASAHI_FEATURE_G18_COMPUTE_RESOURCES;

   /* 4. Reaching HK_AGX3D_BATCH_LAUNCHES seals the stream and appends terminate. */
   f->cs.stats.cmds = HK_AGX3D_BATCH_LAUNCHES - 1;
   CHECK(hk_dispatch_preamble_cs(&f->cmd, &preamble_cs, root_va, out_va));
   CHECK(f->cs.g18_dispatch_sealed);
   CHECK((uint8_t *)f->cs.current ==
         (uint8_t *)f->cs.strong_flush_end + AGX3_CDM_STREAM_TERMINATE_SIZE);

   f->cmd.current_cs.pre_gfx = NULL;
   fixture_finish(f);
   free(f);
}


static nir_shader *
build_sampled_2d_compute_shader_lod(bool dynamic_lod)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options,
      dynamic_lod ? "lod bias dyn cs" : "lod bias zero cs");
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
   nir_def *lod = dynamic_lod ? nir_fmul_imm(&b, nir_u2f32(&b, tid), 0.125f)
                              : nir_imm_float(&b, 0.0f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *out_ptr = nir_load_push_constant(&b, 1, 64, nir_imm_int(&b, 0),
                                             .base = 0, .range = 8);
   nir_def *addr = nir_iadd(&b, out_ptr, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      &b, addr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(&b, dst, nir_f2u32(&b, nir_channel(&b, &txl->def, 0)), 1);
   return b.shader;
}

static nir_shader *
build_fs2cs_sampled_vs_lod(bool dynamic_lod)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options,
      dynamic_lod ? "fs2cs dyn lod vs" : "fs2cs zero lod vs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "vs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *pos =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "pos");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *uv_out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec2_type(), "uv");
   uv_out->data.location = VARYING_SLOT_VAR0;

   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *x = nir_u2f32(&b, nir_ishl_imm(&b, nir_iand_imm(&b, vid, 1), 1));
   nir_def *y = nir_u2f32(&b, nir_iand_imm(&b, vid, 2));
   nir_def *uv = nir_vec2(&b, x, y);
   nir_def *lod = dynamic_lod ? nir_fmul_imm(&b, nir_u2f32(&b, vid), 0.125f)
                              : nir_imm_float(&b, 0.0f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *p = nir_vec4(&b, nir_fadd_imm(&b, nir_fmul_imm(&b, x, 2.0f), -1.0f),
                         nir_fadd_imm(&b, nir_fmul_imm(&b, y, 2.0f), -1.0f),
                         nir_imm_float(&b, 0.0f), nir_imm_float(&b, 1.0f));
   nir_store_var(&b, pos, p, 0xf);
   nir_store_var(&b, uv_out,
                 nir_fadd(&b, uv, nir_channels(&b, &txl->def, 0x3)), 0x3);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static nir_shader *
build_fs2cs_sampled_fs_lod(bool dynamic_lod)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      dynamic_lod ? "fs2cs dyn lod fs" : "fs2cs zero lod fs");
   b.shader->info.internal = false;

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "fs_sampler");
   tex->data.descriptor_set = 0;
   tex->data.binding = 0;

   nir_variable *uv_in =
      nir_variable_create(b.shader, nir_var_shader_in, glsl_vec2_type(), "uv");
   uv_in->data.location = VARYING_SLOT_VAR0;
   uv_in->data.interpolation = INTERP_MODE_SMOOTH;

   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;

   nir_def *uv = nir_load_var(&b, uv_in);
   nir_def *lod = dynamic_lod ? nir_channel(&b, uv, 0) : nir_imm_float(&b, 0.0f);
   nir_deref_instr *deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_store_var(&b, out, &txl->def, 0xf);
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

/* Verify reusable command-buffer LOD-bias mask transitions across:
 *   0 -> NONZERO_ONLY -> unchanged -> ALL|NONZERO_ONLY -> unchanged
 * for:
 *  1. Mixed compute CB (txl(0) + txl(dyn)): NONZERO_ONLY patches only txl(dyn),
 *     ALL|NONZERO_ONLY patches only txl(0) and skips already-promoted txl(dyn).
 *  2. txl(dyn)-only compute CB: NONZERO_ONLY -> ALL|NONZERO_ONLY allocates zero
 *     new BOs, leaves pack_gen & record bytes untouched, and advances
 *     lazy_twin_patched_lod_bias_mask so later submits stay on the fast path.
 *  3. Mixed-trigger FS2CS site (VS txl(dyn), FS txl(0)): NONZERO_ONLY promotes
 *     VS, ALL|NONZERO_ONLY still promotes FS (does not falsely skip).
 *  4. FS-only txl(dyn) FS2CS site: NONZERO_ONLY -> ALL|NONZERO_ONLY skips
 *     redundant re-patching cleanly. */
static void
test_agx3_lod_bias_reusable_cb_transitions(enum agx_chip chip)
{
   /* --- 1. Mixed compute CB: txl(0) + txl(dyn) --- */
   {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, chip);
      struct hk_descriptor_set_layout *late_layout =
         create_late_sampler_layout(&f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.minmax_emulation, 0);
      p_atomic_set(&f->pdev.lod_bias_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

      struct hk_api_shader *cs_zero =
         compile_stage(&f->dev, MESA_SHADER_COMPUTE,
                       build_sampled_2d_compute_shader_lod(false), 1, layouts);
      struct hk_api_shader *cs_dyn =
         compile_stage(&f->dev, MESA_SHADER_COMPUTE,
                       build_sampled_2d_compute_shader_lod(true), 1, layouts);
      CHECK(cs_zero->lod_bias_source != NULL && !cs_zero->lod_bias_emulating);
      CHECK(cs_dyn->lod_bias_source != NULL && !cs_dyn->lod_bias_emulating);
      CHECK(cs_zero->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_ALL);
      CHECK(cs_dyn->lod_bias_trigger_mask ==
            (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));

      f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
      f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
      hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

      f->cmd.state.cs.shader = cs_zero;
      hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
      f->cmd.state.cs.shader = cs_dyn;
      hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

      CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 2);
      struct hk_lazy_twin_site *sites =
         hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
      CHECK(sites[0].lod_bias_trigger_mask == HK_LOD_BIAS_EMU_ALL);
      CHECK(sites[1].lod_bias_trigger_mask ==
            (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));

      uint8_t before[2][40];
      memcpy(before[0], sites[0].record, 40);
      memcpy(before[1], sites[1].record, 40);

      struct vk_command_buffer *cmd_vk = &f->cmd.vk;
      const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);

      /* State 0: no-op. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
      CHECK(f->cmd.lazy_twin_bos.size == 0);
      CHECK(memcmp(before[0], sites[0].record, 40) == 0);
      CHECK(memcmp(before[1], sites[1].record, 40) == 0);

      /* State 0 -> NONZERO_ONLY: only txl(dyn) patched; txl(0) untouched. */
      p_atomic_set(&f->pdev.lod_bias_emulation, HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_lod_bias_mask) ==
            HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(memcmp(before[0], sites[0].record, 40) == 0);
      CHECK(decode_agx3_cdm_program_va(sites[1].record) !=
            decode_agx3_cdm_program_va(before[1]));

      struct hk_api_shader *dyn_twin_nz =
         hk_resolve_emulation_twin_ex(&f->dev, cs_dyn, false, false, false);
      CHECK(dyn_twin_nz && dyn_twin_nz != cs_dyn &&
            dyn_twin_nz->lod_bias_emulating);

      uint8_t after_nz[2][40];
      memcpy(after_nz[0], sites[0].record, 40);
      memcpy(after_nz[1], sites[1].record, 40);

      /* Unchanged repeat submit at NONZERO_ONLY: no-op. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(memcmp(after_nz[0], sites[0].record, 40) == 0);
      CHECK(memcmp(after_nz[1], sites[1].record, 40) == 0);

      /* NONZERO_ONLY -> ALL|NONZERO_ONLY: only txl(0) patched; txl(dyn) bytes
       * remain bit-for-bit identical and cached twin pointer is unchanged. */
      p_atomic_set(&f->pdev.lod_bias_emulation,
                   HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_lod_bias_mask) ==
            (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));
      CHECK(decode_agx3_cdm_program_va(sites[0].record) !=
            decode_agx3_cdm_program_va(before[0]));
      CHECK(memcmp(after_nz[1], sites[1].record, 40) == 0);
      CHECK(hk_resolve_emulation_twin_ex(&f->dev, cs_dyn, false, false,
                                         false) == dyn_twin_nz);

      uint8_t after_all[2][40];
      memcpy(after_all[0], sites[0].record, 40);
      memcpy(after_all[1], sites[1].record, 40);

      /* Unchanged repeat submit at ALL|NONZERO_ONLY: no-op. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
      CHECK(memcmp(after_all[0], sites[0].record, 40) == 0);
      CHECK(memcmp(after_all[1], sites[1].record, 40) == 0);

      hk_api_shader_destroy(&f->dev.vk, &cs_zero->vk, NULL);
      hk_api_shader_destroy(&f->dev.vk, &cs_dyn->vk, NULL);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }

   /* --- 2. txl(dyn)-only compute CB: NONZERO_ONLY -> ALL is zero-work --- */
   {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, chip);
      struct hk_descriptor_set_layout *late_layout =
         create_late_sampler_layout(&f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.minmax_emulation, 0);
      p_atomic_set(&f->pdev.lod_bias_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

      struct hk_api_shader *cs_dyn =
         compile_stage(&f->dev, MESA_SHADER_COMPUTE,
                       build_sampled_2d_compute_shader_lod(true), 1, layouts);
      CHECK(cs_dyn->lod_bias_trigger_mask ==
            (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));

      f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
      f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
      hk_root_mark_dirty(&f->cmd.state.cs.descriptors);
      f->cmd.state.cs.shader = cs_dyn;
      hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);

      struct hk_lazy_twin_site *site =
         hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
      struct vk_command_buffer *cmd_vk = &f->cmd.vk;
      const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);

      p_atomic_set(&f->pdev.lod_bias_emulation, HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      const size_t bos_after_nz = f->cmd.lazy_twin_bos.size;
      CHECK(bos_after_nz > 0);
      uint8_t after_nz[40];
      memcpy(after_nz, site->record, 40);

      p_atomic_set(&f->pdev.lod_bias_emulation,
                   HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(f->cmd.lazy_twin_bos.size == bos_after_nz);
      CHECK(memcmp(after_nz, site->record, 40) == 0);
      CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_lod_bias_mask) ==
            (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));

      /* Subsequent submit takes the fast path with zero work. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(f->cmd.lazy_twin_bos.size == bos_after_nz);
      CHECK(memcmp(after_nz, site->record, 40) == 0);

      hk_api_shader_destroy(&f->dev.vk, &cs_dyn->vk, NULL);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }

   /* --- 3 & 4. FS2CS reusable CB: mixed-trigger (VS dyn + FS zero) vs
    *            FS-only dyn trigger --- */
   for (unsigned mixed = 0; mixed < 2; ++mixed) {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, chip);
      hk_fs2cs_cache_init(&f->dev);

      struct hk_descriptor_set_layout *late_layout =
         create_late_sampler_layout(&f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
      struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.minmax_emulation, 0);
      p_atomic_set(&f->pdev.lod_bias_emulation, 0);
      p_atomic_set(&f->pdev.long_texel_buffer, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

      struct hk_api_shader *vs_api = compile_stage(
         &f->dev, MESA_SHADER_VERTEX,
         mixed ? build_fs2cs_sampled_vs_lod(true) : build_plain_fullscreen_vs(),
         1, layouts);
      struct hk_api_shader *fs_api = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_fs2cs_sampled_fs_lod(!mixed), 1, layouts);
      CHECK(vs_api->variants[HK_VS_VARIANT_HW].fs2cs_nir != NULL);
      CHECK(fs_api->variants[0].fs2cs_nir != NULL);
      if (mixed) {
         CHECK(vs_api->lod_bias_trigger_mask ==
               (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));
         CHECK(fs_api->lod_bias_trigger_mask == HK_LOD_BIAS_EMU_ALL);
      } else {
         CHECK(vs_api->lod_bias_source == NULL);
         CHECK(fs_api->lod_bias_trigger_mask ==
               (HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY));
      }

      struct hk_shader *vs_s = &vs_api->variants[HK_VS_VARIANT_HW];
      struct hk_shader *fs_s = &fs_api->variants[0];
      struct hk_fs2cs_key key = {0};
      key.vs_id = vs_s->fs2cs_id;
      key.fs_id = fs_s->fs2cs_id;
      key.num_verts = 3;
      key.topology = HK_FS2CS_TOPO_TRI_LIST;
      key.rt_count = 1;
      key.pbe_set = 1;
      key.rts[0].base_type = HK_FS2CS_RT_FLOAT;
      key.rts[0].clamp_mode = HK_FS2CS_CLAMP_UNORM;
      key.rts[0].write_mask = 0xf;
      key.rts[0].fs_loc = 0;

      struct hk_shader *fs2cs_cs =
         hk_fs2cs_get_or_compile(&f->dev, vs_s, fs_s, &key, NULL);
      CHECK(fs2cs_cs != NULL && fs2cs_cs->only_linked != NULL);

      struct agx_ptr root_alloc =
         hk_pool_alloc(&f->cmd, sizeof(struct hk_root_descriptor_table), 64);
      CHECK(root_alloc.cpu && root_alloc.gpu);
      struct hk_root_descriptor_table root_copy = {0};
      root_copy.root_desc_addr = root_alloc.gpu;
      root_copy.sets[0] = UINT64_C(0x75000000);
      root_copy.sets[1] = UINT64_C(0x76000000);
      memcpy(root_alloc.cpu, &root_copy, sizeof(root_copy));

      void *record = NULL;
      if (agx_chip_hal300_path(chip)) {
         CHECK(hk_fs2cs_dispatch_m5(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                    root_alloc.gpu, 8, 8, 8, &record));
      } else {
         CHECK(hk_fs2cs_dispatch_g17p(&f->cmd, &f->cs, fs2cs_cs, &root_copy,
                                      root_alloc.gpu, 8, 8, 8, &record));
      }
      CHECK(record != NULL);

      const uint8_t vs_lb =
         vs_api->lod_bias_source ? vs_api->lod_bias_trigger_mask : 0;
      const uint8_t fs_lb =
         fs_api->lod_bias_source ? fs_api->lod_bias_trigger_mask : 0;
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_FS2CS,
         .cs = &f->cs,
         .record = record,
         .lod_bias_trigger_mask = vs_lb | fs_lb,
         .root_gpu = root_alloc.gpu,
         .root_cpu = root_alloc.cpu,
         .root_size = sizeof(root_copy),
         .fs2cs = {
            .vs_ref = hk_api_shader_get_lazy_twin_ref(vs_api),
            .fs_ref = hk_api_shader_get_lazy_twin_ref(fs_api),
            .key = key,
            .global_size = {64u, 64u, 1u},
            .local_size = {8u, 8u, 1u},
            .vs_lod_bias_trigger_mask = vs_lb,
            .fs_lod_bias_trigger_mask = fs_lb,
         },
      };
      hk_cmd_buffer_note_lazy_twin_site(&f->cmd, &site);

      struct vk_command_buffer *cmd_vk = &f->cmd.vk;
      const uint32_t gen0 = p_atomic_read(&f->cmd.pack_gen);
      const uint64_t va0 = decode_agx3_cdm_program_va(record);
      CHECK(va0 != 0);

      /* State 0: no-op. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0);
      CHECK(decode_agx3_cdm_program_va(record) == va0);

      /* State 0 -> NONZERO_ONLY: patches (VS in mixed, FS in fs-only). */
      p_atomic_set(&f->pdev.lod_bias_emulation, HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      const uint64_t va_nz = decode_agx3_cdm_program_va(record);
      CHECK(va_nz != 0 && va_nz != va0);
      const size_t bos_nz = f->cmd.lazy_twin_bos.size;

      /* Unchanged repeat at NONZERO_ONLY: no-op. */
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
      CHECK(decode_agx3_cdm_program_va(record) == va_nz);

      /* NONZERO_ONLY -> ALL|NONZERO_ONLY:
       *  - mixed: MUST still patch FS (pack_gen == gen0 + 2, VA changes again).
       *  - fs-only: MUST skip (pack_gen == gen0 + 1, VA & BOs unchanged). */
      p_atomic_set(&f->pdev.lod_bias_emulation,
                   HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      if (mixed) {
         CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 2);
         const uint64_t va_all = decode_agx3_cdm_program_va(record);
         CHECK(va_all != 0 && va_all != va_nz);
      } else {
         CHECK(p_atomic_read(&f->cmd.pack_gen) == gen0 + 1);
         CHECK(f->cmd.lazy_twin_bos.size == bos_nz);
         CHECK(decode_agx3_cdm_program_va(record) == va_nz);
      }

      /* Repeat at ALL|NONZERO_ONLY: fast path no-op. */
      const uint32_t gen_final = p_atomic_read(&f->cmd.pack_gen);
      const size_t bos_final = f->cmd.lazy_twin_bos.size;
      const uint64_t va_final = decode_agx3_cdm_program_va(record);
      CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
            VK_SUCCESS);
      CHECK(p_atomic_read(&f->cmd.pack_gen) == gen_final);
      CHECK(f->cmd.lazy_twin_bos.size == bos_final);
      CHECK(decode_agx3_cdm_program_va(record) == va_final);

      hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, NULL);
      hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, NULL);
      hk_fs2cs_cache_finish(&f->dev);
      free(late_layout);
      fixture_finish(f);
      free(f);
   }
}

/* What gives a late-bound compute shader a lazy twin. */
enum lazy_source {
   LAZY_BORDER,
   LAZY_MIN_LOD,
   LAZY_LOD_BIAS,
   LAZY_MINMAX,
   LAZY_LONG_TEXEL,
   LAZY_SOURCE_COUNT,
};

static const char *const lazy_source_names[LAZY_SOURCE_COUNT] = {
   [LAZY_BORDER] = "custom border",
   [LAZY_MIN_LOD] = "view minLod",
   [LAZY_LOD_BIAS] = "sampler LOD bias",
   [LAZY_MINMAX] = "sampler min/max",
   [LAZY_LONG_TEXEL] = "long texel buffer",
};

/* What creating the first object that needs the emulation does. */
static void
need_emulation(struct patch_fixture *f, enum lazy_source source)
{
   switch (source) {
   case LAZY_BORDER:
      p_atomic_set(&f->pdev.border_emulation, 1);
      p_atomic_set(&f->pdev.border_desc_buffer_used, HK_BORDER_SAMPLER_CUSTOM);
      p_atomic_set(&f->pdev.has_rgba4_image, 1);
      p_atomic_inc(&f->pdev.border_desc_update_gen);
      break;
   case LAZY_MIN_LOD:
      p_atomic_set(
         &f->pdev.min_lod_emulation_mask,
         HK_MIN_LOD_CLASS_BIT(HK_MIN_LOD_DIM_2D, HK_MIN_LOD_TYPE_FLOAT));
      break;
   case LAZY_LOD_BIAS:
      p_atomic_set(&f->pdev.lod_bias_emulation,
                   HK_LOD_BIAS_EMU_ALL | HK_LOD_BIAS_EMU_NONZERO_ONLY);
      break;
   case LAZY_MINMAX:
      p_atomic_set(&f->pdev.minmax_emulation, 1);
      p_atomic_set(&f->pdev.minmax_desc_buffer_used, 1);
      p_atomic_inc(&f->pdev.minmax_desc_update_gen);
      break;
   case LAZY_LONG_TEXEL:
      p_atomic_set(&f->pdev.long_texel_buffer, HK_LONG_TEXEL_SAMPLED);
      break;
   default:
      CHECK(!"a lazy source");
   }
}

static bool
emulates(const struct hk_api_shader *api, enum lazy_source source)
{
   switch (source) {
   case LAZY_BORDER:
      return api->border_emulating;
   case LAZY_MIN_LOD:
      return api->min_lod_emulating;
   case LAZY_LOD_BIAS:
      return api->lod_bias_emulating;
   case LAZY_MINMAX:
      return api->minmax_emulating;
   case LAZY_LONG_TEXEL:
      return api->long_texel_lowered;
   default:
      return false;
   }
}

/* Store `value` at the address in the push constants plus four bytes per
 * invocation. */
static void
store_to_push_address(nir_builder *b, nir_def *tid, nir_def *value)
{
   nir_def *base = nir_load_push_constant(b, 1, 64, nir_imm_int(b, 0),
                                          .base = 0, .range = 8);
   nir_def *addr = nir_iadd(b, base, nir_ishl_imm(b, nir_u2u64(b, tid), 2));
   nir_deref_instr *dst = nir_build_deref_cast_with_alignment(
      b, addr, nir_var_mem_global, glsl_uint_type(), 0, 4, 0);
   nir_store_deref(b, dst, value, 1);
}

static nir_shader *
build_texel_buffer_compute_shader(enum glsl_base_type base_type)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "late desc texel buffer cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *texel = fetch_texel_buffer(&b, base_type, tid);
   store_to_push_address(&b, tid, nir_channel(&b, texel, 0));
   return b.shader;
}

/* An application's compute shader that uses no descriptors. */
static nir_shader *
build_plain_compute_shader(void)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &agx_nir_options, "plain cs");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 32;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   store_to_push_address(&b, tid, tid);
   return b.shader;
}

/* Sample the texture at binding 0 and write the storage image at binding 1. */
static nir_shader *
build_sampled_2d_image_write_compute_shader(void)
{
   nir_shader *nir = build_sampled_2d_compute_shader();
   nir_builder b =
      nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(nir)));

   nir_variable *img = nir_variable_create(
      nir, nir_var_image,
      glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "img");
   img->data.descriptor_set = 0;
   img->data.binding = 1;
   img->data.image.format = PIPE_FORMAT_R32_UINT;
   img->data.access = ACCESS_NON_READABLE;

   nir_def *tid = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *texel = nir_vec4(&b, tid, zero, zero, zero);
   nir_image_deref_store(&b, &nir_build_deref_var(&b, img)->def, texel,
                         nir_undef(&b, 1, 32), texel, zero,
                         .image_dim = GLSL_SAMPLER_DIM_2D,
                         .format = PIPE_FORMAT_R32_UINT,
                         .access = ACCESS_NON_READABLE,
                         .src_type = nir_type_uint32);
   return nir;
}

static struct patch_fixture *
batch_fixture_create(enum agx_chip chip, uint64_t features)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, chip);
   f->dev.dev.params.features |= features;
   f->dev.rodata.bo = alloc_fake_bo(&f->dev.dev, 4096, AGX_BO_LOW_VA);
   if (!agx_dev_native_indirect_groups(&f->dev.dev))
      f->dev.g17p_grid_helper = compile_grid_helper(&f->dev);
   return f;
}

static void
batch_fixture_destroy(struct patch_fixture *f)
{
   if (f->dev.g17p_grid_helper) {
      hk_api_shader_destroy(&f->dev.vk, &f->dev.g17p_grid_helper->vk,
                            &f->dev.vk.alloc);
   }
   fixture_finish(f);
   free(f);
}

/* Bind a descriptor buffer as set 0. */
static void
bind_late_set(struct patch_fixture *f, bool embedded_samplers)
{
   struct hk_descriptor_state *desc = &f->cmd.state.cs.descriptors;
   desc->root.sets[0] = UINT64_C(0x75000000);
   desc->set_sizes[0] = 4096;
   desc->buffer_active = BITFIELD_BIT(0);
   desc->embedded_samplers_mask = embedded_samplers ? BITFIELD_BIT(0) : 0;
   hk_root_mark_dirty(desc);
}

/* Compile and bind a shader with late-bound descriptors that `source` alone
 * can give a twin. */
static struct hk_api_shader *
bind_lazy_compute_shader(struct patch_fixture *f, enum lazy_source source,
                         struct hk_descriptor_set_layout **layout_out)
{
   const bool texel_buffer = source == LAZY_LONG_TEXEL;
   struct hk_descriptor_set_layout *layout = create_late_layout(
      &f->pdev,
      texel_buffer ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};

   /* A shader compiled while an emulation is needed has it from the start.
    * Custom border (without assume_border_emulation) and min/max are left to a
    * twin, so enable assume_border_emulation for non-border cases and scope the
    * descriptor state below. */
   for (unsigned other = 0; other < LAZY_SOURCE_COUNT; ++other) {
      if (other != source && other != LAZY_MINMAX)
         need_emulation(f, other);
   }

   f->inst.drirc.performance.assume_border_emulation = (source != LAZY_BORDER);
   struct hk_api_shader *api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      texel_buffer ? build_texel_buffer_compute_shader(GLSL_TYPE_UINT)
                   : build_sampled_2d_compute_shader(),
      1, layouts);
   f->inst.drirc.performance.assume_border_emulation = false;
   CHECK(api->late_desc_lazy_twin && api->lazy_twin_ref);
   CHECK((api->border_source != NULL) == (source == LAZY_BORDER));
   CHECK((api->min_lod_source != NULL) == (source == LAZY_MIN_LOD));
   CHECK((api->lod_bias_source != NULL) == (source == LAZY_LOD_BIAS));
   CHECK((api->long_texel_source != NULL) == (source == LAZY_LONG_TEXEL));
   CHECK(api->minmax_source || source != LAZY_MINMAX);
   CHECK(!emulates(api, source));

   f->cmd.state.cs.shader = api;
   bind_late_set(f, source != LAZY_MINMAX);
   if (source == LAZY_BORDER)
      f->cmd.state.cs.descriptors.deferred_rgba4_sets_mask = BITFIELD_BIT(0);
   *layout_out = layout;
   return api;
}

/* The push constants of launch `i`, which tell its root from the others'. */
static uint64_t
launch_push(unsigned i)
{
   return UINT64_C(0x77000000) + i * UINT64_C(0x1000);
}

static void
push_for_launch(struct patch_fixture *f, unsigned i)
{
   const uint64_t push = launch_push(i);
   const VkPushConstantsInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
      .size = sizeof(push),
      .pValues = &push,
   };
   hk_CmdPushConstants2KHR(hk_cmd_buffer_to_handle(&f->cmd), &info);
}

static void
record_indirect(struct patch_fixture *f, unsigned i)
{
   push_for_launch(f, i);
   const VkDispatchIndirect2InfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_DISPATCH_INDIRECT_2_INFO_KHR,
      .addressRange = {
         .address = UINT64_C(0x76000000) + i * 16,
         .size = sizeof(VkDispatchIndirectCommand),
      },
      .addressFlags = VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR,
   };
   hk_CmdDispatchIndirect2KHR(hk_cmd_buffer_to_handle(&f->cmd), &info);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
}

/* `count` launches must wait in the batch of `cs`. */
static void
check_batched(enum agx_chip chip, const struct hk_cs *cs, unsigned count,
              const char *what)
{
   const unsigned pending = util_dynarray_num_elements(
      &cs->pending_indirect, struct hk_g17p_pending_indirect);
   if (pending != count) {
      fprintf(stderr,
              "FAIL: chip %u: %u of %u indirect dispatches batched: %s\n", chip,
              pending, count, what);
      abort();
   }
}

/* The records of a native AGX3 compute stream: D for a direct launch, G for a
 * Mode-1 indirect-groups launch, I for a Mode-2 compact indirect launch, B for
 * a barrier. */
struct cdm_records {
   char kinds[40];
   const uint8_t *at[40];
   unsigned count;
};

static struct cdm_records
parse_cdm_records(const void *start, const void *end)
{
   struct cdm_records r = {0};
   const uint8_t *p = start;
   while (p < (const uint8_t *)end) {
      const size_t left = (const uint8_t *)end - p;
      CHECK(left >= 4 && r.count + 1 < ARRAY_SIZE(r.kinds));
      const uint32_t word0 = agx3_cmdstream_load_le32(p);
      const uint32_t type = word0 >> 29;
      /* A terminate ends the stream. */
      if (type == 2)
         break;
      CHECK(type == 0 || type == 3);
      const uint32_t mode = (word0 >> 27) & 3;
      CHECK(type == 3 || mode <= 2);
      const size_t size =
         type == 3   ? AGX3_CDM_BARRIER_SIZE
         : mode == 2 ? AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE
         : mode == 1 ? AGX3_G17P_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE
                     : AGX3_CDM_DIRECT_LAUNCH_SIZE;
      CHECK(size <= left);
      r.kinds[r.count] =
         type == 3 ? 'B' : mode == 2 ? 'I' : mode == 1 ? 'G' : 'D';
      r.at[r.count++] = p;
      p += size;
   }
   return r;
}

static struct cdm_records
parse_cdm_launches(const void *start, const void *end)
{
   const struct cdm_records all = parse_cdm_records(start, end);
   struct cdm_records r = {0};
   for (unsigned i = 0; i < all.count; ++i) {
      if (all.kinds[i] == 'B')
         continue;
      r.kinds[r.count] = all.kinds[i];
      r.at[r.count++] = all.at[i];
   }
   return r;
}

static void
check_kinds(const struct cdm_records *r, const char *expected)
{
   if (strcmp(r->kinds, expected)) {
      fprintf(stderr, "FAIL: the stream holds %s, not %s\n", r->kinds,
              expected);
      abort();
   }
}

/* A copy of the bytes in [start, end). */
static uint8_t *
snapshot(const void *start, const void *end)
{
   const size_t size = (const uint8_t *)end - (const uint8_t *)start;
   uint8_t *copy = malloc(size);
   CHECK(copy);
   memcpy(copy, start, size);
   return copy;
}

/* Since `before` was copied from [start, end), only the program words of the
 * launches that `sites` name may have changed. */
static void
check_only_programs_changed(const uint8_t *before, const void *start,
                            const void *end,
                            const struct hk_lazy_twin_site *sites,
                            unsigned count)
{
   const uint8_t *now = start;
   const size_t size = (const uint8_t *)end - now;
   uint8_t *expected = malloc(size);
   CHECK(expected);
   memcpy(expected, before, size);
   for (unsigned i = 0; i < count; ++i) {
      const uint8_t *record = sites[i].record;
      CHECK(record >= now && record + 16 <= now + size);
      memcpy(expected + (record - now), record, 16);
   }
   CHECK(memcmp(expected, now, size) == 0);
   free(expected);
}

static const uint8_t *
fake_bo_map(uint64_t address)
{
   for (unsigned i = 0; i < fake_bo_next; ++i) {
      const struct fake_bo_slot *slot = &fake_bos[i];
      if (address >= slot->va.addr && address - slot->va.addr < slot->va.size_B)
         return slot->data + (address - slot->va.addr);
   }
   return NULL;
}

/* The 64 bits at `offset` in the root that a program loads. A root starts with
 * its own address. */
static uint64_t
loaded_root_u64(const struct captured_ranges *program, size_t offset)
{
   for (unsigned i = 0; i < program->count; ++i) {
      const uint64_t address = program->ranges[i].address;
      const uint8_t *map = fake_bo_map(address);
      uint64_t self;
      if (!map)
         continue;
      memcpy(&self, map, sizeof(self));
      if (self != address)
         continue;
      uint64_t value;
      memcpy(&value, map + offset, sizeof(value));
      return value;
   }
   CHECK(!"a program that loads its root");
   return 0;
}

static uint64_t
loaded_push(const struct captured_ranges *program)
{
   return loaded_root_u64(program, hk_root_descriptor_offset(push));
}

/* Submit as hk_queue_submit() does. Every site must now launch `twin`, each
 * with the push constants `launches` gives. */
static void
submit_and_check_twins(struct patch_fixture *f, struct hk_api_shader *twin,
                       bool force_full, const unsigned *launches,
                       unsigned count)
{
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == count);
   uint8_t before[8][AGX3_CDM_DIRECT_LAUNCH_SIZE];
   size_t record_sizes[8];
   CHECK(count <= ARRAY_SIZE(before) &&
         count <= ARRAY_SIZE(captured_compute.programs));
   for (unsigned i = 0; i < count; ++i) {
      const uint32_t mode = (agx3_cmdstream_load_le32(sites[i].record) >> 27) & 3;
      record_sizes[i] =
         mode == 2   ? AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE
         : mode == 1 ? AGX3_G17P_NATIVE_INDIRECT_GROUPS_LAUNCH_SIZE
                     : AGX3_CDM_DIRECT_LAUNCH_SIZE;
      memcpy(before[i], sites[i].record, record_sizes[i]);
   }

   captured_compute.program_count = 0;
   const uint32_t pack_gen = p_atomic_read(&f->cmd.pack_gen);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_full) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == pack_gen + 1);
   CHECK(captured_compute.program_count == count);

   const struct hk_linked_shader *linked = hk_only_variant(twin)->only_linked;
   const uint64_t shader_va = linked->b.bo->va->addr + linked->b.entry_offset;
   const size_t heap_offset = hk_root_descriptor_offset(sampler_heap_address);
   for (unsigned i = 0; i < count; ++i) {
      const uint8_t *record = sites[i].record;
      const uint64_t program_va = decode_agx3_cdm_program_va(record);
      CHECK(program_va != 0);
      CHECK(program_va != decode_agx3_cdm_program_va(before[i]));
      for (unsigned j = 0; j < i; ++j)
         CHECK(program_va != decode_agx3_cdm_program_va(sites[j].record));

      CHECK(captured_compute.shader_vas[i] == shader_va);
      CHECK(loaded_push(&captured_compute.programs[i]) ==
            launch_push(launches[i]));
      if (hk_shader_root_size(hk_only_variant(twin)) > heap_offset) {
         CHECK(loaded_root_u64(&captured_compute.programs[i], heap_offset) ==
               f->sampler_bo->va->addr);
      }
      check_disjoint_ranges(&captured_compute.programs[i]);

      /* The launch keeps its mode, and its grid after the program words. */
      CHECK(((agx3_cmdstream_load_le32(record) ^
              agx3_cmdstream_load_le32(before[i])) &
             ~UINT32_C(0x07ffffff)) == 0);
      CHECK(memcmp(record + 16, before[i] + 16, record_sizes[i] - 16) == 0);
   }
}

/* Indirect dispatches of a shader that can still get a twin batch on legacy
 * G15 (helpers, barrier, Mode-2 launches) and emit inline Mode-1 GROUPS_MODE
 * launches on HAL200 and TI-spill G15. The twin replaces the shader of each
 * launch at submit, and nothing else. */
static void
test_batched_indirect_lazy_twin(enum agx_chip chip, uint64_t features,
                                enum lazy_source source, bool force_full)
{
   enum { BATCH = 4 };
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api = bind_lazy_compute_shader(f, source, &layout);

   for (unsigned i = 0; i < BATCH; ++i) {
      record_indirect(f, i);
      check_batched(chip, &f->cs, native_groups ? 0 : i + 1,
                    lazy_source_names[source]);
   }
   struct cdm_records r = parse_cdm_records(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GGGGB" : "DDDDB");

   hk_flush_pending_indirect(&f->cmd, &f->cs);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   check_batched(chip, &f->cs, 0, "after the flush");
   r = parse_cdm_records(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GGGGB" : "DDDDBIIIIB");

   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == BATCH);
   CHECK(f->cs.lazy_twin_sites == BATCH);
   for (unsigned i = 0; i < BATCH; ++i) {
      CHECK(sites[i].kind == HK_LAZY_TWIN_SITE_AGX3_CDM_INDIRECT);
      CHECK(sites[i].cs == &f->cs);
      CHECK(sites[i].record == r.at[native_groups ? i : BATCH + 1 + i]);
      CHECK(sites[i].needs_border == (source == LAZY_BORDER));
      CHECK(sites[i].needs_minmax == (source == LAZY_MINMAX));
      CHECK((sites[i].long_texel_trigger_mask != 0) ==
            (source == LAZY_LONG_TEXEL));
      CHECK((sites[i].lod_bias_trigger_mask != 0) == (source == LAZY_LOD_BIAS));
      CHECK((sites[i].min_lod_unemulated_mask != 0) ==
            (source == LAZY_MIN_LOD));
   }

   /* Nothing needs the twin yet. */
   const void *end = f->cs.current;
   uint8_t *before = snapshot(f->cs.start, end);
   const size_t size = (const uint8_t *)end - (const uint8_t *)f->cs.start;
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   CHECK(memcmp(before, f->cs.start, size) == 0);

   if (!force_full)
      need_emulation(f, source);
   struct hk_api_shader *twin = hk_resolve_emulation_twin_ex(
      &f->dev, api, force_full, source == LAZY_BORDER, source == LAZY_MINMAX);
   CHECK(twin && twin != api && emulates(twin, source));
   if (source == LAZY_MINMAX) {
      /* Only the twin reads the sampler heap, whose address the recorded roots
       * do not hold. */
      const size_t heap = hk_root_descriptor_offset(sampler_heap_address);
      CHECK(hk_shader_root_size(hk_only_variant(twin)) > heap);
      for (unsigned i = 0; i < BATCH; ++i)
         CHECK(sites[i].root_size <= heap);
   }
   static const unsigned launches[BATCH] = {0, 1, 2, 3};
   submit_and_check_twins(f, twin, force_full, launches, BATCH);
   check_only_programs_changed(before, f->cs.start, end, sites, BATCH);

   /* The next submission has nothing left to patch. */
   uint8_t *patched = snapshot(f->cs.start, end);
   const uint32_t pack_gen = p_atomic_read(&f->cmd.pack_gen);
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, force_full) ==
         VK_SUCCESS);
   CHECK(p_atomic_read(&f->cmd.pack_gen) == pack_gen);
   CHECK(memcmp(patched, f->cs.start, size) == 0);

   /* A dispatch recorded from now on uses the twin directly. Its launch has
    * the same resource words as the patched ones. */
   need_emulation(f, source);
   record_indirect(f, BATCH);
   CHECK(f->cmd.state.cs.shader == twin);
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   /* Inline Mode-1 overlaps the prior dispatch by dropping its trailing weak
    * barrier, so the new launch starts at end - AGX3_CDM_BARRIER_SIZE. */
   const void *tail_start =
      native_groups ? (const uint8_t *)end - AGX3_CDM_BARRIER_SIZE : end;
   r = parse_cdm_records(tail_start, f->cs.current);
   check_kinds(&r, native_groups ? "GB" : "DBIB");
   const uint8_t *fresh = r.at[native_groups ? 0 : 2];
   for (unsigned i = 0; i < BATCH; ++i) {
      const uint8_t *record = sites[i].record;
      CHECK(agx3_cmdstream_load_le32(record) ==
            agx3_cmdstream_load_le32(fresh));
      CHECK(((agx3_cmdstream_load_le32(record + 4) ^
              agx3_cmdstream_load_le32(fresh + 4)) &
             UINT32_C(0x003fffff)) == 0);
   }

   free(before);
   free(patched);
   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

/* Indirect launches mixed with a shader without a twin and a direct dispatch:
 * each site still names its own launch. */
static void
test_batched_indirect_mixed(enum agx_chip chip, uint64_t features)
{
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api =
      bind_lazy_compute_shader(f, LAZY_BORDER, &layout);
   struct hk_api_shader *plain = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_plain_compute_shader(), 0, NULL);
   CHECK(!plain->late_desc_lazy_twin);

   record_indirect(f, 0);
   f->cmd.state.cs.shader = plain;
   record_indirect(f, 1);
   f->cmd.state.cs.shader = api;
   record_indirect(f, 2);
   check_batched(chip, &f->cs, native_groups ? 0 : 3,
                 "around a shader without a twin");

   push_for_launch(f, 3);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
   check_batched(chip, &f->cs, 0, "after a direct dispatch");

   record_indirect(f, 4);
   record_indirect(f, 5);
   check_batched(chip, &f->cs, native_groups ? 0 : 2,
                 "after a direct dispatch");
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   if (native_groups) {
      const struct cdm_records all =
         parse_cdm_records(f->cs.start, f->cs.current);
      check_kinds(&all, "GGGDGGB");
   }
   const struct cdm_records r = parse_cdm_launches(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GGGDGG" : "DDDIIIDDDII");
   static const struct {
      unsigned launch, batched_record, native_record;
   } expected[] = {
      {0, 3, 0}, {2, 5, 2}, {3, 6, 3}, {4, 9, 4}, {5, 10, 5},
   };
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) ==
         ARRAY_SIZE(expected));
   unsigned launches[ARRAY_SIZE(expected)];
   for (unsigned i = 0; i < ARRAY_SIZE(expected); ++i) {
      launches[i] = expected[i].launch;
      const unsigned idx = native_groups ? expected[i].native_record
                                         : expected[i].batched_record;
      CHECK(sites[i].record == r.at[idx]);
   }

   uint8_t *before = snapshot(f->cs.start, f->cs.current);
   need_emulation(f, LAZY_BORDER);
   struct hk_api_shader *twin =
      hk_resolve_emulation_twin_ex(&f->dev, api, false, true, false);
   CHECK(twin && twin != api);
   submit_and_check_twins(f, twin, false, launches, ARRAY_SIZE(launches));
   check_only_programs_changed(before, f->cs.start, f->cs.current, sites,
                               ARRAY_SIZE(expected));

   free(before);
   hk_api_shader_destroy(&f->dev.vk, &plain->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

/* While an acceleration-structure build is recorded, launches whose grid is
 * already in threads join the batch without a helper. On native Mode-1 chips,
 * INDIRECT_GLOBAL flushes any open INDIRECT_LOCAL batch and emits inline. */
static void
test_batched_indirect_local(enum agx_chip chip, uint64_t features,
                            bool force_full)
{
   static const enum agx_cdm_mode modes[] = {
      AGX_CDM_MODE_INDIRECT_LOCAL,
      AGX_CDM_MODE_INDIRECT_GLOBAL,
      AGX_CDM_MODE_INDIRECT_LOCAL,
      AGX_CDM_MODE_INDIRECT_GLOBAL,
   };
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api =
      bind_lazy_compute_shader(f, LAZY_LONG_TEXEL, &layout);
   struct hk_shader *s = hk_only_variant(api);
   const struct agx_workgroup wg =
      agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                    s->b.info.workgroup_size[2]);

   f->cmd.state.as_build_recording = true;
   for (unsigned i = 0; i < ARRAY_SIZE(modes); ++i) {
      push_for_launch(f, i);
      const struct agx_grid grid = {
         .mode = modes[i],
         .ptr = UINT64_C(0x76000000) + i * 64,
      };
      hk_dispatch_g17p_native(&f->cmd, &f->cs, s, grid, wg);
      CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
      const unsigned expect_pending =
         native_groups ? (modes[i] == AGX_CDM_MODE_INDIRECT_LOCAL ? 1 : 0)
                       : i + 1;
      check_batched(chip, &f->cs, expect_pending, "both indirect modes");
   }
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   f->cmd.state.as_build_recording = false;
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   const struct cdm_records r = parse_cdm_launches(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "IGIG" : "DDIIII");
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) ==
         ARRAY_SIZE(modes));
   for (unsigned i = 0; i < ARRAY_SIZE(modes); ++i) {
      const uint8_t *record = sites[i].record;
      CHECK(record == r.at[native_groups ? i : 2 + i]);
      const uint64_t grid_va =
         ((uint64_t)agx3_cmdstream_load_le32(record + 16) << 32) |
         agx3_cmdstream_load_le32(record + 20);
      CHECK((grid_va == UINT64_C(0x76000000) + i * 64) ==
            (native_groups || modes[i] == AGX_CDM_MODE_INDIRECT_LOCAL));
   }

   uint8_t *before = snapshot(f->cs.start, f->cs.current);
   if (!force_full)
      need_emulation(f, LAZY_LONG_TEXEL);
   struct hk_api_shader *twin =
      hk_resolve_emulation_twin_ex(&f->dev, api, force_full, false, false);
   CHECK(twin && twin != api);
   static const unsigned launches[ARRAY_SIZE(modes)] = {0, 1, 2, 3};
   submit_and_check_twins(f, twin, force_full, launches, ARRAY_SIZE(modes));
   check_only_programs_changed(before, f->cs.start, f->cs.current, sites,
                               ARRAY_SIZE(modes));

   free(before);
   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

static void
record_indirect_local(struct patch_fixture *f, unsigned i)
{
   push_for_launch(f, i);
   struct hk_shader *s = hk_only_variant(f->cmd.state.cs.shader);
   const struct agx_workgroup wg =
      agx_workgroup(s->b.info.workgroup_size[0], s->b.info.workgroup_size[1],
                    s->b.info.workgroup_size[2]);
   const struct agx_grid grid = {
      .mode = AGX_CDM_MODE_INDIRECT_LOCAL,
      .ptr = UINT64_C(0x76000000) + i * 64,
   };
   hk_dispatch_g17p_native(&f->cmd, &f->cs, s, grid, wg);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
}

/* A batch that reaches its limit is flushed by the next dispatch, into a new
 * chunk of the stream. */
static void
test_batched_indirect_full_batch(enum agx_chip chip, uint64_t features)
{
   /* HK_G17P_MAX_PENDING_INDIRECT */
   const unsigned limit =
      (HK_CS_CHUNK_SIZE - AGX_CDM_STREAM_LINK_LENGTH - HK_CS_SPACE_PADDING) /
      AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE;
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct agx_bo *streams =
      alloc_fake_bo(&f->dev.dev, 2 * HK_CS_CHUNK_SIZE, AGX_BO_LOW_VA);
   f->cmd.uploader.streams = (struct hk_uploader){
      .map = streams->_map,
      .base = streams->va->addr,
      .capacity = streams->size,
   };
   list_inithead(&f->cmd.uploader.streams.bos);

   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api =
      bind_lazy_compute_shader(f, LAZY_LONG_TEXEL, &layout);
   struct hk_api_shader *plain = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_plain_compute_shader(), 0, NULL);

   if (native_groups) {
      /* Use INDIRECT_LOCAL under as_build_recording to exercise the Mode-2
       * batch limit on chips whose INDIRECT_GLOBAL path is inline Mode-1;
       * start with one direct launch so the full batch spills into a fresh
       * chunk. */
      f->cmd.state.cs.shader = plain;
      hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 1, 1, 1);
      f->cmd.state.cs.shader = api;
      f->cmd.state.as_build_recording = true;
      record_indirect_local(f, 0);
      f->cmd.state.cs.shader = plain;
      record_indirect_local(f, 1);
      f->cmd.state.cs.shader = api;
   } else {
      record_indirect(f, 0);
      f->cmd.state.cs.shader = plain;
      record_indirect(f, 1);
      f->cmd.state.cs.shader = api;
   }
   check_batched(chip, &f->cs, 2, "before the limit");

   /* Repeat the plain launch rather than fill the fixture's upload buffers. */
   const struct hk_g17p_pending_indirect filler = *util_dynarray_element(
      &f->cs.pending_indirect, struct hk_g17p_pending_indirect, 1);
   for (unsigned i = 2; i < limit - 1; ++i)
      util_dynarray_append(&f->cs.pending_indirect, filler);
   if (native_groups)
      record_indirect_local(f, 2);
   else
      record_indirect(f, 2);
   check_batched(chip, &f->cs, limit, "at the limit");
   CHECK(f->cs.chunk.cpu == f->cdm_bo->_map);

   if (native_groups)
      record_indirect_local(f, 3);
   else
      record_indirect(f, 3);
   check_batched(chip, &f->cs, 1, "past the limit");
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   f->cmd.state.as_build_recording = false;
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));

   const uint8_t *chunk = streams->_map;
   CHECK(f->cs.chunk.cpu == chunk);
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 3);
   CHECK(sites[0].record == chunk);
   CHECK(sites[1].record ==
         chunk + (limit - 1) * AGX3_G17P_NATIVE_INDIRECT_LAUNCH_SIZE);
   CHECK(sites[2].record ==
         (const uint8_t *)f->cs.current - AGX3_G17P_NATIVE_INDIRECT_MAIN_SIZE);

   uint8_t *before = snapshot(chunk, f->cs.current);
   need_emulation(f, LAZY_LONG_TEXEL);
   struct hk_api_shader *twin =
      hk_resolve_emulation_twin_ex(&f->dev, api, false, false, false);
   CHECK(twin && twin != api);
   static const unsigned launches[] = {0, 2, 3};
   submit_and_check_twins(f, twin, false, launches, ARRAY_SIZE(launches));
   check_only_programs_changed(before, chunk, f->cs.current, sites,
                               ARRAY_SIZE(launches));

   free(before);
   hk_api_shader_destroy(&f->dev.vk, &plain->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

/* Merging streams copies indirect launches, and the copies get patched. */
static void
test_batched_indirect_merge(enum agx_chip chip, uint64_t features)
{
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api =
      bind_lazy_compute_shader(f, LAZY_LONG_TEXEL, &layout);

   record_indirect(f, 0);
   check_batched(chip, &f->cs, native_groups ? 0 : 1, "in the first stream");
   hk_flush_pending_indirect(&f->cmd, &f->cs);

   struct agx_bo *bo = alloc_fake_bo(&f->dev.dev, 64 * 1024, AGX_BO_LOW_VA);
   struct hk_cs second = {
      .cmd = &f->cmd,
      .type = HK_CS_CDM,
      .start = bo->_map,
      .current = bo->_map,
      .end = (uint8_t *)bo->_map + bo->size,
      .chunk = {.cpu = bo->_map, .gpu = bo->va->addr},
   };
   util_dynarray_init(&second.compute_resources, NULL);
   util_dynarray_init(&second.pending_indirect, NULL);
   f->cmd.current_cs.cs = &second;
   record_indirect(f, 1);
   record_indirect(f, 2);
   check_batched(chip, &second, native_groups ? 0 : 2, "in the second stream");
   hk_flush_pending_indirect(&f->cmd, &second);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(second.lazy_twin_sites == 2);

   CHECK(hk_cs_merge_cdm_until(&f->cs, &second, second.current));
   f->cmd.current_cs.cs = &f->cs;
   CHECK(f->cs.lazy_twin_sites == 3);
   const struct cdm_records r = parse_cdm_launches(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GGG" : "DIDDII");
   static const unsigned batched_records[] = {1, 4, 5};
   static const unsigned native_records[] = {0, 1, 2};
   const unsigned *records = native_groups ? native_records : batched_records;
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 3);
   for (unsigned i = 0; i < 3; ++i) {
      CHECK(sites[i].cs == &f->cs);
      CHECK(sites[i].record == r.at[records[i]]);
   }

   uint8_t *before = snapshot(f->cs.start, f->cs.current);
   need_emulation(f, LAZY_LONG_TEXEL);
   struct hk_api_shader *twin =
      hk_resolve_emulation_twin_ex(&f->dev, api, false, false, false);
   CHECK(twin && twin != api);
   static const unsigned launches[] = {0, 1, 2};
   submit_and_check_twins(f, twin, false, launches, ARRAY_SIZE(launches));
   check_only_programs_changed(before, f->cs.start, f->cs.current, sites,
                               ARRAY_SIZE(launches));

   free(before);
   util_dynarray_fini(&second.compute_resources);
   util_dynarray_fini(&second.pending_indirect);
   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

/* vkEndCommandBuffer() emits any open batch before it patches in the full twin
 * of a command buffer that can be pending more than once. */
static void
test_batched_indirect_simultaneous_use(enum agx_chip chip, uint64_t features)
{
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api =
      bind_lazy_compute_shader(f, LAZY_LONG_TEXEL, &layout);
   f->cmd.current_cs.gfx = NULL;
   f->cmd.usage_flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
   f->cmd.vk.state = MESA_VK_COMMAND_BUFFER_STATE_RECORDING;

   record_indirect(f, 0);
   record_indirect(f, 1);
   check_batched(chip, &f->cs, native_groups ? 0 : 2,
                 "before vkEndCommandBuffer()");

   struct hk_api_shader *twin =
      hk_resolve_emulation_twin_ex(&f->dev, api, true, false, false);
   CHECK(twin && twin != api);
   captured_compute.program_count = 0;
   CHECK(hk_EndCommandBuffer(hk_cmd_buffer_to_handle(&f->cmd)) == VK_SUCCESS);
   check_batched(chip, &f->cs, 0, "after vkEndCommandBuffer()");

   const struct cdm_records r = parse_cdm_launches(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GG" : "DDII");
   const struct hk_lazy_twin_site *sites =
      hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 2);
   CHECK(p_atomic_read(&f->cmd.lazy_twin_patched_long_texel_mask) ==
         HK_LONG_TEXEL_SAMPLED);
   CHECK(captured_compute.program_count == 2);
   const struct hk_linked_shader *linked = hk_only_variant(twin)->only_linked;
   for (unsigned i = 0; i < 2; ++i) {
      CHECK(sites[i].record == r.at[native_groups ? i : 2 + i]);
      CHECK(captured_compute.shader_vas[i] ==
            linked->b.bo->va->addr + linked->b.entry_offset);
      CHECK(loaded_push(&captured_compute.programs[i]) == launch_push(i));

      /* The launch runs a program that the patch uploaded. */
      const uint64_t program_va = decode_agx3_cdm_program_va(sites[i].record);
      bool uploaded = false;
      util_dynarray_foreach(&f->cmd.lazy_twin_bos, struct agx_bo *, bo) {
         uploaded |= *bo != linked->b.bo && program_va >= (*bo)->va->addr &&
                     program_va - (*bo)->va->addr < (*bo)->size;
      }
      CHECK(uploaded);
   }

   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

/* A recording that failed never emits its batch. Its sites have no launch, and
 * patching skips them. */
static void
test_batched_indirect_failed_recording(enum agx_chip chip, uint64_t features)
{
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout;
   struct hk_api_shader *api =
      bind_lazy_compute_shader(f, LAZY_LONG_TEXEL, &layout);

   if (native_groups) {
      f->cmd.state.as_build_recording = true;
      record_indirect_local(f, 0);
      record_indirect_local(f, 1);
   } else {
      record_indirect(f, 0);
      record_indirect(f, 1);
   }
   check_batched(chip, &f->cs, 2, "before the failure");
   f->cmd.vk.record_result = VK_ERROR_OUT_OF_DEVICE_MEMORY;
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   f->cmd.state.as_build_recording = false;
   check_batched(chip, &f->cs, 0, "after the failure");
   struct cdm_records r = parse_cdm_launches(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "" : "DD");

   CHECK(hk_cmd_buffer_patch_lazy_twin_sites(&f->cmd, true) == VK_SUCCESS);
   CHECK(f->cmd.lazy_twin_bos.size == 0);
   r = parse_cdm_launches(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "" : "DD");

   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

static void
record_direct(struct patch_fixture *f, unsigned i)
{
   push_for_launch(f, i);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
}

static void
record_compute_barrier(struct patch_fixture *f)
{
   const VkMemoryBarrier2 memory = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &memory,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
}

/* On legacy G15, launch A waits in a batch while launch B, which joins it,
 * records a strong flush that precedes A in the stream: if A writes an image,
 * the barrier before C still records a strong flush.
 * On HAL200 (inline Mode-1), A runs before B's flush, so B's strong flush
 * already covers A's image write and the barrier after read-only B stays weak.
 * On TI-spill G15 (inline Mode-1 + indirect geometry flush), A upgrades the
 * preceding barrier to 0x600215fe, overlaps read-only B, and the barrier
 * before C flushes iff A wrote an image. */
static bool
test_batched_indirect_image_write(enum agx_chip chip, uint64_t features,
                                  bool writes_image)
{
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   const bool g15_geom_flush =
      native_groups && agx_chip_indirect_geometry_flush(chip);
   static const VkDescriptorType image_types[] = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   struct hk_descriptor_set_layout *image_layout = create_late_layout_bindings(
      &f->pdev, image_types, ARRAY_SIZE(image_types),
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct hk_descriptor_set_layout *texel_layout = create_late_layout(
      &f->pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *image_layouts[1] = {&image_layout->vk};
   struct vk_descriptor_set_layout *texel_layouts[1] = {&texel_layout->vk};

   struct hk_api_shader *plain = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_plain_compute_shader(), 0, NULL);
   struct hk_api_shader *image_write = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_image_write_compute_shader(), 1, image_layouts);
   struct hk_api_shader *texel_read = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_texel_buffer_compute_shader(GLSL_TYPE_UINT), 1, texel_layouts);
   struct hk_api_shader *image_read =
      compile_stage(&f->dev, MESA_SHADER_COMPUTE,
                    build_sampled_2d_compute_shader(), 1, image_layouts);
   CHECK(image_write->late_desc_lazy_twin);
   CHECK(hk_only_variant(image_write)->info.writes_images);
   CHECK(!hk_only_variant(plain)->info.writes_images);
   CHECK(!hk_only_variant(texel_read)->info.writes_images);
   CHECK(hk_only_variant(texel_read)->info.reads_texel_buffers);
   CHECK(!hk_only_variant(image_read)->info.writes_images);

   /* No memory has a second address, and no buffer aliases an image. A shader
    * that samples or writes images then takes no flush of its own: where a
    * later import patches the stream (hk_CreateDevice()), always, and
    * elsewhere on a device without update-after-bind. */
   f->dev.host_alias.dynamic = hk_va_tagged_caches(chip);
   if (!f->dev.host_alias.dynamic) {
      f->dev.vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind =
         false;
   }
   f->cmd.current_cs.gfx = NULL;
   bind_late_set(f, true);

   f->cmd.state.cs.shader = plain;
   record_direct(f, 0);
   record_compute_barrier(f);
   CHECK(f->cs.pending_ssbo_image_flush);

   /* A */
   f->cmd.state.cs.shader = writes_image ? image_write : plain;
   record_indirect(f, 1);
   check_batched(chip, &f->cs, native_groups ? 0 : 1, "with a flush deferred");
   CHECK(f->cs.pending_ssbo_image_flush == !g15_geom_flush);
   CHECK(f->cmd.state.cs.cdm_stream_has_images == writes_image);

   /* B */
   f->cmd.state.cs.shader = texel_read;
   record_indirect(f, 2);
   check_batched(chip, &f->cs, native_groups ? 0 : 2,
                 "behind the deferred flush");
   CHECK(!f->cs.pending_ssbo_image_flush);

   record_compute_barrier(f);
   check_batched(chip, &f->cs, 0, "after the barrier");

   /* C */
   f->cmd.state.cs.shader = image_read;
   record_direct(f, 3);
   CHECK(f->cmd.current_cs.cs == &f->cs);

   const struct cdm_records r = parse_cdm_records(f->cs.start, f->cs.current);
   uint8_t strong[AGX3_CDM_BARRIER_SIZE];
   CHECK(hk_cdm_pack_visibility_flush(&f->dev, false, strong));
   bool ok = false;
   if (g15_geom_flush) {
      uint8_t wide[AGX3_CDM_BARRIER_SIZE];
      CHECK(hk_cdm_pack_visibility_flush(&f->dev, true, wide));
      check_kinds(&r, "DBGGBDB");
      CHECK(memcmp(r.at[1], wide, sizeof(wide)) == 0);
      const bool flushed = memcmp(r.at[4], strong, sizeof(strong)) == 0;
      ok = flushed == writes_image;
   } else if (native_groups) {
      check_kinds(&r, "DBGBGBDB");
      CHECK(memcmp(r.at[1], strong, sizeof(strong)) != 0);
      CHECK(memcmp(r.at[3], strong, sizeof(strong)) == 0);
      /* B's flush already followed A, so the barrier after read-only B stays
       * weak regardless of whether A wrote an image. */
      ok = memcmp(r.at[5], strong, sizeof(strong)) != 0;
   } else {
      /* The earlier dispatch, the helpers of A and B, A and B, and C. */
      check_kinds(&r, "DBDBDBIIBDB");
      CHECK(memcmp(r.at[1], strong, sizeof(strong)) != 0);
      CHECK(memcmp(r.at[3], strong, sizeof(strong)) == 0);
      const bool flushed = memcmp(r.at[8], strong, sizeof(strong)) == 0;
      ok = flushed == writes_image;
   }
   if (!ok) {
      fprintf(stderr,
              "FAIL: chip %u (features=%#llx): unexpected barrier state for "
              "indirect launch writing %s (records=%s)\n",
              chip, (unsigned long long)features,
              writes_image ? "an image" : "buffers", r.kinds);
   }

   hk_api_shader_destroy(&f->dev.vk, &image_read->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &texel_read->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &image_write->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &plain->vk, &f->dev.vk.alloc);
   free(texel_layout);
   free(image_layout);
   batch_fixture_destroy(f);
   return ok;
}

/* Indirect dispatches of a shader that only reads its late-bound texel buffer
 * as floats run without sites to patch. Once there is a long view, the next
 * dispatch uses the twin, and the recorded ones keep their program. */
static void
test_batched_indirect_late_float(enum agx_chip chip, uint64_t features)
{
   enum { BATCH = 4 };
   struct patch_fixture *f = batch_fixture_create(chip, features);
   const bool native_groups = agx_dev_native_indirect_groups(&f->dev.dev);
   struct hk_descriptor_set_layout *layout = create_late_layout(
      &f->pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   struct hk_api_shader *api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_texel_buffer_compute_shader(GLSL_TYPE_FLOAT), 1, layouts);
   CHECK(api->long_texel_source && !api->long_texel_lowered);
   CHECK(!api->late_desc_lazy_twin && !api->lazy_twin_ref);
   f->cmd.state.cs.shader = api;
   bind_late_set(f, true);

   for (unsigned i = 0; i < BATCH; ++i) {
      record_indirect(f, i);
      check_batched(chip, &f->cs, native_groups ? 0 : i + 1,
                    "late float texel buffer");
   }
   struct cdm_records r = parse_cdm_records(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GGGGB" : "DDDDB");
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   r = parse_cdm_records(f->cs.start, f->cs.current);
   check_kinds(&r, native_groups ? "GGGGB" : "DDDDBIIIIB");
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 0 &&
         f->cs.lazy_twin_sites == 0);

   need_emulation(f, LAZY_LONG_TEXEL);
   const void *end = f->cs.current;
   const size_t size = (const uint8_t *)end - (const uint8_t *)f->cs.start;
   uint8_t *before = snapshot(f->cs.start, end);
   struct vk_command_buffer *cmd_vk = &f->cmd.vk;
   CHECK(hk_submit_patch_lazy_twin_sites(&f->dev, &cmd_vk, 1, false) ==
         VK_SUCCESS);
   CHECK(memcmp(before, f->cs.start, size) == 0);

   for (unsigned i = 0; i < BATCH; ++i) {
      record_indirect(f, BATCH + i);
      check_batched(chip, &f->cs, native_groups ? 0 : i + 1,
                    "late float texel buffer twin");
   }
   const struct hk_api_shader *twin = f->cmd.state.cs.shader;
   CHECK(twin != api && twin->long_texel_lowered && !twin->long_texel_source);
   hk_flush_pending_indirect(&f->cmd, &f->cs);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   const void *tail_start =
      native_groups ? (const uint8_t *)end - AGX3_CDM_BARRIER_SIZE : end;
   r = parse_cdm_records(tail_start, f->cs.current);
   check_kinds(&r, native_groups ? "GGGGB" : "DDDDBIIIIB");
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 0 &&
         f->cs.lazy_twin_sites == 0);

   free(before);
   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

/* A direct dispatch of a shader that never reads the group count does not store
 * it, unless the command buffer may be patched to a twin that does. */
static void
test_direct_late_texel_group_count(enum agx_chip chip, uint64_t features,
                                   bool integer)
{
   struct patch_fixture *f = batch_fixture_create(chip, features);
   struct hk_descriptor_set_layout *layout = create_late_layout(
      &f->pdev, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&layout->vk};
   struct hk_api_shader *api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_texel_buffer_compute_shader(integer ? GLSL_TYPE_UINT
                                                : GLSL_TYPE_FLOAT),
      1, layouts);
   CHECK(api->long_texel_source && api->late_desc_lazy_twin == integer);
   CHECK(hk_only_variant(api)->info.agx3_root_reads &
         HK_ROOT_PROVEN_CS_NO_GROUP_COUNT);
   f->cmd.state.cs.shader = api;
   bind_late_set(f, true);

   const struct hk_root_descriptor_table *root =
      &f->cmd.state.cs.descriptors.root;
   CHECK(root->cs.group_count_addr == 0);
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 2, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK((root->cs.group_count_addr != 0) == integer);

   if (!integer) {
      need_emulation(f, LAZY_LONG_TEXEL);
      hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
      CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
      CHECK(f->cmd.state.cs.shader != api &&
            f->cmd.state.cs.shader->long_texel_lowered);
      CHECK(root->cs.group_count_addr == 0);
   }

   hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
   free(layout);
   batch_fixture_destroy(f);
}

static void
test_batched_indirect(void)
{
   /* Cover legacy batched Mode-2 (G15G without TI spill) as well as native
    * Mode-1 GROUPS_MODE across G15G TI-spill, G16G, and G17P. */
   static const struct {
      enum agx_chip chip;
      uint64_t features;
   } targets[] = {
      {AGX_CHIP_G15G, 0},
      {AGX_CHIP_G15G, DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH},
      {AGX_CHIP_G16G, 0},
      {AGX_CHIP_G17P, 0},
   };
   for (unsigned c = 0; c < ARRAY_SIZE(targets); ++c) {
      const enum agx_chip chip = targets[c].chip;
      const uint64_t features = targets[c].features;
      for (unsigned source = 0; source < LAZY_SOURCE_COUNT; ++source) {
         test_batched_indirect_lazy_twin(chip, features, source, false);
         test_batched_indirect_lazy_twin(chip, features, source, true);
      }
      test_batched_indirect_late_float(chip, features);
      test_direct_late_texel_group_count(chip, features, false);
      test_direct_late_texel_group_count(chip, features, true);
      test_batched_indirect_mixed(chip, features);
      test_batched_indirect_local(chip, features, false);
      test_batched_indirect_local(chip, features, true);
      test_batched_indirect_full_batch(chip, features);
      test_batched_indirect_merge(chip, features);
      test_batched_indirect_simultaneous_use(chip, features);
      test_batched_indirect_failed_recording(chip, features);
      fprintf(stderr, "chip %u (features=%#llx) indirect lazy twins OK\n",
              chip, (unsigned long long)features);
   }

   /* Report every chip before failing. */
   bool image_writes_ok = true;
   for (unsigned c = 0; c < ARRAY_SIZE(targets); ++c) {
      image_writes_ok &= test_batched_indirect_image_write(
         targets[c].chip, targets[c].features, false);
      image_writes_ok &= test_batched_indirect_image_write(
         targets[c].chip, targets[c].features, true);
   }
   CHECK(image_writes_ok);
}


static nir_shader *
build_local_read_late_desc_fragment_shader(bool with_input_attachment,
                                           enum glsl_base_type tbuf_type)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options,
      with_input_attachment ? "local read late desc fs" : "ctrl late desc fs");
   b.shader->info.internal = false;

   nir_def *base = nir_imm_vec4(&b, 0.0f, 0.0f, 1.0f, 1.0f);
   if (with_input_attachment) {
      nir_variable *ia = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS, false, GLSL_TYPE_FLOAT),
         "in_att0");
      ia->data.descriptor_set = 0;
      ia->data.binding = 0;
      ia->data.index = 0;
      ia->data.access = ACCESS_NON_WRITEABLE;
      nir_deref_instr *ia_deref = nir_build_deref_var(&b, ia);
      base = nir_image_deref_input_attachment_load(
         &b, 4, 32, &ia_deref->def, nir_imm_ivec2(&b, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_SUBPASS, .dest_type = nir_type_float32,
         .base = 0, .range = 1);
   }

   nir_variable *tbuf = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_BUF, false, false, tbuf_type),
      "u_tbuf");
   tbuf->data.descriptor_set = 0;
   tbuf->data.binding = 1;
   nir_deref_instr *tbuf_deref = nir_build_deref_var(&b, tbuf);
   nir_tex_instr *txf = nir_tex_instr_create(b.shader, 2);
   txf->op = nir_texop_txf;
   txf->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   txf->coord_components = 1;
   txf->dest_type = nir_get_nir_type_for_glsl_base_type(tbuf_type);
   txf->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tbuf_deref->def);
   txf->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_int(&b, 0));
   nir_def_init(&txf->instr, &txf->def, 4, 32);
   nir_builder_instr_insert(&b, &txf->instr);

   nir_variable *tex = nir_variable_create(
      b.shader, nir_var_uniform,
      glsl_sampler_type(GLSL_SAMPLER_DIM_2D, false, false, GLSL_TYPE_FLOAT),
      "u_tex");
   tex->data.descriptor_set = 0;
   tex->data.binding = 2;
   nir_def *fc = nir_load_frag_coord(&b);
   nir_def *uv = nir_fmul_imm(&b, nir_trim_vector(&b, fc, 2), 0.015625f);
   nir_deref_instr *tex_deref = nir_build_deref_var(&b, tex);
   nir_tex_instr *txl = nir_tex_instr_create(b.shader, 4);
   txl->op = nir_texop_txl;
   txl->sampler_dim = GLSL_SAMPLER_DIM_2D;
   txl->coord_components = 2;
   txl->dest_type = nir_type_float32;
   txl->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &tex_deref->def);
   txl->src[1] = nir_tex_src_for_ssa(nir_tex_src_sampler_deref, &tex_deref->def);
   txl->src[2] = nir_tex_src_for_ssa(nir_tex_src_coord, uv);
   txl->src[3] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   nir_def_init(&txl->instr, &txl->def, 4, 32);
   nir_builder_instr_insert(&b, &txl->instr);

   nir_def *tb_f = nir_channel(&b, &txf->def, 0);
   if (tbuf_type != GLSL_TYPE_FLOAT)
      tb_f = nir_u2f32(&b, tb_f);
   nir_def *col = nir_vec4(&b, nir_channel(&b, base, 0),
                           nir_channel(&b, base, 1),
                           nir_channel(&b, &txl->def, 2), tb_f);
   nir_variable *out =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "col");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&b, out, col, 0xf);
   return b.shader;
}

/* Issue #4129: an on-chip local-read fragment shader must not defer late-bound
 * descriptors to a late-patchable twin (which cannot emit on-chip tile reads
 * and would swap in a DRAM-reading twin after recording without splitting the
 * pass). Non-local-read shaders and static-descriptor local-read shaders keep
 * their existing fast paths. */
static void
test_local_read_fs_disables_late_desc_lazy_twin(void)
{
   const enum agx_chip chips[] = {
      AGX_CHIP_G13G,
      AGX_CHIP_G17P,
      AGX_CHIP_G17S,
      AGX_CHIP_G18G,
   };
   const VkDescriptorType types[3] = {
      VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT,
      VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER,
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct patch_fixture *f = calloc(1, sizeof(*f));
      CHECK(f);
      fixture_init(f, chips[c]);

      struct hk_descriptor_set_layout *late_layout =
         create_late_layout_bindings(
            &f->pdev, types, 3,
            VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT,
            VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT);
      struct hk_descriptor_set_layout *static_layout =
         create_late_layout_bindings(&f->pdev, types, 3, 0, 0);
      struct vk_descriptor_set_layout *late_layouts[1] = {&late_layout->vk};
      struct vk_descriptor_set_layout *static_layouts[1] = {&static_layout->vk};

      p_atomic_set(&f->pdev.border_emulation, 0);
      p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);
      p_atomic_set(&f->pdev.minmax_emulation, 0);
      p_atomic_set(&f->pdev.lod_bias_emulation, 0);
      p_atomic_set(&f->pdev.long_texel_buffer, 0);

      /* 1. Local-read FS with UPDATE_AFTER_BIND descriptors: keeps on-chip
       * local_read_nir, disables late_desc_lazy_twin, compiles emulation in. */
      struct hk_api_shader *lr_late = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_local_read_late_desc_fragment_shader(true, GLSL_TYPE_UINT), 1,
         late_layouts);
      CHECK(lr_late->variants[0].local_read_nir != NULL);
      CHECK(!lr_late->late_desc_lazy_twin);
      CHECK(lr_late->border_source == NULL);
      CHECK(lr_late->min_lod_source == NULL);
      CHECK(lr_late->minmax_source == NULL);
      CHECK(lr_late->lod_bias_source == NULL);
      CHECK(lr_late->long_texel_source == NULL);

      /* 2. Contrasting control: identical shader without input attachment
       * keeps late_desc_lazy_twin enabled. */
      struct hk_api_shader *ctrl_late = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_local_read_late_desc_fragment_shader(false, GLSL_TYPE_UINT), 1,
         late_layouts);
      CHECK(ctrl_late->variants[0].local_read_nir == NULL);
      CHECK(ctrl_late->late_desc_lazy_twin);
      CHECK(ctrl_late->border_source != NULL ||
            ctrl_late->min_lod_source != NULL ||
            ctrl_late->long_texel_source != NULL);

      /* 3. Contrasting static-descriptor local-read FS: keeps on-chip
       * local_read_nir and still defers draw-time twins (split happens at draw
       * time if a twin is promoted). */
      struct hk_api_shader *lr_static = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_local_read_late_desc_fragment_shader(true, GLSL_TYPE_UINT), 1,
         static_layouts);
      CHECK(lr_static->variants[0].local_read_nir != NULL);
      CHECK(!lr_static->late_desc_lazy_twin);
      CHECK(lr_static->border_source != NULL ||
            lr_static->min_lod_source != NULL ||
            lr_static->long_texel_source != NULL);

      /* 4. Local-read FS that reads its late texel buffer as floats: nothing
       * is patched after recording, but a draw may still switch to the
       * long-texel twin. The twin has the emulation compiled in as well. */
      struct hk_api_shader *lr_float = compile_stage(
         &f->dev, MESA_SHADER_FRAGMENT,
         build_local_read_late_desc_fragment_shader(true, GLSL_TYPE_FLOAT), 1,
         late_layouts);
      CHECK(lr_float->variants[0].local_read_nir != NULL);
      CHECK(!lr_float->late_desc_lazy_twin && !lr_float->lazy_twin_ref);
      CHECK(!lr_float->border_source && !lr_float->min_lod_source);
      CHECK(!lr_float->minmax_source && !lr_float->lod_bias_source);
      CHECK((lr_float->long_texel_source != NULL) ==
            agx_chip_agx3_path(chips[c]));
      if (lr_float->long_texel_source) {
         CHECK(lr_float->long_texel_trigger_mask == HK_LONG_TEXEL_SAMPLED);
         p_atomic_set(&f->pdev.long_texel_buffer, HK_LONG_TEXEL_SAMPLED);
         const struct hk_api_shader *twin =
            hk_long_texel_twin(&f->dev, lr_float);
         CHECK(twin && twin != lr_float && twin->long_texel_lowered);
         CHECK(twin->variants[0].local_read_nir == NULL);
         CHECK(!twin->late_desc_lazy_twin && !twin->long_texel_source);
         CHECK(!twin->border_source && !twin->min_lod_source);
         CHECK(!twin->minmax_source && !twin->lod_bias_source);
         p_atomic_set(&f->pdev.long_texel_buffer, 0);
      }

      hk_api_shader_destroy(&f->dev.vk, &lr_float->vk, &f->dev.vk.alloc);
      hk_api_shader_destroy(&f->dev.vk, &lr_late->vk, &f->dev.vk.alloc);
      hk_api_shader_destroy(&f->dev.vk, &ctrl_late->vk, &f->dev.vk.alloc);
      hk_api_shader_destroy(&f->dev.vk, &lr_static->vk, &f->dev.vk.alloc);
      free(late_layout);
      free(static_layout);
      fixture_finish(f);
      free(f);
   }
}

static void
test_g17p_dma_indexed_address_and_valid(void)
{
   const uint16_t push_B = hk_root_descriptor_offset(push);
   uint8_t push[HK_MAX_PUSH_SIZE] = {0};

   /* 1. Validation rejects zero/odd halfs and spans straddling a stride
    *    boundary or a 16 KiB page boundary (when stride > 16 KiB). */
   struct agx3_uniform_dma_span span = {
      .source = AGX3_UNIFORM_DMA_INDEXED,
      .pointer = 8,
      .descriptor_B = push_B,
      .dest = 16,
      .halfs = 2,
      .offset_B = 60,
      .index = {.add = 0, .max = 255, .shift = 6},
   };
   CHECK(hk_g17p_dma_indexed_valid(&span));

   span.offset_B = 0;
   span.halfs = 32;
   CHECK(hk_g17p_dma_indexed_valid(&span));

   span.offset_B = 60;
   span.halfs = 4; /* [60, 68) straddles 64-byte stride boundary */
   CHECK(!hk_g17p_dma_indexed_valid(&span));

   span.offset_B = 60;
   span.halfs = 0;
   CHECK(!hk_g17p_dma_indexed_valid(&span));
   span.halfs = 3;
   CHECK(!hk_g17p_dma_indexed_valid(&span));

   span.index.shift = 15;
   span.offset_B = 16380;
   span.halfs = 2; /* [16380, 16384) stays within 16 KiB page */
   CHECK(hk_g17p_dma_indexed_valid(&span));
   span.halfs = 4; /* [16380, 16388) straddles 16 KiB page */
   CHECK(!hk_g17p_dma_indexed_valid(&span));

   /* 2. Address resolution at a 16 KiB-aligned set_end preserves the valid
    *    tail span [set_end - 4, set_end) and redirects OOB next element to
    *    AGX_ZERO_PAGE_ADDRESS. */
   const uint64_t set_addr = UINT64_C(0x100000);
   const uint32_t idx_last = 255;
   memcpy(push, &idx_last, sizeof(idx_last));

   span.index = (struct agx3_uniform_dma_index){.add = 0, .max = 255, .shift = 6};
   span.offset_B = 60;
   span.halfs = 2;
   CHECK(hk_g17p_dma_indexed_address(&span, set_addr, 16384u, push) ==
         set_addr + 16380u);

   span.offset_B = 64;
   span.halfs = 2;
   CHECK(hk_g17p_dma_indexed_address(&span, set_addr, 16384u, push) ==
         AGX_ZERO_PAGE_ADDRESS);

   /* 3. Non-stride-multiple set_B still resolves in-bounds elements within
    *    the set's mapped 16 KiB page and zeros past set_end. */
   const uint32_t idx_one = 1;
   memcpy(push, &idx_one, sizeof(idx_one));
   span.offset_B = 0;
   span.halfs = 32;
   CHECK(hk_g17p_dma_indexed_address(&span, set_addr, 100u, push) ==
         set_addr + 64u);

   const uint32_t idx_two = 2;
   memcpy(push, &idx_two, sizeof(idx_two));
   span.halfs = 2;
   CHECK(hk_g17p_dma_indexed_address(&span, set_addr, 100u, push) ==
         AGX_ZERO_PAGE_ADDRESS);

   /* 4. Zero base/size and address-arithmetic wraparound resolve safely to
    *    AGX_ZERO_PAGE_ADDRESS. */
   const uint32_t idx_zero = 0;
   memcpy(push, &idx_zero, sizeof(idx_zero));
   span.offset_B = 0;
   span.halfs = 2;
   CHECK(hk_g17p_dma_indexed_address(&span, 0, 16384u, push) ==
         AGX_ZERO_PAGE_ADDRESS);
   CHECK(hk_g17p_dma_indexed_address(&span, set_addr, 0u, push) ==
         AGX_ZERO_PAGE_ADDRESS);
   CHECK(hk_g17p_dma_indexed_address(&span, UINT64_MAX - 63u, 64u, push) ==
         AGX_ZERO_PAGE_ADDRESS);
   CHECK(hk_g17p_dma_indexed_address(&span, UINT64_MAX - 16383u, 64u, push) ==
         AGX_ZERO_PAGE_ADDRESS);
}

/* Verify inline HAL300 Mode-1 (INDIRECT_GLOBAL) and Mode-2 (INDIRECT_LOCAL)
 * compute dispatch encoding and stream coalescing on G18G:
 * - Zero libagx_g18_indirect_launch helper kicks (standalone fixture has no
 *   precompiled libagx table, so any helper fallback would fail).
 * - Zero g18_dispatch_sealed stream splits before HK_AGX3D_BATCH_LAUNCHES.
 * - Flags=5 strong tails (0x60001560 / 0x6000157c under alias scope), never
 *   flags=0 (0x60000160) weak barriers.
 * - Independent indirect dispatches overlap; pipeline barriers preserve the
 *   flags=5 strong barrier before indirect argument reads.
 * - g18_compute_resources keeps local_size for Mode-1 and zeroes local_size
 *   with flags bit 3 set once Mode-2 joins the stream. */
static void
test_g18g_native_indirect_dispatch_coalescing(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G18G);
   /* Remove gfx_cs from control_streams so pipeline barriers keep the open
    * CDM stream alive (outside a render pass with no open graphics batch). */
   list_del(&f->gfx_cs.node);
   f->cmd.current_cs.gfx = NULL;

   struct hk_descriptor_set_layout *late_layout = create_late_sampler_layout(
      &f->pdev, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT, 0);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};
   struct hk_api_shader *cs_api = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE, build_sampled_2d_compute_shader(), 1,
      layouts);
   struct hk_shader *cs_s = hk_only_variant(cs_api);
   const struct agx_workgroup wg =
      agx_workgroup(cs_s->b.info.workgroup_size[0],
                    cs_s->b.info.workgroup_size[1],
                    cs_s->b.info.workgroup_size[2]);

   f->cmd.state.cs.shader = cs_api;
   f->cmd.state.cs.descriptors.root.sets[0] = UINT64_C(0x75000000);
   f->cmd.state.cs.descriptors.buffer_active = BITFIELD_BIT(0);
   hk_root_mark_dirty(&f->cmd.state.cs.descriptors);

   const uint8_t *base = f->cs.start;

   /* 1. Direct dispatch (40B launch + 4B strong barrier = 44B). */
   hk_CmdDispatchBase(hk_cmd_buffer_to_handle(&f->cmd), 0, 0, 0, 4, 1, 1);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(!f->cs.g18_dispatch_sealed && f->cs.stats.cmds == 1);
   CHECK((uint8_t *)f->cs.current - base == 44u);
   CHECK(agx3_cmdstream_load_le32(base + 40u) == UINT32_C(0x60001560));

   /* 2. Independent Mode-1 (INDIRECT_GLOBAL) dispatch: elides prior 4B strong
    *    barrier and appends 36B Mode-1 launch + 4B strong barrier -> 80B. */
   const uint64_t groups_va_1 = UINT64_C(0x76001000);
   hk_dispatch_g17g_native(&f->cmd, &f->cs, cs_s,
                           agx_grid_indirect(groups_va_1), wg);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(!f->cs.g18_dispatch_sealed && f->cs.stats.cmds == 2);
   CHECK(list_length(&f->cmd.control_streams) == 1);
   CHECK((uint8_t *)f->cs.current - base == 80u);
   CHECK((agx3_cmdstream_load_le32(base + 40u) >> 27) == 1u);
   CHECK(agx3_cmdstream_load_le32(base + 56u) == (uint32_t)(groups_va_1 >> 32));
   CHECK(agx3_cmdstream_load_le32(base + 60u) == (uint32_t)groups_va_1);
   CHECK(agx3_cmdstream_load_le32(base + 64u) == wg.x &&
         agx3_cmdstream_load_le32(base + 68u) == wg.y &&
         agx3_cmdstream_load_le32(base + 72u) == wg.z);
   CHECK(agx3_cmdstream_load_le32(base + 76u) == UINT32_C(0x60001560));
   CHECK(f->cs.g18_compute_resources.flags == 1u);
   CHECK(f->cs.g18_compute_resources.local_size[0] == wg.x &&
         f->cs.g18_compute_resources.local_size[1] == wg.y &&
         f->cs.g18_compute_resources.local_size[2] == wg.z);

   /* 3. Pipeline barrier (COMPUTE WRITE -> DRAW_INDIRECT READ) keeps the
    *    stream open, preserves 0x60001560, and prevents barrier elision. */
   const VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
   };
   const VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
   CHECK(f->cmd.current_cs.cs == &f->cs && !f->cs.g18_dispatch_sealed);
   CHECK(f->cs.app_dispatch_end == NULL);

   /* 4. Dependent Mode-1 dispatch must NOT elide the 0x60001560 barrier ->
    *    80B + 36B + 4B = 120B. */
   const uint64_t groups_va_2 = UINT64_C(0x76002000);
   hk_dispatch_g17g_native(&f->cmd, &f->cs, cs_s,
                           agx_grid_indirect(groups_va_2), wg);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(!f->cs.g18_dispatch_sealed && f->cs.stats.cmds == 3);
   CHECK((uint8_t *)f->cs.current - base == 120u);
   CHECK(agx3_cmdstream_load_le32(base + 76u) == UINT32_C(0x60001560));
   CHECK((agx3_cmdstream_load_le32(base + 80u) >> 27) == 1u);
   CHECK(agx3_cmdstream_load_le32(base + 116u) == UINT32_C(0x60001560));

   /* 5. Second independent Mode-1 dispatch overlaps #4 (120B - 4B + 40B = 156B). */
   const uint64_t groups_va_3 = UINT64_C(0x76003000);
   hk_dispatch_g17g_native(&f->cmd, &f->cs, cs_s,
                           agx_grid_indirect(groups_va_3), wg);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(!f->cs.g18_dispatch_sealed && f->cs.stats.cmds == 4);
   CHECK((uint8_t *)f->cs.current - base == 156u);
   CHECK((agx3_cmdstream_load_le32(base + 116u) >> 27) == 1u);
   CHECK(agx3_cmdstream_load_le32(base + 152u) == UINT32_C(0x60001560));

   /* 6. Pipeline barrier + active VA alias upgrades trailing barrier to
    *    0x6000157c, and a following Mode-2 (INDIRECT_LOCAL) dispatch emits
    *    24B Mode-2 launch + 0x6000157c (156B + 28B = 184B), sets flags bit 3
    *    and zeroes g18_compute_resources.local_size. */
   p_atomic_set(&f->dev.alias_live, 1);
   hk_CmdPipelineBarrier2(hk_cmd_buffer_to_handle(&f->cmd), &dep);
   CHECK(agx3_cmdstream_load_le32(base + 152u) == UINT32_C(0x6000157c));

   const uint64_t local_va = UINT64_C(0x76004000);
   hk_dispatch_g17g_native(&f->cmd, &f->cs, cs_s,
                           agx_grid_indirect_local(local_va),
                           agx_workgroup(0, 0, 0));
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(!f->cs.g18_dispatch_sealed && f->cs.stats.cmds == 5);
   CHECK(list_length(&f->cmd.control_streams) == 1);
   CHECK((uint8_t *)f->cs.current - base == 184u);
   CHECK((agx3_cmdstream_load_le32(base + 156u) >> 27) == 2u);
   CHECK(agx3_cmdstream_load_le32(base + 172u) == (uint32_t)(local_va >> 32));
   CHECK(agx3_cmdstream_load_le32(base + 176u) == (uint32_t)local_va);
   CHECK(agx3_cmdstream_load_le32(base + 180u) == UINT32_C(0x6000157c));
   CHECK(f->cs.g18_compute_resources.flags == ((1u << 0) | (1u << 3)));
   CHECK(f->cs.g18_compute_resources.local_size[0] == 0 &&
         f->cs.g18_compute_resources.local_size[1] == 0 &&
         f->cs.g18_compute_resources.local_size[2] == 0);

   /* Verify zero flags=0 (0x60000160) weak barriers anywhere in the stream. */
   for (size_t off = 0; off < 184u; off += 4)
      CHECK(agx3_cmdstream_load_le32(base + off) != UINT32_C(0x60000160));

   /* 7. Hitting HK_AGX3D_BATCH_LAUNCHES seals the stream with 0x40000000. */
   f->cs.stats.cmds = HK_AGX3D_BATCH_LAUNCHES - 1;
   f->cs.app_dispatch_end = NULL;
   hk_dispatch_g17g_native(&f->cmd, &f->cs, cs_s,
                           agx_grid_indirect(groups_va_1), wg);
   CHECK(!vk_command_buffer_has_error(&f->cmd.vk));
   CHECK(f->cs.g18_dispatch_sealed);
   CHECK(f->cs.stats.cmds == HK_AGX3D_BATCH_LAUNCHES);
   CHECK((uint8_t *)f->cs.current - base == 184u + 36u + 4u + 4u);
   CHECK(agx3_cmdstream_load_le32(base + 184u + 36u) == UINT32_C(0x6000157c));
   CHECK(agx3_cmdstream_load_le32(base + 184u + 40u) == UINT32_C(0x40000000));

   hk_api_shader_destroy(&f->dev.vk, &cs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   fixture_finish(f);
   free(f);
}

static void
test_fs2cs_deferred_emulation_twin_after_fast_bind_only(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);
   hk_fs2cs_cache_init(&f->dev);

   struct hk_descriptor_set_layout *late_layout =
      create_late_sampler_and_tbuf_layout(&f->pdev);
   struct vk_descriptor_set_layout *layouts[1] = {&late_layout->vk};

   p_atomic_set(&f->pdev.border_emulation, 0);
   p_atomic_set(&f->pdev.minmax_emulation, 0);
   p_atomic_set(&f->pdev.lod_bias_emulation, 0);
   p_atomic_set(&f->pdev.long_texel_buffer, 0);
   p_atomic_set(&f->pdev.min_lod_emulation_mask, 0);

   nir_shader *fs_nir = build_fs2cs_sampled_and_tbuf_fs(false);
   nir_foreach_function_impl(impl, fs_nir) {
      nir_builder b = nir_builder_create(impl);
      nir_foreach_block(block, impl) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_tex)
               continue;
            nir_tex_instr *tex = nir_instr_as_tex(instr);
            if (tex->op == nir_texop_tex) {
               b.cursor = nir_before_instr(instr);
               tex->op = nir_texop_txb;
               nir_tex_instr_add_src(tex, nir_tex_src_bias,
                                     nir_imm_float(&b, 0.5f));
            }
         }
      }
   }
   struct hk_api_shader *vs_api =
      compile_stage(&f->dev, MESA_SHADER_VERTEX, build_plain_fullscreen_vs(), 1,
                    layouts);
   struct hk_api_shader *fs_api =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, fs_nir, 1, layouts);

   /* Plain fast_bind_only FS that zeroes gfx->*_free_stages and trigger masks
    * when bound after D1. */
   nir_builder pb = nir_builder_init_simple_shader(
      MESA_SHADER_FRAGMENT, &agx_nir_options, "fs2cs fast_bind_only fs");
   pb.shader->info.internal = false;
   nir_variable *out = nir_variable_create(pb.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "out");
   out->data.location = FRAG_RESULT_DATA0;
   nir_store_var(&pb, out, nir_imm_vec4(&pb, 1.0f, 0.0f, 0.0f, 1.0f), 0xf);
   struct hk_api_shader *fs_plain =
      compile_stage(&f->dev, MESA_SHADER_FRAGMENT, pb.shader, 0, NULL);

   CHECK(fs_plain->fast_bind_only);
   CHECK(!fs_api->fast_bind_only);
   CHECK(fs_api->border_source != NULL);
   CHECK(fs_api->min_lod_source != NULL);
   CHECK(fs_api->lod_bias_source != NULL);
   CHECK(fs_api->long_texel_source != NULL);

   /* Bind D1's shaders, then bind P2's fast_bind_only FS so gfx->*_free_stages
    * and trigger/unemulated masks are cleared to 0. */
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_VERTEX, vs_api);
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_FRAGMENT, fs_api);
   hk_cmd_bind_graphics_shader(&f->cmd, MESA_SHADER_FRAGMENT, fs_plain);
   CHECK(f->cmd.state.gfx.border_free_stages == 0);
   CHECK(f->cmd.state.gfx.minmax_free_stages == 0);
   CHECK(f->cmd.state.gfx.min_lod_free_stages == 0);
   CHECK(f->cmd.state.gfx.sparse_bda_free_stages == 0);
   CHECK(f->cmd.state.gfx.lod_bias_free_stages == 0);
   CHECK(f->cmd.state.gfx.long_texel_free_stages == 0);
   CHECK(f->cmd.state.gfx.store_window_free_stages == 0);
   CHECK(f->cmd.state.gfx.min_lod_unemulated_mask == 0);
   CHECK(f->cmd.state.gfx.lod_bias_trigger_mask == 0);
   CHECK(f->cmd.state.gfx.long_texel_trigger_mask == 0);
   CHECK(f->cmd.state.gfx.store_window_unemulated_mask == 0);

   /* Simulate fs2cs_prepare_draw() restoring D1's shaders while pending is
    * true and gfx's cached stage/trigger masks still hold P2's zeroes. */
   f->cmd.state.fs2cs.pending = true;
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_api;

   /* Baseline: no emulation active -> returns unpromoted fs_api. */
   struct hk_shader *vs_s = NULL, *fs_s = NULL;
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(vs_s == &vs_api->variants[HK_VS_VARIANT_HW] &&
         fs_s == &fs_api->variants[0]);

   /* 1. minLod activation must still promote fs_api despite zero gfx masks. */
   __atomic_store_n(&f->pdev.min_lod_emulation_mask,
                    fs_api->min_lod_candidate_mask, __ATOMIC_RELEASE);
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(fs_s != &fs_api->variants[0]);
   __atomic_store_n(&f->pdev.min_lod_emulation_mask, 0u, __ATOMIC_RELEASE);

   /* 2. lod_bias activation must still promote fs_api despite zero gfx masks. */
   p_atomic_set(&f->pdev.lod_bias_emulation, fs_api->lod_bias_trigger_mask);
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(fs_s != &fs_api->variants[0]);
   p_atomic_set(&f->pdev.lod_bias_emulation, 0);

   /* 3. long_texel activation must still promote fs_api despite zero gfx masks. */
   p_atomic_set(&f->pdev.long_texel_buffer, fs_api->long_texel_trigger_mask);
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(fs_s != &fs_api->variants[0]);
   p_atomic_set(&f->pdev.long_texel_buffer, 0);

   /* 4. border activation with a bound border descriptor set must still promote
    *    fs_api despite gfx->border_free_stages == 0. */
   struct hk_descriptor_set border_set = {
      .layout = late_layout,
      .border_sampler_flags = HK_BORDER_SAMPLER_CUSTOM,
   };
   f->cmd.state.gfx.descriptors.sets[0] = &border_set;
   f->cmd.state.gfx.descriptors.bound_sets_mask = BITFIELD_BIT(0);
   f->cmd.state.gfx.descriptors.border_sets_mask = BITFIELD_BIT(0);
   p_atomic_set(&f->pdev.border_emulation, 1);
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(fs_s != &fs_api->variants[0]);
   p_atomic_set(&f->pdev.border_emulation, 0);
   f->cmd.state.gfx.descriptors.sets[0] = NULL;
   f->cmd.state.gfx.descriptors.bound_sets_mask = 0;
   f->cmd.state.gfx.descriptors.border_sets_mask = 0;

   /* 5. fast_bind_only pair resolves cleanly without touching emulation paths. */
   f->cmd.state.gfx.shaders[MESA_SHADER_FRAGMENT] = fs_plain;
   CHECK(hk_fs2cs_get_bound_shaders(&f->cmd, &vs_s, &fs_s));
   CHECK(fs_s == &fs_plain->variants[0]);

   f->cmd.state.fs2cs.pending = false;
   hk_api_shader_destroy(&f->dev.vk, &fs_plain->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &fs_api->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &vs_api->vk, &f->dev.vk.alloc);
   free(late_layout);
   hk_fs2cs_cache_finish(&f->dev);
   fixture_finish(f);
   free(f);
}

static void
test_g18g_combined_tables_rejects_uab_pool_layout(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G18G);
   /* Image UAB and descriptor-buffer device features disabled; uab_layout
    * carries UPDATE_AFTER_BIND_POOL_BIT. */
   f->dev.vk.enabled_features.descriptorBuffer = false;
   f->dev.vk.enabled_features.descriptorBindingSampledImageUpdateAfterBind = false;
   f->dev.vk.enabled_features.descriptorBindingStorageImageUpdateAfterBind = false;

   static const VkDescriptorType types[2] = {
      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
      VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
   };
   struct hk_descriptor_set_layout *static_layout =
      create_late_layout_bindings(&f->pdev, types, ARRAY_SIZE(types), 0, 0);
   struct hk_descriptor_set_layout *uab_layout = create_late_layout_bindings(
      &f->pdev, types, ARRAY_SIZE(types),
      VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT, 0);
   struct vk_descriptor_set_layout *static_sets[1] = {&static_layout->vk};
   struct vk_descriptor_set_layout *uab_sets[1] = {&uab_layout->vk};

   struct hk_api_shader *cs_static = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_image_write_compute_shader(), 1, static_sets);
   struct hk_api_shader *cs_uab = compile_stage(
      &f->dev, MESA_SHADER_COMPUTE,
      build_sampled_2d_image_write_compute_shader(), 1, uab_sets);

   CHECK(cs_static->variants[0].info.agx3_g18_tables_valid);
   CHECK(!cs_uab->variants[0].info.agx3_g18_tables_valid);

   hk_api_shader_destroy(&f->dev.vk, &cs_uab->vk, &f->dev.vk.alloc);
   hk_api_shader_destroy(&f->dev.vk, &cs_static->vk, &f->dev.vk.alloc);
   free(uab_layout);
   free(static_layout);
   fixture_finish(f);
   free(f);
}

static void
test_reset_trims_oversized_lazy_twin_arrays(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f != NULL);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_lazy_twin_ref ref = {
      .refcnt = 2,
   };
   struct hk_lazy_twin_ref *ref_ptr = &ref;
   struct util_dynarray *arrays[] = {
      &f->cmd.lazy_twin_refs,
      &f->cmd.lazy_twin_border_uab_sets,
      &f->cmd.lazy_twin_minmax_uab_sets,
      &f->cmd.lazy_twin_bos,
   };

   /* Steady-state capacities (<= 64 KiB) stay warm across reset. */
   for (unsigned i = 0; i < ARRAY_SIZE(arrays); ++i)
      CHECK(util_dynarray_ensure_cap(arrays[i], 64u * 1024u) != NULL);
   util_dynarray_append(&f->cmd.lazy_twin_refs, ref_ptr);
   f->cmd.lazy_twin_held[0] = &ref;

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   CHECK(p_atomic_read(&ref.refcnt) == 1);
   CHECK(f->cmd.lazy_twin_held[0] == NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(arrays); ++i) {
      CHECK(arrays[i]->size == 0);
      CHECK(arrays[i]->capacity >= 64u * 1024u);
      CHECK(arrays[i]->data != NULL);
   }

   /* Oversized burst capacities (> 64 KiB) are released on reset. */
   p_atomic_set(&ref.refcnt, 2);
   for (unsigned i = 0; i < ARRAY_SIZE(arrays); ++i)
      CHECK(util_dynarray_ensure_cap(arrays[i], 256u * 1024u) != NULL);
   util_dynarray_append(&f->cmd.lazy_twin_refs, ref_ptr);
   f->cmd.lazy_twin_held[0] = &ref;

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   CHECK(p_atomic_read(&ref.refcnt) == 1);
   CHECK(f->cmd.lazy_twin_held[0] == NULL);
   for (unsigned i = 0; i < ARRAY_SIZE(arrays); ++i) {
      CHECK(arrays[i]->size == 0);
      CHECK(arrays[i]->capacity == 0);
      CHECK(arrays[i]->data == NULL);
   }

   fixture_finish(f);
   free(f);
}

static void
test_lazy_twin_sites_chunked_pool_recycling(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_lazy_twin_ref *ref = hk_lazy_twin_ref_create(NULL);
   CHECK(ref);

   const unsigned total = HK_LAZY_TWIN_CHUNK_SITES * 4u + 44u;
   uint8_t dummy[512] = {0};
   struct hk_lazy_twin_site *p0 = NULL;
   struct hk_lazy_twin_site *p64 = NULL;

   for (unsigned i = 0; i < total; ++i) {
      struct hk_lazy_twin_site *slot =
         hk_cmd_buffer_begin_lazy_twin_site(&f->cmd);
      CHECK(slot != NULL);
      *slot = (struct hk_lazy_twin_site){
         .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
         .ref = ref,
         .cs = &f->cs,
         .record = dummy + i,
         .needs_border = true,
      };
      const uint32_t idx = hk_cmd_buffer_commit_lazy_twin_site(&f->cmd, slot);
      CHECK(idx == i + 1u);
      if (i == 0)
         p0 = slot;
      if (i == HK_LAZY_TWIN_CHUNK_SITES)
         p64 = slot;
   }

   /* Fixed chunks never relocate earlier sites across growth. */
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == total);
   CHECK(f->cmd.lazy_twin_sites.chunk_count == 5u);
   CHECK(hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 0) == p0);
   CHECK(hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites,
                              HK_LAZY_TWIN_CHUNK_SITES) == p64);

   unsigned seen = 0;
   hk_lazy_twin_sites_foreach(&f->cmd.lazy_twin_sites, s) {
      CHECK(s->record == dummy + seen);
      seen++;
   }
   CHECK(seen == total);

   /* Resetting the CB releases all chunks: capped pool freelist keeps at most
    * HK_LAZY_TWIN_POOL_FREE_MAX chunks and frees the overflow immediately. */
   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   CHECK(hk_lazy_twin_site_count(&f->cmd.lazy_twin_sites) == 0);
   CHECK(f->cmd.lazy_twin_sites.chunk_count == 0);
   CHECK(f->pool.num_free_lazy_twin_chunks == HK_LAZY_TWIN_POOL_FREE_MAX);

   /* Subsequent recordings reuse chunks from the pool freelist without malloc. */
   for (unsigned i = 0; i < HK_LAZY_TWIN_CHUNK_SITES + 5u; ++i) {
      struct hk_lazy_twin_site site = {
         .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
         .ref = ref,
         .cs = &f->cs,
         .record = dummy + i,
         .needs_border = true,
      };
      CHECK(hk_cmd_buffer_add_lazy_twin_site(&f->cmd, &site) == i + 1u);
   }
   CHECK(f->cmd.lazy_twin_sites.chunk_count == 2u);
   CHECK(f->pool.num_free_lazy_twin_chunks == HK_LAZY_TWIN_POOL_FREE_MAX - 2u);

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   CHECK(f->cmd.lazy_twin_sites.chunk_count == 0);
   CHECK(f->pool.num_free_lazy_twin_chunks == HK_LAZY_TWIN_POOL_FREE_MAX);

   hk_lazy_twin_ref_unref(ref);
   fixture_finish(f);
   free(f);
}

static void
test_lazy_twin_sites_foreach_break(void)
{
   struct patch_fixture *f = calloc(1, sizeof(*f));
   CHECK(f);
   fixture_init(f, AGX_CHIP_G17P);

   struct hk_lazy_twin_ref *ref = hk_lazy_twin_ref_create(NULL);
   CHECK(ref);

   const unsigned total = HK_LAZY_TWIN_CHUNK_SITES * 2u + 17u;
   uint8_t dummy[256] = {0};
   for (unsigned i = 0; i < total; ++i) {
      struct hk_lazy_twin_site *slot =
         hk_cmd_buffer_begin_lazy_twin_site(&f->cmd);
      CHECK(slot != NULL);
      *slot = (struct hk_lazy_twin_site){
         .kind = HK_LAZY_TWIN_SITE_AGX3_CDM_DIRECT,
         .ref = ref,
         .cs = &f->cs,
         .record = dummy + i,
         .needs_border = true,
      };
      CHECK(hk_cmd_buffer_commit_lazy_twin_site(&f->cmd, slot) == i + 1u);
   }

   /* Break within the first chunk stops immediately. */
   unsigned visited = 0;
   struct hk_lazy_twin_site *stopped = NULL;
   hk_lazy_twin_sites_foreach(&f->cmd.lazy_twin_sites, s) {
      visited++;
      if (s->record == dummy + 5) {
         stopped = s;
         break;
      }
   }
   CHECK(visited == 6u);
   CHECK(stopped == hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, 5));

   /* Break right on a chunk boundary stops immediately without entering chunk 1. */
   visited = 0;
   stopped = NULL;
   hk_lazy_twin_sites_foreach(&f->cmd.lazy_twin_sites, s) {
      visited++;
      if (s->record == dummy + (HK_LAZY_TWIN_CHUNK_SITES - 1u)) {
         stopped = s;
         break;
      }
   }
   CHECK(visited == HK_LAZY_TWIN_CHUNK_SITES);
   CHECK(stopped == hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites,
                                         HK_LAZY_TWIN_CHUNK_SITES - 1u));

   /* Break in a subsequent chunk stops immediately across chunk boundaries. */
   const unsigned cross_idx = HK_LAZY_TWIN_CHUNK_SITES + 7u;
   visited = 0;
   stopped = NULL;
   hk_lazy_twin_sites_foreach(&f->cmd.lazy_twin_sites, s) {
      visited++;
      if (s->record == dummy + cross_idx) {
         stopped = s;
         break;
      }
   }
   CHECK(visited == cross_idx + 1u);
   CHECK(stopped == hk_lazy_twin_site_at(&f->cmd.lazy_twin_sites, cross_idx));

   /* continue advances normally across chunks without triggering early break. */
   unsigned odd_count = 0;
   visited = 0;
   hk_lazy_twin_sites_foreach(&f->cmd.lazy_twin_sites, s) {
      visited++;
      if (((uintptr_t)((const uint8_t *)s->record - dummy) & 1u) == 0u)
         continue;
      odd_count++;
   }
   CHECK(visited == total);
   CHECK(odd_count == total / 2u);

   hk_cmd_buffer_reset_lazy_twin_sites(&f->cmd);
   hk_lazy_twin_ref_unref(ref);
   fixture_finish(f);
   free(f);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   if (argc > 1) {
      CHECK(!strcmp(argv[1], "batched_indirect"));
      test_batched_indirect();
      glsl_type_singleton_decref();
      printf("PASS hk_batch_indirect_late_lazy\n");
      return 0;
   }
   test_reset_trims_oversized_lazy_twin_arrays();
   test_nested_cdm_site_moves();
   test_compute_end_to_end(AGX_CHIP_G14G);
   test_compute_end_to_end(AGX_CHIP_G17P);
   test_compute_end_to_end(AGX_CHIP_G17S);
   test_compute_end_to_end(AGX_CHIP_G18G);
   test_graphics_vs_fs_patching(AGX_CHIP_G14G);
   test_graphics_vs_fs_patching(AGX_CHIP_G17P);
   test_graphics_vs_fs_patching(AGX_CHIP_G17S);
   test_graphics_vs_fs_patching(AGX_CHIP_G18G);
   test_agx3_ray_query_twin_uniforms(AGX_CHIP_G16G);
   test_agx3_ray_query_twin_uniforms(AGX_CHIP_G17P);
   test_agx3_compute_ray_query_twin_uniforms(AGX_CHIP_G15G);
   test_agx3_compute_ray_query_twin_uniforms(AGX_CHIP_G16G);
   test_agx3_compute_ray_query_twin_uniforms(AGX_CHIP_G17P);
   for (enum epilog_uniforms mode = EPILOG_BLEND_CONSTANTS;
        mode <= EPILOG_SPILL_TABLE; ++mode) {
      test_agx3_epilog_twin_uniforms(AGX_CHIP_G15G, mode);
      test_agx3_epilog_twin_uniforms(AGX_CHIP_G16G, mode);
      test_agx3_epilog_twin_uniforms(AGX_CHIP_G17P, mode);
      test_agx3_epilog_twin_uniforms(AGX_CHIP_G17S, mode);
      test_agx3_epilog_twin_uniforms(AGX_CHIP_G18G, mode);
   }
   test_agx3_epilog_twin_uniforms(AGX_CHIP_G17S, EPILOG_INLINE_SPILL_TABLE);
   for (unsigned i = 0; i < 4; ++i) {
      test_m5_inline_feedback_loop_read_order(AGX_CHIP_G17S, i & 1, i & 2);
      test_m5_inline_feedback_loop_read_order(AGX_CHIP_G17G, i & 1, i & 2);
   }
   test_agx3_all_ranges_ray_query_vertex(AGX_CHIP_G15G);
   test_agx3_all_ranges_ray_query_vertex(AGX_CHIP_G16G);
   test_agx3_all_ranges_ray_query_vertex(AGX_CHIP_G17P);
   test_agx3_no_helper_scratch(AGX_CHIP_G17P);
   test_agx3_no_helper_scratch(AGX_CHIP_G17S);
   test_edge_cases_g17p();
   test_g17p_fast_direct_set_rebind();
   test_compute_workgroup_split_mismatch(AGX_CHIP_G14G);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G17P);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G17S);
   test_compute_workgroup_split_mismatch(AGX_CHIP_G18G);
   test_unsignaled_external_wait_patching();
   test_m5_graphics_spilling_twin_render_resources(true);
   test_m5_graphics_spilling_twin_render_resources(false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G15G, false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17P, false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17P, true);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17S, false);
   test_agx3_fs_lazy_twin_site_fresh_root_after_rebind(AGX_CHIP_G17S, true);
   test_agx3_indirect_multi_declines_late_lazy_vs(AGX_CHIP_G17P);
   test_agx3_indirect_multi_declines_late_lazy_vs(AGX_CHIP_G17S);
   test_agx3_indirect_multi_late_texel_buffer_vs(AGX_CHIP_G17P, false);
   test_agx3_indirect_multi_late_texel_buffer_vs(AGX_CHIP_G17P, true);
   test_agx3_indirect_multi_late_texel_buffer_vs(AGX_CHIP_G17S, false);
   test_agx3_indirect_multi_late_texel_buffer_vs(AGX_CHIP_G17S, true);
   test_agx3_push_only_vs_declines_dynbuf_for_late_lazy(AGX_CHIP_G17P);
   test_agx3_push_only_vs_declines_dynbuf_for_late_lazy(AGX_CHIP_G17S);
   test_agx3_root_bypass_fs_with_late_lazy(AGX_CHIP_G17P);
   test_agx3_root_bypass_fs_with_late_lazy(AGX_CHIP_G17S);
   test_fbl_and_mesh_fs_twins_preserve_layout_on_late_lazy();
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G13G,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G14G,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17S,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G18G,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17P,
                                                 HK_FS2CS_BLOCK_NONE);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17P,
                                                 HK_FS2CS_BLOCK_U8NORM_4);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip(AGX_CHIP_G17P,
                                                 HK_FS2CS_BLOCK_F16_4);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip_ex(
      AGX_CHIP_G17P, HK_FS2CS_BLOCK_F16_4, HK_FS2CS_BLOCK_F16_1);
   test_fs2cs_late_desc_lazy_twin_patch_for_chip_ex(
      AGX_CHIP_G17P, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_RG11B10F);
   test_fs2cs_block_store_lazy_twin_cap_crossing(
      AGX_CHIP_G15G, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_NONE, false);
   test_fs2cs_block_store_lazy_twin_cap_crossing(
      AGX_CHIP_G15G, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_NONE, true);
   test_fs2cs_block_store_lazy_twin_cap_crossing(
      AGX_CHIP_G16G, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_NONE, false);
   test_fs2cs_block_store_lazy_twin_cap_crossing(
      AGX_CHIP_G16G, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_NONE, true);
   test_fs2cs_block_store_lazy_twin_cap_crossing(
      AGX_CHIP_G16G, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_RG11B10F, false);
   test_fs2cs_block_store_lazy_twin_cap_crossing(
      AGX_CHIP_G16G, HK_FS2CS_BLOCK_RG11B10F, HK_FS2CS_BLOCK_RG11B10F, true);
   test_g18g_fs2cs_uniform_dma_no_duplicate();
   test_g18g_fs2cs_barrier_elision();
   test_g18g_preamble_hoist_dispatch();
   test_agx3_lod_bias_reusable_cb_transitions(AGX_CHIP_G17P);
   test_agx3_lod_bias_reusable_cb_transitions(AGX_CHIP_G17S);
   test_agx3_lod_bias_reusable_cb_transitions(AGX_CHIP_G18G);
   test_local_read_fs_disables_late_desc_lazy_twin();
   test_g17p_dma_indexed_address_and_valid();
   test_g18g_native_indirect_dispatch_coalescing();
   test_fs2cs_deferred_emulation_twin_after_fast_bind_only();
   test_g18g_combined_tables_rejects_uab_pool_layout();
   test_lazy_twin_sites_chunked_pool_recycling();
   test_lazy_twin_sites_foreach_break();
   glsl_type_singleton_decref();
   printf("PASS hk_late_desc_lazy_twin_patch_test\n");
   return 0;
}
