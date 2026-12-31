/*
 * Copyright 2024 Valve Corporation
 * Copyright 2024 Alyssa Rosenzweig
 * Copyright 2022-2023 Collabora Ltd. and Red Hat Inc.
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "aurora/compiler/agx_texture_loop.h"
#include "poly/nir/poly_nir.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/u_dynarray.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "agx_linker.h"
#include "agx_nir_lower_vbo.h"
#include "agx_pack.h"
#include "agx_usc.h"
#include "agx_uvs.h"
#include "agx_vdm_mesh_core.h"
#include "agx_vdm_state_update_core.h"

#include "hk_agx3_ioto_program_core.h"
#include "hk_device.h"
#include "hk_device_memory.h"
#include "hk_fs_pixel_copy.h"
#include "hk_identity_copy4.h"
#include "hk_meta_gs_cache.h"
#include "hk_nir_root_size.h"
#include "hk_nir_tensor_ops.h"
#include "hk_pack_loop_bound.h"
#include "hk_private.h"
#include "hk_nir_lower_mesh.h"
#include "hk_sync.h"

#include "nir_xfb_info.h"
#include "nir.h"
#include "shader_enums.h"
#include "vk_pipeline_cache.h"

#include "nir_defines.h"

#include "vk_shader.h"

static inline bool
hk_local_read_tilebuffer(enum agx_chip chip)
{
   return agx_chip_local_read_tilebuffer(chip) ||
          (agx_chip_isa_encoding(chip) == AGX_ISA_ENCODING_AGX2 &&
           agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2);
}

struct hk_physical_device;
struct hk_compute_pair_info;
struct hk_compute_pair_producer;
struct hk_pipeline_compilation_ctx;
struct vk_descriptor_set_layout;
struct vk_graphics_pipeline_state;
struct vk_pipeline_cache;
struct vk_pipeline_layout;
struct vk_pipeline_robustness_state;
struct vk_shader_module;

struct hk_tess_info {
   enum tess_primitive_mode mode : 8;
   enum gl_tess_spacing spacing  : 8;
   bool points;
   bool ccw;
};
static_assert(sizeof(struct hk_tess_info) == 4, "packed");

static struct hk_tess_info
hk_tess_info_merge(struct hk_tess_info a, struct hk_tess_info b)
{
   static_assert(TESS_PRIMITIVE_UNSPECIFIED == 0, "zero state");
   static_assert(TESS_SPACING_UNSPECIFIED == 0, "zero state");

   /* Just merge by OR'ing the raw bits */
   uint32_t x, y;
   memcpy(&x, &a, sizeof(x));
   memcpy(&y, &b, sizeof(y));

   x |= y;

   struct hk_tess_info out;
   memcpy(&out, &x, sizeof(out));
   return out;
}

enum hk_vs_cover_shape {
   HK_VS_COVER_TRI3 = 0,        /* 3-vertex triangle (list / strip / fan) */
   HK_VS_COVER_QUAD4_STRIP = 1, /* 4-vertex quad (triangle strip) */
   HK_VS_COVER_QUAD4_FAN = 2,   /* 4-vertex quad (triangle fan) */
   HK_VS_COVER_QUAD6_LIST = 3,  /* 6-vertex quad (triangle list) */
};

enum hk_vs_cover_mask {
   HK_VS_COVER_TRI3_BIT = BITFIELD_BIT(HK_VS_COVER_TRI3),
   HK_VS_COVER_QUAD4_STRIP_BIT = BITFIELD_BIT(HK_VS_COVER_QUAD4_STRIP),
   HK_VS_COVER_QUAD4_FAN_BIT = BITFIELD_BIT(HK_VS_COVER_QUAD4_FAN),
   HK_VS_COVER_QUAD6_LIST_BIT = BITFIELD_BIT(HK_VS_COVER_QUAD6_LIST),
   HK_VS_COVER_SHAPES_MASK = 0x0f,
   /* gl_Position is algebraically independent of firstVertex / firstInstance
    * for non-indexed draws. */
   HK_VS_COVER_INDEP_FIRST_VERTEX_BIT = BITFIELD_BIT(4),
   HK_VS_COVER_INDEP_FIRST_INSTANCE_BIT = BITFIELD_BIT(5),
   /* Clip-space z falls in [-w, 0) for at least one vertex, requiring either
    * VK_EXT_depth_clip_control (negativeOneToOne) or depthClampEnable. */
   HK_VS_COVER_Z_NEG_ONE_OR_CLAMP_BIT = BITFIELD_BIT(6),
   /* gl_Position is jointly algebraically independent of both firstVertex and
    * firstInstance simultaneously (no cross-term). */
   HK_VS_COVER_INDEP_BOTH_BIT = BITFIELD_BIT(7),
};

enum hk_vs_cover_winding {
   HK_VS_COVER_WINDING_MIXED = 0,
   HK_VS_COVER_WINDING_CW = 1,  /* clip-space signed area > 0 */
   HK_VS_COVER_WINDING_CCW = 2, /* clip-space signed area < 0 */
};

enum hk_vs_cover_z_mask {
   /* All vertices of the covering primitive share an exact constant NDC z
    * (pos.z / pos.w) when firstVertex == 0 and firstInstance == 0. */
   HK_VS_COVER_Z_CONST_BIT = BITFIELD_BIT(0),
   /* The constant NDC z is algebraically independent of firstVertex /
    * firstInstance / both simultaneously. */
   HK_VS_COVER_Z_INDEP_FIRST_VERTEX_BIT = BITFIELD_BIT(1),
   HK_VS_COVER_Z_INDEP_FIRST_INSTANCE_BIT = BITFIELD_BIT(2),
   HK_VS_COVER_Z_INDEP_BOTH_BIT = BITFIELD_BIT(3),
};

/* Register 0..3 is the vertex attribute. Constants and unique UBO words
 * follow, then one register per instruction in topological order. Keep
 * enough leaves for two complete transforms and their literal operands. */
#define HK_POS_WORDS 40
#define HK_POS_OPS 64
#define HK_POS_FIRST_OP (4 + HK_POS_WORDS)
#define HK_POS_UBOS 2

enum hk_position_op {
   HK_POS_NEG, HK_POS_ABS, HK_POS_SAT, HK_POS_ADD, HK_POS_SUB, HK_POS_MUL,
   HK_POS_FMA, HK_POS_MIN, HK_POS_MAX, HK_POS_DIV, HK_POS_RCP,
};

struct hk_position_instr {
   uint8_t op, a, b, c;
};

struct hk_position_program {
   struct hk_position_instr ops[HK_POS_OPS];
   uint32_t word[HK_POS_WORDS]; /* Float bits or relative byte offset. */
   uint64_t loads[HK_POS_UBOS];
   uint8_t words, count, output[4];
};

struct hk_position_ubo {
   uint16_t set, binding;
   /* Compiled layout offset + 1. Zero means no proven push binding. */
   uint16_t push_ubo;
   /* Byte step per firstInstance, UINT32_MAX for zero-only expressions. */
   uint32_t instance_stride;
   uint32_t offset;
};

struct hk_vs_position {
   struct hk_position_program program;
   struct hk_position_ubo ubos[HK_POS_UBOS];
   uint8_t components; /* 0 if unknown, otherwise 2..4 consecutive floats */
   uint8_t attrib;
};

enum hk_vs_position_miss {
   HK_POS_UNKNOWN, HK_POS_OUTPUTS, HK_POS_SIDE_EFFECT, HK_POS_NO_INPUT,
   HK_POS_CONTROL_FLOW, HK_POS_STORE, HK_POS_MISSING, HK_POS_INPUT,
   HK_POS_TERMS, HK_POS_ATTRIBUTE, HK_POS_COEFFICIENT,
};

enum hk_position_term_miss {
   HK_TERM_OK, HK_TERM_DEPTH, HK_TERM_WIDTH, HK_TERM_LIMIT,
   HK_TERM_MIXED_ATTR, HK_TERM_BAD_COL, HK_TERM_NO_ATTR, HK_TERM_OP, HK_TERM_UBO,
};

/* Stored in shader binaries, so never retain pointers into the scratch NIR. */
struct hk_vs_position_note {
   uint8_t term_miss, term_row;
   uint8_t vs_miss_reason;
   uint16_t pos_ops[4];
   uint16_t coeff_op, ubo_off_op, deref_idx_op, descriptor_op;
};

struct hk_vs_cover_info {
   struct hk_vs_position position;
   struct hk_vs_position_note note;
   uint8_t mask;    /* enum hk_vs_cover_mask */
   uint8_t winding; /* 2 bits per hk_vs_cover_shape: enum hk_vs_cover_winding */
   uint8_t z_mask;  /* enum hk_vs_cover_z_mask */
   float const_z;
};

struct hk_vs_position hk_vs_match_position(nir_shader *s);
struct hk_vs_position hk_vs_match_position_ex(nir_shader *s,
                                              struct hk_vs_position_note *note);
bool hk_vs_buffer_coverage_rect(const float pos[6][4],
                                enum hk_vs_cover_shape shape,
                                const float clip_rect[4],
                                enum hk_vs_cover_winding *winding);
bool hk_vs_buffer_coverage(const float pos[6][4], enum hk_vs_cover_shape shape,
                           enum hk_vs_cover_winding *winding);

struct hk_shader_info {
   union {
      struct {
         uint32_t attribs_read;
         BITSET_DECLARE(attrib_components_read, AGX_MAX_ATTRIBS * 4);
         bool use_prolog;
         /* G17P/M5: the shader places the vertices of a direct draw on a
          * triangle or convex quad covering the whole clip-space square in
          * front of the viewer (hk_vs_analyze_coverage()). */
         bool covers_clip_square;
         /* Per-pipeline vertex input robustness (enum agx_robustness_level).
          * Valid only when has_vertex_robustness is true; shader objects leave
          * it false so draw-time prolog/index robustness derives from enabled
          * device features. */
         uint8_t vertex_robustness;
         bool has_vertex_robustness;
         /* The vertex shader reads neither gl_DrawID nor gl_BaseInstance or
          * gl_InstanceID separately: any instance read enters solely through
          * gl_InstanceIndex (base_instance + instance_id). Consecutive
          * indirect draws with identical vertex/index parameters and
          * contiguous firstInstance can then coalesce into one instanced draw
          * when no vertex binding uses VK_VERTEX_INPUT_RATE_INSTANCE. */
         bool instance_index_only;
         /* Detailed clip-space coverage shapes, independence flags and
          * per-shape clip-space winding (struct hk_vs_cover_info). */
         uint8_t covers_clip_mask;
         uint8_t covers_clip_winding;
         uint8_t covers_clip_z_mask;
         float covers_clip_z;
         struct hk_vs_position position;
         struct hk_vs_position_note note;
      } vs;

      struct {
         struct agx_interp_info interp;
         struct agx_fs_epilog_link_info epilog_key;

         bool reads_sample_mask;
         bool post_depth_coverage;
         bool uses_sample_shading;
         bool early_fragment_tests;
         bool writes_memory;

         /* Rasterization samples the G17P coverage updates are compiled for */
         uint8_t g17p_samples;

         /* Every colour output is provably in [0, 1]
          * (agx_nir_fs_colour_outputs_unit_range), allowing blend epilogs to
          * elide redundant UNORM/sRGB source clamps. */
         bool colour_unit_range;

         /* AGX3: the main part's depth/stencil test selector was folded to
          * "this part tests" (hk_fs_key::static_tests); its epilog must not
          * discard. */
         bool static_tests;
         /* G17P: the shader may leave pixels unwritten: it discards, demotes
          * or writes the sample mask. */
         bool may_kill;
         bool m5_inline_sample_shading;
         /* G17P: the main part applies alpha-to-coverage in the coverage
          * update that tests (agx_fs_epilog_key::a2c_in_main). */
         bool a2c_in_main;
         /* Fragment shader reads gl_Layer (VARYING_SLOT_LAYER or LAYER_ID). */
         bool reads_layer;
         /* Fragment shader reads gl_PrimitiveID (VARYING_SLOT_PRIMITIVE_ID).
          * The same for every sample count. */
         bool reads_primitive_id;
         /* Slots of the PerVertexKHR inputs the fragment shader reads. */
         uint64_t per_vertex_inputs;
         /* Those of them where it also reads an input that is not PerVertexKHR,
          * in other components. The same for every sample count. */
         uint64_t per_vertex_shared;
         /* Fragment shader declares or reads any subpass input attachment. */
         bool has_input_attachments;
         /* Input attachment indices read by the fragment shader when every
          * subpass input access resolves to a constant index < HK_MAX_RTS;
          * 0 if none or unknown (dynamic/out-of-range index or unresolvable). */
         uint8_t input_attachment_mask;
         /* AGX3: this main folded the coefficient select of a first-provoking
          * triangle fan to C while the pipeline does not rule those draws out,
          * so it has a hk_shader::first_fan_variant. */
         bool needs_first_fan_variant;
         /* Pre-lowering proof that the fragment shader is a side-effect-free
          * 1:1 copy from one static 2D texture to FRAG_RESULT_DATA0. */
         struct hk_fs_copy_1to1 copy_1to1;
         /* The varying components that this main reads as flat inputs
          * (hk_nir_flat_inputs()). */
         uint64_t flat_inputs;
      } fs;

      struct {
         uint64_t tcs_per_vertex_outputs;
         uint32_t tcs_output_stride;
         uint8_t tcs_output_patch_size;
         uint8_t tcs_nr_patch_outputs;

         struct hk_tess_info info;
      } tess;

      struct poly_gs_info gs;

      /* Compute only. Scheduling estimate, never a packing bound. */
      uint16_t sibling_loop_ops;


      /* Used to initialize the union for other stages */
      uint8_t _pad[32];
   };

   struct hk_mesh_info mesh;
   struct agx_unlinked_uvs_layout uvs;

   /* The components that a software vertex stage writes of each output slot,
    * up to the last one, or 0. Such a stage is the compute variant of a vertex,
    * evaluation, geometry or mesh shader, whose outputs a geometry shader that
    * the driver adds passes on (hk_added_gs_set_components()). */
   uint8_t output_components[VARYING_SLOT_MAX];

   /* Transform feedback buffer strides */
   uint8_t xfb_stride[MAX_XFB_BUFFERS];

   mesa_shader_stage stage : 8;
   uint8_t clip_distance_array_size;
   uint8_t cull_distance_array_size;
   uint8_t set_count;

   /* Positive proof recorded before inserting the default Layer output.
    * Only original vertex/tess/geom hardware variants qualify. False is unknown.
    */
   bool default_layer_zero;

   /* The varying components that this vertex shader writes as zero in a draw of
    * one instance (hk_nir_single_instance_zero_outputs()). Always 0 in other
    * stages, so also in the hardware vertex programs made from them. */
   uint64_t single_instance_zero;

   /* External API memory writes (stores, atomics, transform feedback). */
   bool writes_external_memory;

   /* The shader may read external memory covered by SHADER_READ /
    * SHADER_STORAGE_READ / SHADER_SAMPLED_READ (SSBOs, BDA/global memory,
    * images, texel buffers, ray queries, or any external write/atomic).
    * False only when positively proven before hk_lower_nir_ex() that the
    * shader reads only VBO/IBO/UBO/push-constant/sysval data (which require
    * VERTEX_ATTRIBUTE_READ / INDEX_READ / UNIFORM_READ / INDIRECT_COMMAND_READ
    * / MEMORY_READ). Used on G17P and M5 to gate HK_SYNC_GFX_VTX_MEM on
    * dep_ta (hk_sync.h). */
   bool reads_external_memory;

   /* Positive proof on unlowered Vulkan NIR that this vertex shader's external
    * memory reads (covered by SHADER_READ / SHADER_SAMPLED_READ /
    * SHADER_STORAGE_READ) are exclusively non-buffer VkImage accesses: no
    * SSBOs, no global/BDA loads, no texel buffers, no ray queries, and no
    * external writes/atomics. Such a vertex shader still waits on image and
    * global memory barriers via HK_SYNC_GFX_IMG (and UBO/VB barriers via
    * HK_SYNC_GFX_VTX_UBO / HK_SYNC_GFX_VTX_VB), but does not need to wait on
    * pure VkBufferMemoryBarrier2 SHADER_READ barriers (HK_SYNC_GFX_VTX_MEM)
    * while no linear image aliases a buffer. False is conservative. */
   bool reads_external_images_only;

   /* The shader may read a uniform buffer (VK_ACCESS_2_UNIFORM_READ_BIT),
    * including preamble-promoted UBO loads and inline uniform blocks. False
    * only when positively proven before hk_lower_nir_ex() that the shader
    * reads no UBO (push constants, VBOs, and sysvals do not require
    * UNIFORM_READ_BIT). Used on G17P and M5 to gate HK_SYNC_GFX_VTX_UBO on
    * dep_ta (hk_sync.h). */
   bool reads_ubo;

   /* The shader may access global/BDA memory, ray queries, atomics, or
    * external writes not enumerated by bound descriptor-set UBO/SSBO buffers
    * and VBO/IBO bindings. False only when positively proven on unlowered
    * Vulkan NIR before hk_lower_nir_ex() lowers UBO/SSBOs to global loads. */
   bool reads_global_memory;

   /* The shader samples, loads, stores or queries texel contents of an image
    * (any non-buffer texture instruction or image access, bindless included).
    * On G17P a render whose pre-rasterization shaders read no image does not
    * order its vertex half after image-only barriers (hk_sync.h,
    * HK_SYNC_GFX_IMG). Texel buffers (GLSL_SAMPLER_DIM_BUF, VkBufferView) are
    * tracked separately in reads_texel_buffers.
    */
   bool reads_images;

   /* The shader reads or accesses texel buffers (GLSL_SAMPLER_DIM_BUF,
    * VkBufferView). Buffer barriers synchronize these; CDM texture-cache
    * tracking still inspects this flag alongside reads_images. */
   bool reads_texel_buffers;

   /* The shader may write or atomically modify texel buffers
    * (GLSL_SAMPLER_DIM_BUF, VkBufferView), or uses lowered image-to-global
    * operations whose dimension is no longer visible in NIR. Read-only texel
    * buffer loads/samples leave this false so shaders reading a Buffer<T> SRV
    * while writing optimal images preserve cdm_stream_optimal_images_only. */
   bool writes_texel_buffers;

   /* The shader may write or atomically modify image texel data (PBE stores or
    * image atomics). Read-only texture/image loads leave this false. */
   bool writes_images;

   /* Positive proof that every external memory write in this shader is a
    * non-buffer VkImage store/atomic whose dimension mask is recorded in
    * writes_img_dims (no SSBO/global/BDA stores, no texel-buffer writes, no
    * lowered image-to-global writes, no XFB, no ray queries). False is
    * conservative. */
   bool writes_optimal_images_only;

   /* Bitmask of enum hk_img_dim_bits (1D, 2D, 3D) read or written by non-buffer
    * VkImage ops in this shader. Recorded before agx_nir_lower_texture* lowers
    * texel buffers into 2D ops. Zero when reads_images/writes_images is true
    * means unknown and is treated conservatively as HK_IMG_DIM_ALL. */
   uint8_t reads_img_dims;
   uint8_t writes_img_dims;
   /* Bitmask of descriptor sets (0..HK_MAX_SETS-1) accessed by UBO/SSBO buffer
    * ops, recorded before descriptor lowering (valid only when buf_sets_valid
    * is true; zero when valid proves the shader accesses no descriptor-set
    * buffers, whereas !buf_sets_valid is treated conservatively as
    * BITFIELD_MASK(HK_MAX_SETS)). */
   uint16_t buf_sets_mask;
   uint16_t ubo_sets_mask;
   uint16_t ssbo_read_sets_mask;
   uint16_t ssbo_write_sets_mask;
   /* Per-binding bitmasks (bindings 0..63) of SSBO reads/writes in descriptor
    * set 0; UINT64_MAX when any set-0 SSBO access targets binding >= 64 or
    * cannot be statically attributed to a binding. */
   uint64_t ssbo_read_set0_bindings_mask;
   uint64_t ssbo_write_set0_bindings_mask;
   bool buf_sets_valid;

   /* Bitmasks of descriptor sets (bits 0..HK_MAX_SETS-1) accessed for non-buffer
    * VkImage reads/accesses (img_read_sets_mask) and writes/atomics
    * (img_write_sets_mask). Recorded before hk_nir_lower_descriptors_ex(); fails
    * closed to BITFIELD_MASK(HK_MAX_SETS) on bindless/indirect/lowered-global
    * image ops. Zero when reads_images/writes_images is true means unknown and
    * is treated conservatively as BITFIELD_MASK(HK_MAX_SETS). */
   uint16_t img_read_sets_mask;
   uint16_t img_write_sets_mask;

   /* The shader reads or accesses a storage image descriptor (imageLoad /
    * imageStore / imageAtomic / memory-lowered coherent image op, excluding
    * sampled textures, input attachments, and pure size/sample queries). */
   bool reads_storage_images;

   /* The bounded G17P graphics/compute path lowers one Gen9 combined
    * image/sampler to native texture/sampler state 0. Command recording joins
    * the bound descriptor set and native sampler heap into those CProg slots.
    */
   bool agx3_combined_sampler_valid;
   bool agx3_uses_root;
   bool agx3_gen1_fragment_rq;
   /* Lowered to compact 88 B/thread Profile 1 SCS (0x0058000060010070). */
   bool agx3b_gen1_rq_compact;
   /* HK_ROOT_READS_* classes of root bytes the shader may read. */
   uint8_t agx3_root_reads;
   /* An AGX import (hk_agx_import.c): complete code, into which no prolog
    * or epilog is spliced. It serializes as its record. */
   bool agx_import;
   /* Bitmask of root.dynamic_buffers[] slots statically read by this shader.
    * Non-constant dynamic-buffer indexing sets HK_ROOT_READS_DYNAMIC_BUFFERS. */
   uint64_t agx3_dynbuf_reads;
   /* Bitmask of 32-bit root.push[] dwords read by this shader (UINT64_MAX on
    * non-constant push indexing). Only meaningful when HK_ROOT_READS_PUSH is set. */
   uint64_t agx3_push_read_dwords;
   /* Fragment shaders: hk_nir_root_spans(), split at root.push. */
   struct hk_root_spans agx3_root_spans;
   /* Actual uniform address selected after stage and resource lowering. */
   unsigned agx3_root_uniform;
   bool agx3_txf_texture_valid;
   bool agx3_storage_image_valid;
   /* G18G compute: image access left on the AGX2 bindless form, which
    * silently did nothing on G18G when tested. Refused at dispatch. */
   bool g18_unlowered_image;
   bool agx3_sampled_storage_valid;
   bool agx3_indexed_sampler_valid;
   struct agx_g17p_combined_sampler_binding agx3_combined_sampler;
   struct agx_g17p_txf_binding agx3_txf_texture;
   struct agx_g17p_storage_image_binding agx3_storage_image;
   /* G18G: textures + storage images through per-dispatch tables (implies
    * agx3_storage_image_valid). */
   bool agx3_g18_tables_valid;
   struct agx_g18g_table_binding agx3_g18_tables;
   struct agx_g17p_sampled_storage_binding agx3_sampled_storage;

   /* XXX: is there a less goofy way to do this? I really don't want dynamic
    * allocation here.
    *
    * nir_gather_xfb_info() emits at most one output per component of a
    * captured slot, and vertex-pipeline outputs occupy the slots below
    * VARYING_SLOT_VAR31 + 1. Sixty-four entries overflowed into the next
    * variant (a CTS vertex shader captures 94 outputs).
    */
   nir_xfb_info xfb_info;
   nir_xfb_output_info xfb_outputs[4 * (VARYING_SLOT_VAR31 + 1)];
};

/*
 * Hash table keys for fast-linked shader variants. These contain the entire
 * prolog/epilog key so we only do 1 hash table lookup instead of 2 in the
 * general case where the linked shader is already ready.
 */
struct hk_fast_link_key_vs {
   /* For a relocatable UVS layout (agx_unlinked_uvs_layout::relocatable),
    * where the fragment shader's qualifiers place the varyings
    * (agx_uvs_placement_masks()). Otherwise zero. First, so the key gains no
    * padding. */
   uint64_t uvs_flat, uvs_linear;

   struct agx_vs_prolog_key prolog;
};

#define HK_MAX_LOCAL_READ_BINDINGS 8

struct hk_local_read_binding {
   uint8_t ia_idx;
   uint8_t set;
   uint16_t binding;
   uint16_t elem;
   uint8_t is_ms;
   uint8_t _pad;
};

struct hk_local_read_info {
   uint8_t ia_mask;
   uint8_t ms_mask;
   uint8_t binding_count;
   bool uses_sample_shading;
   struct hk_local_read_binding bindings[HK_MAX_LOCAL_READ_BINDINGS];
};

struct hk_local_read_shader_meta {
   struct agx_fs_epilog_link_info epilog_key;
   uint8_t set_count;
   uint8_t agx3_root_reads;
   uint64_t agx3_dynbuf_reads;
   uint64_t agx3_push_read_dwords;
   bool g17p_colour_unit_range;
   bool static_tests;
   bool may_kill;
   bool a2c_in_main;
   bool early_fragment_tests;
   bool writes_memory;
   bool writes_external_memory;
   bool reads_images;
   bool reads_texel_buffers;
   bool writes_texel_buffers;
   bool writes_images;
   uint8_t reads_img_dims;
   uint8_t writes_img_dims;
   uint16_t img_read_sets_mask;
   uint16_t img_write_sets_mask;
   uint16_t buf_sets_mask;
   uint16_t ubo_sets_mask;
   uint16_t ssbo_read_sets_mask;
   uint16_t ssbo_write_sets_mask;
   uint64_t ssbo_read_set0_bindings_mask;
   uint64_t ssbo_write_set0_bindings_mask;
   bool buf_sets_valid;
   bool reads_storage_images;
   bool agx3_uses_root;
   bool agx3_combined_sampler_valid;
   bool agx3_txf_texture_valid;
   bool agx3_storage_image_valid;
   bool agx3_sampled_storage_valid;
   bool agx3_indexed_sampler_valid;
   unsigned agx3_root_uniform;
   struct agx_g17p_combined_sampler_binding agx3_combined_sampler;
   struct agx_g17p_txf_binding agx3_txf_texture;
   struct agx_g17p_storage_image_binding agx3_storage_image;
   struct agx_g17p_sampled_storage_binding agx3_sampled_storage;
};

struct hk_local_read_link_key {
   int8_t ia_to_rt[HK_MAX_RTS];
   uint8_t enabled;
   uint8_t _pad[3];
};

struct hk_fast_link_key_fs {
   unsigned nr_samples_shaded;
   struct agx_fs_prolog_key prolog;
   struct agx_fs_epilog_key epilog;
   struct hk_local_read_link_key local_read;
   /* The flat inputs that are zero in this draw, as they come from the index of
    * its only instance: the low and high half of a mask as in
    * hk_shader_info::fs.flat_inputs. Only the inline-blend program uses it. */
   uint32_t zero_flat[2];
   bool pure_noop;
   /* The GPU writes the push constants, so the program may not have a constant
    * program that the CPU evaluates. */
   bool generated_push;
};

static inline uint64_t
hk_fast_link_key_zero_flat(const struct hk_fast_link_key_fs *key)
{
   return key->zero_flat[0] | ((uint64_t)key->zero_flat[1] << 32);
}

/* Bounded lock-free cache of drawn immutable fast-linked variants on
 * shader->linked. Sixteen slots cover dynamic state / vertex-input prolog
 * fan-out in uber shaders (e.g. Unity/Unreal vertex shaders with >4 input
 * layouts) without falling back to shader->linked.lock and ht. Slots fill
 * monotonically under shader->linked.lock only when a variant is drawn
 * (prelinks stay in ht until drawn), after linked->fast_key,
 * linked->fast_key_hash, fast_hash[slot], and fast[slot] are initialized, and
 * are published via a release-store to fast_count. Lock-free readers
 * acquire-load fast_count once, check slot 0 directly to avoid hashing the
 * common single-variant hit, and otherwise compute the 32-bit key hash once to
 * filter slots 1..count-1 via fast_hash[] before dereferencing fast[i] and
 * comparing fast_key. Entries remain live until hk_shader_destroy(). */
#define HK_SHADER_FAST_LINK_SLOTS 16

/* A cached fast binary can outlive a cancelled background job. On AGX3C
 * the full compute scheduler can shorten live ranges across independent
 * texture issues and recover occupancy on each pass through the loop. */
static inline bool
hk_compute_has_texture_loop(const nir_shader *nir)
{
   return agx_compute_has_texture_loop(nir);
}

struct hk_first_fan_source;

struct hk_shader {
   struct agx_shader_part b;

   struct hk_shader_info info;
   /* Optional single-sample depth-only main with the test selector folded. */
   struct hk_shader *static_tests_variant;
   /* AGX3 fragment main that folded the first-provoking-fan coefficient
    * select (info.fs.needs_first_fan_variant): the same shader with that
    * select kept, compiled lazily from first_fan_source on the first draw
    * that rasterizes a first-provoking triangle fan (hk_bound_fs()).
    * Published via __ATOMIC_RELEASE once complete; owned, serialized with
    * this shader (compiled form or deferred source). */
   struct hk_shader *first_fan_variant;
   /* Deferred compile inputs for first_fan_variant when
    * info.fs.needs_first_fan_variant is set. Owned by this hk_shader and
    * immutable after creation (apart from its internal build lock) until
    * hk_shader_destroy(). */
   struct hk_first_fan_source *first_fan_source;
   /* Root table prefix a compute shader (or native HAL200 graphics shader)
    * reads (whole table for other stages, zero when unmeasured); serialized
    * after hk_shader_info. */
   uint32_t root_descriptor_size;
   /* G17P mesh: 32-bit words each varying slot takes in the per-primitive
    * record (agx_gen1_mesh_record_layout()), serialized like the root prefix.
    * A fragment shader compiled without this mesh shader reads its
    * per-primitive inputs through hk_mesh_fs_twin(). */
   uint8_t g17p_mesh_primitive_comps[64];
   /* G17P mesh: 32-bit words of each user slot that the mesh shader stores
    * per vertex for PerVertexKHR fragment inputs (zero: none), serialized
    * after the record words. A mesh shader compiled without its fragment
    * shader stores them in its hk_mesh_per_vertex_twin(). */
   uint8_t g17p_mesh_vertex_comps[64];
   struct agx_fragment_face_2_packed frag_face;
   struct agx_counts_packed counts;

   /* Native AGX3 VertexProgramVariant state.  G17P hardware vertex shaders
    * with position and up to two ordinary varying slots populate the exact
    * no-preamble fields; other AGX3 layouts remain zero. */
   struct agx_vdm_state_update_program_info agx3_vdm_state_update;
   /* Matching VertexProgramVariant state with its per-draw constant program
    * stripped, used when the vertex preamble is hoisted into a PREGFX compute
    * dispatch for multi-draw batches. */
   struct agx_vdm_state_update_program_info agx3_vdm_state_update_no_cprog;

   struct hk_pack_loop_bound pack_loop_bound;

   const void *code_ptr;
   uint32_t code_size;
   uint32_t anatomy_hash;
   /* The import's recipe, link and record when info.agx_import. */
   struct hk_agx_import_data *agx_import;
   bool code_is_bo_mapped;
   bool anatomy_hash_valid;

   const void *data_ptr;
   uint32_t data_size;
   /* Process-unique identity of the immutable payload, shared by cache clones. */
   uint64_t constant_data_id;

   /* BO for any uploaded shader part */
   /* Code heap chunk holding the shader aux payload (rodata + preamble), at
    * bo_offset. When bo_size > 0, rodata and preamble live at rodata_bo_offset
    * and preamble_bo_offset rather than inside a full binary_size upload. */
   struct agx_bo *bo;
   uint32_t bo_offset;
   uint32_t bo_size;
   uint32_t rodata_bo_offset;
   uint32_t preamble_bo_offset;

   /* Cache of fast linked variants */
   struct {
      simple_mtx_t lock;
      uint8_t fast_count;
      bool lazy_ht;
      struct hk_linked_shader *fast[HK_SHADER_FAST_LINK_SLOTS];
      uint32_t fast_hash[HK_SHADER_FAST_LINK_SLOTS];
      struct hash_table *ht;
      /* Variants a later program replaced in ht and fast[]
       * (hk_shader_fast_link_replace_locked()). Recorded command buffers may
       * still use them, so they live as long as the shader. */
      struct util_dynarray retired;
   } linked;

   /* The variant was compiled (hk_compile_nir) or deserialized from a
    * compiled variant.  False only for a variant that was never compiled,
    * e.g. the software vertex variant of a shader without a tessellation or
    * geometry successor.  A compiled variant may have zero bytes of code: a
    * G17P fragment shader with no work (an empty main) is all prolog and
    * epilog, so code_size == 0 does not mean "never compiled".
    */
   bool compiled;

   /* If there's only a single possibly linked variant, direct pointer. TODO:
    * Union with the cache to save some space?
    */
   struct hk_linked_shader *only_linked;

   /* For a relocatable UVS layout linked without a prolog, the only_linked
    * program linked for each fragment layout (hk_only_linked_for_fs()),
    * keyed by struct hk_uvs_fs_key under linked.lock. */
   struct hash_table *uvs_linked;

   /* Address to the uploaded preamble section. Preambles are uploaded
    * separately from fast-linked main shaders.
    */
   uint64_t preamble_addr;

   /* Address of the start of the shader data section */
   uint64_t data_addr;

   /* The fragment main's NIR (serialized just before its backend compile or
    * right before preamble formation when g17p_mono_preoptimized is set)
    * and that compile's key, so fast-link can build one program with the
    * draw's colour epilog inlined. NULL when the shape is not eligible. */
   void *g17p_mono_nir;
   size_t g17p_mono_nir_size;
   struct nir_shader *g17p_mono_postopt_nir;
   struct agx_shader_key g17p_mono_key;
   bool g17p_mono_preoptimized;

   /* Set via __ATOMIC_RELEASE once a Tier 1 replacement shader is published,
    * so queued Tier 0 inline-blend compiles (hk_fs_mono_job_run()) skip
    * compiling a program that new draws will not use. */
   bool tier1_superseded;

   /* Fragment NIR with eligible color subpass input attachments lowered to
    * fb_fetch_output load_output intrinsics, so fast-link can inline the
    * colour epilog and read on-chip tile memory directly. NULL if ineligible. */
   void *local_read_nir;
   size_t local_read_nir_size;
   struct agx_shader_key local_read_key;
   struct hk_local_read_info local_read;
   struct hk_local_read_shader_meta local_read_meta;

   /* Extracted 1-thread compute NIR for a hoistable AGX3 vertex preamble, and
    * the lazily compiled compute shader built from it under linked.lock. */
   void *preamble_nir;
   size_t preamble_nir_size;
   struct hk_shader *preamble_cs;
   bool preamble_cs_attempted;

   /* Lowered VS/FS NIR retained for lazy M5 1-draw render-to-compute fusion. */
   void *fs2cs_nir;
   size_t fs2cs_nir_size;
   uint64_t fs2cs_id;
   /* Lock-free cache of block-store pass signatures whose compiled CS failed
    * hk_fs2cs_block_store_cs_ok(), so try_defer_draw() refuses repeat passes
    * before snapshotting state or replaying to VDM. */
   uint64_t fs2cs_block_reject_sig[2];
   /* Lock-free cache of block-store pass signatures whose unrolled CS failed
    * hk_fs2cs_block_store_cs_ok() and recovered with roll_block_fast_loop = 1,
    * so repeat passes compile or look up the rolled variant directly. */
   uint64_t fs2cs_block_roll_sig[2];
};

/* Hash the CPU copy before upload can replace it with a BO mapping. Keep
 * this diagnostic alongside the immutable binary, never in the disk cache.
 * A layout variant can inherit the API shader's state but replace its code.
 */
static inline void
hk_shader_init_anatomy_hash(struct hk_shader *s, const void *code, bool enabled)
{
   /* The profiler is selected once at device creation. Disabled devices
    * never populate these fields, including on copied layout variants. */
   if (likely(!enabled))
      return;

   s->anatomy_hash_valid = code && s->code_size;
   if (s->anatomy_hash_valid)
      s->anatomy_hash = _mesa_hash_data(code, s->code_size);
}

static inline uint64_t
hk_shader_code_va(const struct hk_shader *s)
{
   return s->bo->va->addr + s->bo_offset;
}

static inline uint64_t
hk_shader_rodata_base_va(const struct hk_shader *s)
{
   return s->bo_size ? (s->bo->va->addr + s->rodata_bo_offset)
                     : hk_shader_code_va(s);
}

static inline uint32_t
hk_shader_rodata_offset(const struct hk_shader *s)
{
   return s->bo_size ? 0u : s->b.info.rodata.offset;
}

static inline uint32_t
hk_shader_rodata_alloc_size(const struct hk_shader *s)
{
   return s->bo_size ? s->bo_size : s->b.info.binary_size;
}

static inline uint64_t
hk_shader_rodata_va(const struct hk_shader *s)
{
   return hk_shader_rodata_base_va(s) + hk_shader_rodata_offset(s);
}

static inline uint64_t
hk_shader_preamble_va(const struct hk_shader *s)
{
   return s->bo_size ? (s->bo->va->addr + s->preamble_bo_offset)
                     : (hk_shader_code_va(s) + s->b.info.preamble_offset);
}

static inline bool
hk_shader_constant_program(const struct hk_shader *s,
                           struct agx_ioto_constant_program *out)
{
   if (!s || !s->code_ptr || !s->bo || !s->bo->va || !s->b.info.preamble_size ||
       s->b.info.preamble_offset > s->code_size ||
       s->b.info.preamble_size > s->code_size - s->b.info.preamble_offset)
      return false;

   if (s->bo_size) {
      return hk_agx3_g17p_constant_program_from_binary(
         (const uint8_t *)s->code_ptr + s->b.info.preamble_offset,
         s->b.info.preamble_size, 0, s->b.info.preamble_size,
         hk_shader_preamble_va(s), s->b.info.preamble_size, out);
   }

   return hk_agx3_g17p_constant_program_from_binary(
      s->code_ptr, s->code_size, s->b.info.preamble_offset,
      s->b.info.preamble_size, hk_shader_code_va(s), s->b.info.binary_size,
      out);
}

static inline bool
hk_shader_uses_storage_images(const struct hk_shader *s)
{
   return s && (s->info.writes_images || s->info.reads_storage_images);
}

enum hk_vs_variant {
   /* Hardware vertex shader, when next stage is fragment */
   HK_VS_VARIANT_HW,

   /* Hardware compute shader, when next is geometry/tessellation */
   HK_VS_VARIANT_SW,

   HK_VS_VARIANTS,
};

enum hk_gs_variant {
   /* Hardware vertex shader used for rasterization */
   HK_GS_VARIANT_RAST,

   /* Main compute shader */
   HK_GS_VARIANT_MAIN,

   /* Count compute shader */
   HK_GS_VARIANT_COUNT,

   /* Pre-GS compute shader */
   HK_GS_VARIANT_PRE,

   /* Compute variant of HK_GS_VARIANT_RAST feeding chained conservative GS */
   HK_GS_VARIANT_RAST_SW,

   HK_GS_VARIANTS,
};

/* clang-format off */
static const char *hk_gs_variant_name[] = {
   [HK_GS_VARIANT_RAST] = "Rasterization",
   [HK_GS_VARIANT_MAIN] = "Main",
   [HK_GS_VARIANT_COUNT] = "Count",
   [HK_GS_VARIANT_PRE] = "Pre-GS",
   [HK_GS_VARIANT_RAST_SW] = "Rasterization (SW)",
};
/* clang-format on */

enum hk_mesh_variant {
   /* Main compute kernel writing vertex/primitive/index records */
   HK_MESH_VARIANT_MAIN,

   /* Hardware vertex shader rasterizing those records */
   HK_MESH_VARIANT_RAST,

   /* Native object predicate/count kernel; selected only when required. */
   HK_MESH_VARIANT_PREDICATED_OBJECT,

   /* Compute mesh variant feeding chained conservative overestimate GS. */
   HK_MESH_VARIANT_SW,

   HK_MESH_VARIANTS,
};

/* clang-format off */
static const char *hk_mesh_variant_name[] = {
   [HK_MESH_VARIANT_MAIN] = "Main",
   [HK_MESH_VARIANT_RAST] = "Passthrough object",
   [HK_MESH_VARIANT_PREDICATED_OBJECT] = "Predicated object",
   [HK_MESH_VARIANT_SW] = "Conservative SW",
};
/* clang-format on */

enum hk_task_variant {
   /* Native object shader (M5) or software compute task kernel (G17P/G18G). */
   HK_TASK_VARIANT_MAIN,

   /* M5 software compute task kernel, for a task shader that writes memory
    * (hk_mesh_info::m5_task_replay) and for conservative mesh rasterization. */
   HK_TASK_VARIANT_SW,

   HK_TASK_VARIANTS,
};

/* clang-format off */
static const char *hk_task_variant_name[] = {
   [HK_TASK_VARIANT_MAIN] = "Main",
   [HK_TASK_VARIANT_SW] = "Software",
};
/* clang-format on */

static inline unsigned
hk_num_variants(mesa_shader_stage stage)
{
   switch (stage) {
   case MESA_SHADER_VERTEX:
   case MESA_SHADER_TESS_EVAL:
      return HK_VS_VARIANTS;

   case MESA_SHADER_GEOMETRY:
      return HK_GS_VARIANTS;

   case MESA_SHADER_MESH:
      return HK_MESH_VARIANTS;

   case MESA_SHADER_TASK:
      return HK_TASK_VARIANTS;

   default:
      return 1;
   }
}

/*
 * A G17P hardware vertex program whose UVS layout does not start at component
 * zero with a four-component position group. The AGX3 packer admits a dense
 * terminal output run only from five outputs up, a floor every position-
 * writing shader clears through its four position components alone, so every
 * shape below needs the sparse component-addressed staging protocol instead.
 *
 * `info` is the hardware shader being compiled and `sw_stage` the API stage it
 * serves; `xfb_outputs` says whether the pipeline records transform feedback.
 */
static inline bool
hk_g17p_sparse_vertex_outputs(const struct shader_info *info,
                              mesa_shader_stage sw_stage, bool xfb_outputs)
{
   if (info->stage != MESA_SHADER_VERTEX)
      return false;

   return info->has_transform_feedback_varyings || xfb_outputs ||
          sw_stage == MESA_SHADER_GEOMETRY ||
          /* A raster-discard TES may write only point size, leaving the
           * four position components absent just like an XFB raster VS. */
          sw_stage == MESA_SHADER_TESS_EVAL ||
          info->next_stage == MESA_SHADER_GEOMETRY ||
          /* The hardware variant of a control-point vertex shader is never
           * bound -- the software variant runs in compute -- but it is still
           * compiled, and its UVS layout is as sparse as the geometry case
           * above. Without this the AGX3 packer refuses it at st_vary #4 and
           * takes every G17P tessellation pipeline with it. */
          info->next_stage == MESA_SHADER_TESS_CTRL ||
          /* A vertex shader may legally write no gl_Position at all. The
           * four-entry UVS position group stays reserved, so its user
           * varyings are a dense run based at AGX3_UVS_POSITION_ENTRIES --
           * the same shape as the XFB and geometry cases -- but there are
           * fewer than five of them, so the dense-run admission refuses the
           * store at st_vary #4. That is the whole
           * dEQP-VK.pipeline.*.no_position.basic.*.v0* family. */
          !(info->outputs_written & VARYING_BIT_POS);
}

/*
 * An hk_api shader maps 1:1 to a VkShader object. An hk_api_shader may contain
 * multiple hardware hk_shader's, built at shader compile time. This complexity
 * implements the legacy geometry pipeline and native sample-count variants.
 */
#include "hk_2d_stencil.h"
#include "hk_byte_stencil.h"
#include "hk_compute_opt.h"

struct hk_byte_stencil_variant {
   struct hk_byte_stencil_plan plan;
   struct hk_shader shader;
};

struct hk_2d_stencil_variant {
   struct hk_2d_stencil_plan plan;
   struct hk_shader shader;
   /* For a Sobel plan, the fused Sobel + Canny NMS kernel
    * (hk_nir_build_sobel_nms()) the queue may run in place of this Sobel
    * and the NMS after it. */
   struct hk_compute_pair_producer *sobel_nms;
};

struct hk_compute_opt_variant {
   struct hk_compute_opt_plan plan;
   struct hk_shader shader;
};

/* Heap-owned (never pAllocator-owned) indirection held by recorded command
 * buffer lazy-twin patch sites so a shader destroyed while an unsubmitted CB
 * is still alive never causes a use-after-free. */
struct hk_lazy_twin_ref {
   simple_mtx_t lock;
   struct hk_api_shader *shader;
   uint32_t refcnt;
};

static inline struct hk_lazy_twin_ref *
hk_lazy_twin_ref_create(struct hk_api_shader *shader)
{
   struct hk_lazy_twin_ref *ref = malloc(sizeof(*ref));
   if (!ref)
      return NULL;
   simple_mtx_init(&ref->lock, mtx_plain);
   ref->shader = shader;
   p_atomic_set(&ref->refcnt, 1);
   return ref;
}

static inline struct hk_lazy_twin_ref *
hk_lazy_twin_ref_ref(struct hk_lazy_twin_ref *ref)
{
   if (ref)
      p_atomic_inc(&ref->refcnt);
   return ref;
}

static inline void
hk_lazy_twin_ref_unref(struct hk_lazy_twin_ref *ref)
{
   if (ref && p_atomic_dec_zero(&ref->refcnt)) {
      simple_mtx_destroy(&ref->lock);
      free(ref);
   }
}

struct hk_api_shader {
   struct vk_shader vk;

   /* Non-NULL only for a fresh API wrapper borrowing immutable deserialized
    * code/data from the device's bounded binary cache. */
   struct hk_shader_binary_cache_entry *binary_cache_entry;

   /* Optional compile-time packed vec4 alternates and lazy compute-pair fusion
    * state for eligible AGX3/M5 compute shaders. */
   struct hk_compute_pair_info *compute_pair;
   struct hk_compute_pair_producer *compute_pair_producer;
   struct hk_shader *identity_copy4;
   struct hk_shader *im2col_vec4;
   struct hk_shader *depthwise_vec4;
   struct hk_shader *gemm_cmat16;
   struct hk_shader *gemm_cmat32;
   struct hk_shader *gemm_cmat64;
   struct hk_identity_copy4 identity_copy4_info;

   /* Is this an internal passthrough geometry shader? */
   bool is_passthrough;

   /* Is this an application 1:1 passthrough layer/viewport-routing geometry
    * shader whose outputs were folded directly into its linked vertex shader?
    * Binding it leaves gfx->shaders[MESA_SHADER_GEOMETRY] NULL so draws run
    * natively through the vertex/rasterizer path without compute pre-passes. */
   bool folded_passthrough_gs;

   /* Native sample-count variants: three slots on G17P, four on M5. */
   uint8_t g17p_sample_variants;

   /* Monotonic flag set whenever any published variant of this API shader
    * uses CPU-decoded combined samplers (agx3_combined_sampler_valid). */
   bool any_variant_combined_sampler;

   /* Nothing in the shader writes through a physical pointer. Proven from
    * original API NIR, before lowering descriptors to global addresses.
    * Missing evidence (including native imports) is unsafe. */
   bool cover_no_physical_writes;
   /* Nothing in the shader reads or writes through a physical pointer. Same
    * provenance and conservative false default as cover_no_physical_writes. */
   bool no_physical_access;

   /* Cached summary across all compiled variants of this API shader, set once
    * creation/deserialization finishes and updated monotonically if a late
    * sample-count variant is built. False on synthetic test structs so
    * hk_cmd_bind_graphics_shader() falls back to scanning variants. */
   bool variant_flags_valid;
   bool any_variant_writes_external_memory;
   bool any_variant_uses_storage_images;
   bool any_variant_buf_reads_unsafe;

   /* True when hk_cmd_bind_graphics_shader() has no slow-bind hooks to check
    * (no folded_passthrough_gs, tier0_origin, tier1_reopt, or lazy-emulation
    * *_source pointers). Defaults to false on zero-initialized test structs. */
   bool fast_bind_only;

   /* The one-sample binary compiles with the shader; the multisample ones
    * compile from this source on first use (hk_fs_build_sample_variant). */
   struct hk_fs_sample_source *sample_source;

   /* Non-NULL for a shader compiled without custom-border emulation because
    * the device had created no sampler that needs it: what its emulating
    * twin compiles from, and the twin once built (hk_border_twin). */
   struct hk_border_source *border_source;

   /* Compiled with a custom-border emulation that a device without a sampler
    * needing it would have left out (serialized; such a binary is refused
    * there, so a cache never hands it out unneeded). */
   bool border_emulating;

   /* Bitmask of descriptor sets (0..HK_MAX_SETS-1) from which this shader may
    * sample with a custom-border candidate op (valid whenever
    * border_source != NULL; serialized). Draws/dispatches only promote to
    * hk_border_twin() when a bound descriptor set in this mask carries an
    * active emulated border sampler. */
   uint16_t border_set_mask;

   /* Non-NULL for a Gen4/Gen4_HAL200 shader compiled without sampler min/max
    * emulation because the device had created no non-point MIN/MAX sampler yet:
    * what its emulating twin compiles from, and the twin once built
    * (hk_minmax_twin). */
   struct hk_border_source *minmax_source;

   /* Compiled with software sampler min/max lowering that a device without a
    * non-point MIN/MAX sampler would have left out (serialized; refused there). */
   bool minmax_emulating;

   /* Bitmask of descriptor sets (0..HK_MAX_SETS-1) from which this shader may
    * sample with a MIN/MAX candidate op (valid whenever minmax_source != NULL;
    * serialized). Draws/dispatches only promote to hk_minmax_twin() when a
    * bound descriptor set in this mask carries an emulated MIN/MAX sampler. */
   uint16_t minmax_set_mask;

   /* Non-NULL for a shader that still has at least one un-emulated candidate
    * (dim, type) class in min_lod_candidate_mask & ~min_lod_emulated_mask:
    * what its emulating twin compiles from, and the twin once built
    * (hk_min_lod_twin). */
   struct hk_border_source *min_lod_source;

   /* Bitmask of HK_MIN_LOD_CLASS_BIT(dim, type) classes present in this shader
    * when lazy minLod deferral applies (0 when no non-buffer clampable tex ops
    * exist or when eager lowering ran). */
   uint32_t min_lod_candidate_mask;

   /* Subset of min_lod_candidate_mask already lowered into this binary
    * (serialized; refused on a device whose min_lod_emulation_mask does not
    * contain every bit here). */
   uint32_t min_lod_emulated_mask;

   /* Equivalent to min_lod_emulated_mask != 0: compiled with scoped image-view
    * minLod emulation for at least one class. */
   bool min_lod_emulating;

   /* True when lazy border/minLod deferral stayed active despite a layout
    * permitting late sampled-descriptor updates (UPDATE_AFTER_BIND,
    * UPDATE_UNUSED_WHILE_PENDING, or non-push descriptor buffers). Draws and
    * dispatches record CB patch sites patched before submission if emulation
    * activates later. */
   bool late_desc_lazy_twin;
   /* Optional heap-owned ref indirection for late-descriptor lazy-twin patch
    * sites (and plain VS/FS partners of FS2CS lazy-twin sites). */
   struct hk_lazy_twin_ref *lazy_twin_ref;

   /* In-memory only: set on a freshly compiled emulation twin produced during
    * pipeline-cache deserialization so hk_CreateGraphicsPipelines() prelinks
    * its G17P/M5 inline-blend / vertex-prolog program on the pipeline-creation
    * thread. */
   uint32_t prelink_pending;

   /* Non-NULL for an M5 shader compiled without sparse-buffer guards because
    * no sparse-residency buffer had been created yet: what its guarded twin
    * compiles from, and the twin once built (hk_sparse_bda_twin). */
   struct hk_border_source *sparse_bda_source;

   /* Compiled with sparse-buffer guards that an M5 device without any
    * sparse-residency buffer would have left out (serialized; refused there so
    * a cache never hands out a guarded binary unneeded). */
   bool sparse_bda_guarded;

   /* In-memory only: set on a minLod twin cloned from a shader whose
    * sparse_bda_source was captured before image-view minLod lowering, so a
    * later sparse_bda twin applies minLod lowering too. */
   bool sparse_bda_deferred_min_lod;
   bool sparse_bda_deferred_minmax;

   /* Non-NULL for a Gen4-sampler shader compiled without software LOD-bias
    * lowering because no sampler with mipLodBias != 0.0f had been created yet:
    * what its biased twin compiles from, and the twin once built
    * (hk_lod_bias_twin). */
   struct hk_border_source *lod_bias_source;

   /* This shader's entry in hk_device::twin_prebuild, under its lock. */
   struct hk_twin_prebuild *twin_prebuild;

   /* Compiled with software LOD-bias lowering that a device without a
    * matching biased sampler would have left out (serialized; refused there
    * so a cache never hands out a biased binary unneeded). */
   bool lod_bias_emulating;

   /* Bitmask of HK_LOD_BIAS_EMU_* bits that trigger lazy promotion for this
    * shader (non-zero whenever lod_bias_source != NULL or lod_bias_emulating). */
   uint8_t lod_bias_trigger_mask;

   /* In-memory only: set on a lod_bias twin cloned from a shader whose
    * sparse_bda_source was captured before software LOD-bias lowering, so a
    * later sparse_bda twin applies LOD-bias lowering too. */
   bool sparse_bda_deferred_lod_bias;

   /* Non-NULL for an AGX3 shader compiled without the > 2^28-element raw-memory
    * texel-buffer fallback because no long texel buffer view that it can
    * access was described yet: what its long-texel twin compiles from, and the
    * twin once built (hk_long_texel_twin). */
   struct hk_border_source *long_texel_source;

   /* Compiled with the > 2^28-element texel-buffer raw-memory fallback that an
    * AGX3 device without a matching long texel buffer view would have left out
    * (serialized; refused there so a cache never hands out a long-texel binary
    * unneeded). */
   bool long_texel_lowered;

   /* Bitmask of HK_LONG_TEXEL_* bits that trigger lazy promotion for this
    * shader (non-zero whenever long_texel_source != NULL or
    * long_texel_lowered). Its twin has the fallback for every access.
    * HK_LONG_TEXEL_INTEGER triggers nothing. Without it, long_texel_source
    * alone does not set late_desc_lazy_twin. */
   uint8_t long_texel_trigger_mask;

   /* In-memory only: set on a long-texel twin cloned from a shader whose
    * sparse_bda_source was captured before long-texel lowering, so a later
    * sparse_bda twin applies long-texel lowering too. */
   bool sparse_bda_deferred_long_texel;

   /* Non-NULL for an M5 (!agx_chip_m5_layer_operand) layered storage-image
    * shader that still
    * has at least one unlowered store-window mode in
    * store_window_candidate_mask & ~store_window_emulated_mask: what its
    * store-window twin compiles from, and the twin once built
    * (hk_store_window_twin). */
   struct hk_border_source *store_window_source;

   /* Bitmask of HK_STORE_WINDOW_* modes applicable to this shader (0x3 if
    * it performs ordinary layered storage-image stores, 0x2 if it only
    * performs layered storage-image atomics, 0 otherwise or on chips with
    * native layer operands / non-M5). */
   uint8_t store_window_candidate_mask;

   /* Subset of store_window_candidate_mask already lowered into this binary
    * (serialized; refused on a device whose store_window does not justify
    * the lowered mode). */
   uint8_t store_window_emulated_mask;

   /* In-memory only: set on a store-window twin cloned from a shader whose
    * sparse_bda_source was captured before store-window lowering, so a later
    * sparse_bda twin applies store-window lowering too. */
   bool sparse_bda_deferred_store_window;

   /* Serialized compatibility with depthClipControl for position exporters.
    * True for a remapped shader or a pipeline fixed to zero-to-one. */
   bool clip_m1_1;

   /* The last vertex stage moves its positions as the root table says, so it
    * can draw with a viewport that the hardware cannot take. Serialized. */
   bool viewport_remap;

   /* G17P: non-NULL for a fragment shader compiled without its mesh shader
    * that reads per-primitive inputs, gl_PrimitiveID, gl_Layer or
    * gl_ViewportIndex. A mesh shader stores those in per-primitive records
    * whose layout it alone knows, so mesh draws use a twin compiled for that
    * layout from this source (same inputs as a border source); mesh_twins
    * holds the twins built so far, under mesh_source->lock.
    *
    * Also non-NULL for a G17P mesh shader or a geometry shader compiled
    * without its fragment shader. Its twin (hk_per_vertex_twin()) also
    * stores the values that a fragment shader's PerVertexKHR inputs read. */
   struct hk_border_source *mesh_source;
   struct hk_mesh_fs_twin *mesh_twins;

   /* That twin of a mesh or geometry shader, or its own minLod twin. */
   bool per_vertex_twin;

   /* Twin of a Gen1 mesh shader: the software variant of that shader, which
    * owns this one, or NULL (hk_sw_mesh_variant()). */
   const struct hk_shader *mesh_sw;

   /* Non-NULL for a fragment shader whose depth/stencil feedback loop is only
    * known at draw time: what its zs_self_dep twin compiles from. */
   struct hk_border_source *fbl_source;

   /* Non-NULL for a vertex/TES shader whose software variant for stippled
    * Bresenham lines is built lazily on first stippled draw (hk_sw_vs_twin). */
   struct hk_border_source *sw_vs_source;

   /* Non-NULL for a vertex/TES shader that can meet a viewport which the
    * hardware cannot take: what the twin that moves the positions for it
    * compiles from (hk_viewport_twin()). The twin also draws points if this
    * shader writes no size for them. It has no NIR of its own if sw_vs_source
    * has the same. */
   struct hk_border_source *viewport_source;

   /* Non-NULL for a compute shader matched as a separable 1D byte-image
    * stencil: holds the dispatch validation plan and compiled tiled variant. */
   struct hk_byte_stencil_variant *byte_stencil;

   /* Non-NULL for a compute shader matched as a 2D neighborhood / block
    * stencil: holds the dispatch validation plan and compiled tiled variant. */
   struct hk_2d_stencil_variant *stencil_2d;

   /* Non-NULL for a compute shader matched by hk_compute_opt: holds the
    * dispatch validation plan and compiled vectorized/tiled variant. */
   struct hk_compute_opt_variant *compute_opt;

   /* Non-NULL for a compute shader matched as a 3D tensor concat or
    * nearest-neighbor resample: holds zero-division vectorized alternate(s). */
   struct hk_shader *tensor_op_primary;
   struct hk_shader *tensor_op_secondary;
   struct hk_tensor_op_info tensor_op_info;

   /* Background Tier 1 re-optimization state for shaders initially compiled in
    * Tier 0 fast-compile mode. tier1_twin is published via __ATOMIC_RELEASE
    * once the optimized Tier 1 binary is ready; tier0_origin points back from
    * the Tier 1 twin to its owning Tier 0 shader so lazy emulation-twin
    * checks still fire if device state changes later.
    * tier1_source is what the twin is compiled from, until it is published. */
   struct hk_tier1_reopt *tier1_reopt;
   struct hk_tier1_source *tier1_source;
   struct hk_api_shader *tier1_twin;
   struct hk_api_shader *tier0_origin;
   bool is_tier0;
   bool has_tier1_cache_key;
   bool tier1_recover_deferred;
   cache_key tier1_cache_key;

   struct hk_shader variants[];
};

static inline void
hk_api_shader_update_fast_bind(struct hk_api_shader *obj)
{
   obj->fast_bind_only =
      !obj->folded_passthrough_gs &&
      !obj->tier0_origin &&
      !obj->tier1_reopt &&
      !obj->tier1_recover_deferred &&
      !obj->sparse_bda_source &&
      !obj->lod_bias_source &&
      !obj->long_texel_source &&
      !obj->store_window_source &&
      !obj->min_lod_source &&
      !obj->minmax_source &&
      !obj->border_source;
}

/* Return a heap-owned lazy-twin ref indirection for obj (or its tier0 owner),
 * creating one atomically on demand if obj was not itself a late-descriptor
 * lazy-twin shader (e.g. a plain VS paired with a late lazy-twin FS in FS2CS). */
static inline struct hk_lazy_twin_ref *
hk_api_shader_get_lazy_twin_ref(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;
   struct hk_api_shader *owner = obj->tier0_origin ? obj->tier0_origin : obj;
   struct hk_lazy_twin_ref *ref =
      __atomic_load_n(&owner->lazy_twin_ref, __ATOMIC_ACQUIRE);
   if (ref)
      return ref;
   struct hk_lazy_twin_ref *created = hk_lazy_twin_ref_create(owner);
   if (!created)
      return NULL;
   struct hk_lazy_twin_ref *expected = NULL;
   if (!__atomic_compare_exchange_n(&owner->lazy_twin_ref, &expected, created,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
      hk_lazy_twin_ref_unref(created);
      return expected;
   }
   return created;
}

/* Serialize NIR that a shader keeps in a blob of its own, compressing when
 * smaller. Caller owns *out_data (free()). */
bool hk_serialize_nested_nir(const nir_shader *nir, void **out_data,
                             size_t *out_size);

/* Deserialize NIR that a shader keeps in a blob of its own (from the shader
 * binary or the cache) to build from later. NULL unless the blob holds exactly
 * one shader of `stage` with an entrypoint. */
nir_shader *
hk_deserialize_nested_nir_with_options(
   void *mem_ctx, const void *data, size_t size, mesa_shader_stage stage,
   const nir_shader_compiler_options *options);

nir_shader *hk_deserialize_nested_nir(void *mem_ctx, const void *data,
                                      size_t size, mesa_shader_stage stage);

/* How much Tier 1 work may wait for the background workers. Past either limit
 * the application's thread compiles Tier 1 itself, which takes several times as
 * long as Tier 0, and seconds for the largest shaders. A program that creates
 * thousands of pipelines at once has to stay below both.
 *
 * A job holds compressed serialized NIR, typically 10 to 30 KiB. The bytes
 * bound the memory. The number of jobs only bounds the queues, which have room
 * for all of them, so adding a job never waits and never moves the others. */
#define HK_REOPT_MAX_PENDING_JOBS 16384u

static inline uint64_t
hk_reopt_max_pending_bytes(uint64_t sysmem_B)
{
   const uint64_t MiB = 1024 * 1024;
   return CLAMP(sysmem_B / 128, 32 * MiB, 192 * MiB);
}

static inline bool
hk_reopt_try_reserve(uint32_t *pending_jobs, uint64_t *pending_bytes,
                     size_t job_size, uint32_t max_jobs, uint64_t max_bytes)
{
   if (job_size > max_bytes)
      return false;

   uint32_t jobs = __atomic_load_n(pending_jobs, __ATOMIC_RELAXED);
   do {
      if (jobs >= max_jobs)
         return false;
   } while (!__atomic_compare_exchange_n(pending_jobs, &jobs, jobs + 1u, true,
                                         __ATOMIC_RELAXED, __ATOMIC_RELAXED));

   uint64_t bytes = __atomic_load_n(pending_bytes, __ATOMIC_RELAXED);
   do {
      if (bytes > max_bytes - job_size) {
         __atomic_fetch_sub(pending_jobs, 1u, __ATOMIC_RELAXED);
         return false;
      }
   } while (!__atomic_compare_exchange_n(pending_bytes, &bytes,
                                         bytes + job_size, true,
                                         __ATOMIC_RELAXED, __ATOMIC_RELAXED));

   return true;
}

static inline void
hk_reopt_release(uint32_t *pending_jobs, uint64_t *pending_bytes,
                 size_t job_size)
{
   __atomic_fetch_sub(pending_bytes, job_size, __ATOMIC_RELAXED);
   __atomic_fetch_sub(pending_jobs, 1u, __ATOMIC_RELAXED);
}

/* Hotness-prioritized Tier-1 re-optimization scheduling thresholds.
 * Direct compute dispatches and graphics shader binds contribute weight 4 so
 * a shader executed twice in recent frames reaches HOT (>= 8) while one-shot
 * initialization shaders stay WARM and never preempt. Speculative multi-kernel
 * single-kick ray-tracing template captures contribute weight 1 so active RT
 * pipelines reach HOT within a few trace calls without outranking direct
 * hot dispatches.
 */
#define HK_REOPT_USE_WEIGHT_DIRECT   4u
#define HK_REOPT_USE_WEIGHT_CAPTURE  1u
#define HK_REOPT_HOT_USES            8u
#define HK_REOPT_RECENT_WINDOW       262144u
#define HK_REOPT_MAX_PREEMPTS        4u
#define HK_REOPT_ACTIVE_RENDER_WINDOW_NS (UINT64_C(500) * 1000 * 1000)

enum hk_reopt_tier {
   /* Never executed yet: compile smallest NIR first (SJF) to avoid giant
    * startup shaders head-of-line blocking small ones. */
   HK_REOPT_TIER_COLD = 0,
   /* Executed once or a few times long ago (stale init/menu shader). */
   HK_REOPT_TIER_STALE_ONCE = 1,
   /* Recently executed once/few times, or stale multi-use shader. */
   HK_REOPT_TIER_WARM = 2,
   /* Actively repeating shader executed recently: highest priority, can
    * cooperatively preempt in-flight lower-tier compiles. */
   HK_REOPT_TIER_HOT = 3,
};

enum hk_reopt_work_flags {
   /* Compute or ray-tracing stage, or ray traversal inside the shader. */
   HK_REOPT_WORK_COMPUTE_OR_RT = 1u << 0,
   /* Fragment stage (pixel-rate heavy). */
   HK_REOPT_WORK_FRAGMENT      = 1u << 1,
   /* Tier-0 shader contains at least one loop. */
   HK_REOPT_WORK_HAS_LOOPS     = 1u << 2,
   /* Tier-0 shader spilled registers or used scratch memory. */
   HK_REOPT_WORK_SPILLS        = 1u << 3,
};

struct hk_reopt_prio_key {
   uint32_t use_count;
   uint32_t last_use_epoch;
   size_t nir_size;
   uint64_t seq;
   uint8_t work_flags;
};

static inline uint32_t
hk_reopt_use_age(uint32_t cur_epoch, uint32_t last_use_epoch)
{
   const int32_t delta = (int32_t)(cur_epoch - last_use_epoch);
   return delta > 0 ? (uint32_t)delta : 0u;
}

static inline enum hk_reopt_tier
hk_reopt_tier_for(const struct hk_reopt_prio_key *k, uint32_t cur_epoch)
{
   if (k->use_count == 0)
      return HK_REOPT_TIER_COLD;

   const bool recent =
      hk_reopt_use_age(cur_epoch, k->last_use_epoch) <= HK_REOPT_RECENT_WINDOW;
   if (k->use_count >= HK_REOPT_HOT_USES)
      return recent ? HK_REOPT_TIER_HOT : HK_REOPT_TIER_WARM;
   return recent ? HK_REOPT_TIER_WARM : HK_REOPT_TIER_STALE_ONCE;
}

static inline uint64_t
hk_reopt_work_weight(const struct hk_reopt_prio_key *k)
{
   /* Approximate per-invocation GPU work and Tier-0 -> Tier-1 speedup
    * headroom. Large active compute/RT/fragment shaders with loops or Tier-0
    * spills dominate frame time and benefit most from Tier-1 re-optimization,
    * so prioritize heavy work rather than penalizing large NIRs by dividing
    * by nir_size. Clamped to <= 163840 (< 2^18) so use_count * weight fits
    * safely in uint64_t (32-bit * 18-bit <= 50 bits). */
   const uint64_t size_kib =
      CLAMP((uint64_t)(k->nir_size >> 10), 8ull, 16384ull);
   uint64_t mult = 1u;
   if (k->work_flags & HK_REOPT_WORK_COMPUTE_OR_RT)
      mult += 3u;
   else if (k->work_flags & HK_REOPT_WORK_FRAGMENT)
      mult += 1u;
   if (k->work_flags & HK_REOPT_WORK_HAS_LOOPS)
      mult += 2u;
   if (k->work_flags & HK_REOPT_WORK_SPILLS)
      mult += 4u;
   return size_kib * mult;
}

/* Return true when candidate `a` should be compiled before `b`. */
static inline bool
hk_reopt_outranks(const struct hk_reopt_prio_key *a,
                  const struct hk_reopt_prio_key *b, uint32_t cur_epoch)
{
   const enum hk_reopt_tier ta = hk_reopt_tier_for(a, cur_epoch);
   const enum hk_reopt_tier tb = hk_reopt_tier_for(b, cur_epoch);
   if (ta != tb)
      return ta > tb;

   if (ta == HK_REOPT_TIER_WARM) {
      const bool ra = hk_reopt_use_age(cur_epoch, a->last_use_epoch) <=
                      HK_REOPT_RECENT_WINDOW;
      const bool rb = hk_reopt_use_age(cur_epoch, b->last_use_epoch) <=
                      HK_REOPT_RECENT_WINDOW;
      if (ra != rb)
         return ra;
   }

   if (ta >= HK_REOPT_TIER_WARM) {
      /* Prioritize hot heavy shaders by total expected work (use_count *
       * work_weight) so large compute/RT/loop/spilling shaders upgrade ahead
       * of tiny low-impact shaders instead of starving at the tail. */
      const uint64_t wa = hk_reopt_work_weight(a);
      const uint64_t wb = hk_reopt_work_weight(b);
      const uint64_t sa = (uint64_t)a->use_count * wa;
      const uint64_t sb = (uint64_t)b->use_count * wb;
      if (sa != sb)
         return sa > sb;
      if (wa != wb)
         return wa > wb;
      if (a->nir_size != b->nir_size)
         return a->nir_size > b->nir_size;
      return a->seq < b->seq;
   }

   if (a->nir_size != b->nir_size)
      return a->nir_size < b->nir_size;

   return a->seq < b->seq;
}

void hk_tier1_reopt_note_use(struct hk_device *dev,
                             struct hk_tier1_reopt *reopt, uint32_t weight);
void hk_tier1_reopt_note_shader_use(struct hk_device *dev,
                                    struct hk_api_shader *obj,
                                    uint32_t weight);
void hk_device_reopt_note_submit(struct hk_device *dev);
void hk_device_reopt_drain_pending(struct hk_device *dev);

/* The custom-border-emulating twin of a shader with a border source, built
 * on first use. Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_border_twin(struct hk_device *dev,
                                     struct hk_api_shader *obj);

/* The sampler min/max-emulating twin of a Gen4/Gen4_HAL200 shader with a
 * minmax source, built on first use. Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_minmax_twin(struct hk_device *dev,
                                     struct hk_api_shader *obj);

static inline bool
hk_api_shader_needs_min_lod_twin_for_mask(const struct hk_api_shader *obj,
                                          uint32_t dev_min_lod_mask)
{
   if (!obj || !obj->min_lod_source)
      return false;
   const uint32_t unemulated =
      obj->min_lod_candidate_mask & ~obj->min_lod_emulated_mask;
   return (dev_min_lod_mask & unemulated) != 0;
}

#define hk_physical_device_min_lod_mask_relaxed(pdev) \
   (__atomic_load_n(&(pdev)->min_lod_emulation_mask, __ATOMIC_RELAXED))

#define hk_api_shader_needs_min_lod_twin(pdev, obj) \
   hk_api_shader_needs_min_lod_twin_for_mask(       \
      (obj), hk_physical_device_min_lod_mask(pdev))

#define hk_api_shader_needs_min_lod_twin_relaxed(pdev, obj) \
   hk_api_shader_needs_min_lod_twin_for_mask(               \
      (obj), hk_physical_device_min_lod_mask_relaxed(pdev))

static inline bool
hk_api_shader_needs_lod_bias_twin_for_mask(const struct hk_api_shader *obj,
                                           uint8_t dev_lod_bias_mask)
{
   return obj && obj->lod_bias_source != NULL &&
          (dev_lod_bias_mask & obj->lod_bias_trigger_mask) != 0;
}

#define hk_physical_device_lod_bias_mask(pdev) \
   ((uint8_t)p_atomic_read(&(pdev)->lod_bias_emulation))

#define hk_physical_device_lod_bias_mask_relaxed(pdev) \
   ((uint8_t)p_atomic_read_relaxed(&(pdev)->lod_bias_emulation))

#define hk_api_shader_needs_lod_bias_twin(pdev, obj) \
   hk_api_shader_needs_lod_bias_twin_for_mask(       \
      (obj), hk_physical_device_lod_bias_mask(pdev))

#define hk_api_shader_needs_lod_bias_twin_relaxed(pdev, obj) \
   hk_api_shader_needs_lod_bias_twin_for_mask(               \
      (obj), hk_physical_device_lod_bias_mask_relaxed(pdev))

static inline bool
hk_api_shader_needs_long_texel_twin_for_mask(const struct hk_api_shader *obj,
                                             uint8_t dev_long_texel_mask)
{
   return obj && obj->long_texel_source != NULL &&
          (dev_long_texel_mask & obj->long_texel_trigger_mask) != 0;
}

#define hk_physical_device_long_texel_mask(pdev) \
   ((uint8_t)p_atomic_read(&(pdev)->long_texel_buffer))

#define hk_physical_device_long_texel_mask_relaxed(pdev) \
   ((uint8_t)p_atomic_read_relaxed(&(pdev)->long_texel_buffer))

#define hk_api_shader_needs_long_texel_twin(pdev, obj) \
   hk_api_shader_needs_long_texel_twin_for_mask(       \
      (obj), hk_physical_device_long_texel_mask(pdev))

#define hk_api_shader_needs_long_texel_twin_relaxed(pdev, obj) \
   hk_api_shader_needs_long_texel_twin_for_mask(               \
      (obj), hk_physical_device_long_texel_mask_relaxed(pdev))

static inline uint8_t
hk_store_window_effective_mask(uint8_t dev_mask)
{
   return (dev_mask & HK_STORE_WINDOW_TILED) ? HK_STORE_WINDOW_MASK
                                                : dev_mask;
}

static inline uint8_t
hk_store_window_target_mask(uint8_t dev_mask, uint8_t cand_mask)
{
   return cand_mask & hk_store_window_effective_mask(dev_mask);
}

static inline uint8_t
hk_api_shader_store_window_unemulated_mask(const struct hk_api_shader *obj)
{
   return (obj && obj->store_window_source)
             ? (obj->store_window_candidate_mask &
                ~obj->store_window_emulated_mask)
             : 0;
}

static inline bool
hk_api_shader_needs_store_window_twin_for_mask(
   const struct hk_api_shader *obj, uint8_t dev_mask)
{
   if (!obj || !obj->store_window_source)
      return false;
   const uint8_t target =
      hk_store_window_target_mask(dev_mask,
                                     obj->store_window_candidate_mask);
   return (target & ~obj->store_window_emulated_mask) != 0;
}

#define hk_physical_device_store_window_mask(pdev) \
   ((uint8_t)p_atomic_read(&(pdev)->store_window))

#define hk_physical_device_store_window_mask_relaxed(pdev) \
   ((uint8_t)p_atomic_read_relaxed(&(pdev)->store_window))

#define hk_api_shader_needs_store_window_twin(pdev, obj) \
   hk_api_shader_needs_store_window_twin_for_mask(       \
      (obj), hk_physical_device_store_window_mask(pdev))

#define hk_api_shader_needs_store_window_twin_relaxed(pdev, obj) \
   hk_api_shader_needs_store_window_twin_for_mask(               \
      (obj), hk_physical_device_store_window_mask_relaxed(pdev))

/* The image-view-minLod-emulating twin of a shader with a min_lod source,
 * built on first use (and refreshed if new active classes appear).
 * Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_min_lod_twin(struct hk_device *dev,
                                      struct hk_api_shader *obj);

/* Whether late-descriptor layouts may still compile lazy border/minLod twins
 * and patch already-recorded command buffers on activation. */
bool hk_late_desc_lazy_twins_enabled(const struct hk_device *dev,
                                     mesa_shader_stage stage,
                                     uint32_t next_stage_mask);

/* Resolve the currently required border / minLod / sparse-BDA twin for `obj`
 * (or the full border + all-candidate-minLod twin when `force_full` is true).
 * Returns `obj` if no promotion is needed, or NULL on OOM. */
struct hk_api_shader *hk_resolve_emulation_twin_ex(struct hk_device *dev,
                                                   struct hk_api_shader *obj,
                                                   bool force_full,
                                                   bool need_border,
                                                   bool need_minmax);
struct hk_api_shader *hk_resolve_emulation_twin(struct hk_device *dev,
                                                struct hk_api_shader *obj,
                                                bool force_full);

/* The sparse-buffer-guarded twin of an M5 shader with a sparse_bda source,
 * built on first use once a sparse-residency buffer exists. Thread-safe; NULL
 * if it cannot be built. */
struct hk_api_shader *hk_sparse_bda_twin(struct hk_device *dev,
                                         struct hk_api_shader *obj);

/* The software-LOD-bias-emulating twin of a Gen4-sampler shader with a
 * lod_bias source, built on first use once a non-zero mipLodBias sampler
 * exists. Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_lod_bias_twin(struct hk_device *dev,
                                       struct hk_api_shader *obj);

/* Build the LOD-bias twin that binding or dispatching a shader would build
 * while recording. False if a twin it needs cannot be built. */
bool hk_build_lod_bias_twin(struct hk_device *dev, struct hk_api_shader *obj);

/* Compiling LOD-bias twins on the recording thread stalls frame delivery when a
 * biased sampler arrives after shaders have already been created (both large
 * ray-tracing/compute kernels and graphics fragment/vertex shaders). Once a
 * biased sampler exists, prebuild twins for live shaders above this code-size
 * threshold on dev->rt_compile_queue. Recording waits only for a twin whose
 * build is running and builds one that has not started itself. */
#define HK_TWIN_PREBUILD_MIN_CODE_B (2u * 1024u)

void hk_twin_prebuild_init(struct hk_device *dev);
void hk_twin_prebuild_finish(struct hk_device *dev);
/* Call after setting a bit of hk_physical_device::lod_bias_emulation. */
void hk_twin_prebuild_start(struct hk_device *dev);

/* The long-texel-buffer twin of an AGX3 shader with a long_texel source,
 * built on first use once a > 2^28-element texel buffer view that the shader
 * can access is described.
 * Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_long_texel_twin(struct hk_device *dev,
                                         struct hk_api_shader *obj);

/* The M5 store-window twin of an M5 (!agx_chip_m5_layer_operand) layered
 * storage-image shader with a
 * store_window source, built on first use and escalated from 2D-only to
 * full tiled-window lowering if a >HK_M5_STORE_MAX_SLICES view arrives later.
 * Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_store_window_twin(struct hk_device *dev,
                                              struct hk_api_shader *obj);

/* The twin of a fragment shader with a feedback-loop source, compiled for a
 * depth/stencil feedback loop and built on first use. Thread-safe; NULL if it
 * cannot be built. */
struct hk_api_shader *hk_fbl_twin(struct hk_device *dev,
                                  struct hk_api_shader *obj);

/* The twin of a fragment shader with a mesh source that reads per-primitive
 * inputs from the records of this G17P mesh variant, built on first use.
 * Thread-safe; *out is NULL if it cannot be built. */
VkResult hk_mesh_fs_twin(struct hk_device *dev, struct hk_api_shader *obj,
                         const struct hk_shader *mesh,
                         struct hk_api_shader **out);

/* The twin of a G17P mesh shader or a geometry shader with a mesh source that
 * also stores the values PerVertexKHR fragment inputs read, built on first
 * use. Thread-safe; NULL if it cannot be built. */
struct hk_api_shader *hk_per_vertex_twin(struct hk_device *dev,
                                         struct hk_api_shader *obj);

/* Make the `samples` variant of a dynamic-sample-count G17P fragment shader
 * available to hk_fs_variant(). Thread-safe; a no-op for other shaders. */
VkResult hk_fs_build_sample_variant(struct hk_device *dev,
                                    struct hk_api_shader *obj,
                                    unsigned samples);

/* Lazily compile (or load from disk cache) the first-provoking-fan form of
 * fragment main `main` when info.fs.needs_first_fan_variant is set.
 * Thread-safe; a no-op if not needed or already published. */
VkResult hk_fs_build_first_fan_variant(struct hk_device *dev,
                                       struct hk_shader *main);

/* Whether variant `idx` of a fragment shader has been completely published
 * and is safe to read locklessly (acquire-loads sample_source->ready_mask
 * when lazy sample variants are present). */
bool hk_fs_sample_variant_ready(const struct hk_api_shader *obj, unsigned idx);

void hk_shader_binary_cache_finish(struct hk_device *dev);
static inline bool
hk_shader_has_link_ht(const struct hk_shader *shader)
{
   return shader->linked.ht != NULL || shader->linked.lazy_ht;
}

bool hk_shader_ensure_link_ht_locked(struct hk_shader *shader);

struct hk_shader_binary_cache_entry *hk_shader_binary_cache_lookup(
   struct hk_device *dev, const void *binary, size_t binary_size,
   uint64_t binary_hash, uint32_t binary_version);
struct hk_shader_binary_cache_entry *hk_shader_binary_cache_insert(
   struct hk_device *dev, const void *binary, size_t binary_size,
   uint64_t binary_hash, uint32_t binary_version,
   struct hk_api_shader *template_obj);
void hk_shader_binary_cache_entry_unref(
   struct hk_device *dev, struct hk_shader_binary_cache_entry *entry);
bool hk_shader_reads_external_memory(nir_shader *nir);
bool hk_shader_reads_ubo(nir_shader *nir);
bool hk_shader_reads_global_memory(nir_shader *nir);

static inline unsigned
hk_api_num_variants(const struct hk_api_shader *obj)
{
   return obj->g17p_sample_variants ? obj->g17p_sample_variants
                                    : hk_num_variants(obj->vk.stage);
}

static inline size_t
hk_api_shader_size(mesa_shader_stage stage, unsigned samples)
{
   unsigned count = samples ? samples : hk_num_variants(stage);
   return sizeof(struct hk_api_shader) + count * sizeof(struct hk_shader);
}

#define hk_foreach_variant(api_shader, var)                                    \
   for (struct hk_shader *var = api_shader->variants;                          \
        var < api_shader->variants + hk_api_num_variants(api_shader);          \
        ++var)

static const char *
hk_variant_name(struct hk_api_shader *obj, struct hk_shader *variant)
{
   unsigned i = variant - obj->variants;
   assert(i < hk_api_num_variants(obj));

   if (obj->g17p_sample_variants) {
      static const char *names[] = {"1 sample", "2 samples", "4 samples", "8 samples"};
      return names[i];
   } else if (hk_api_num_variants(obj) == 1) {
      return NULL;
   } else if (obj->vk.stage == MESA_SHADER_GEOMETRY) {
      assert(i < ARRAY_SIZE(hk_gs_variant_name));
      return hk_gs_variant_name[i];
   } else if (obj->vk.stage == MESA_SHADER_MESH) {
      assert(i < ARRAY_SIZE(hk_mesh_variant_name));
      return hk_mesh_variant_name[i];
   } else if (obj->vk.stage == MESA_SHADER_TASK) {
      assert(i < ARRAY_SIZE(hk_task_variant_name));
      return hk_task_variant_name[i];
   } else {
      assert(i < 2);
      return i == HK_VS_VARIANT_SW ? "Software" : "Hardware";
   }
}

static struct hk_shader *
hk_only_variant(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;

   assert(hk_api_num_variants(obj) == 1);
   return &obj->variants[0];
}

static struct hk_shader *
hk_any_variant(struct hk_api_shader *obj)
{
   if (!obj)
      return NULL;

   return &obj->variants[0];
}

/* Link a complete pipeline's fragment shader for the state the pipeline
 * fixes, so its first draw finds the linked program. */
void hk_prelink_pipeline_fragment(struct hk_device *dev,
                                  const struct hk_shader *hw_vs,
                                  struct hk_api_shader *fs,
                                  const struct vk_graphics_pipeline_state *state);
void hk_prelink_object_fragment(struct hk_device *dev,
                                struct hk_api_shader *fs);
void hk_prelink_vertex(struct hk_device *dev, struct hk_api_shader *vs,
                       const struct hk_api_shader *fs,
                       const struct vk_graphics_pipeline_state *state,
                       bool hw_program, bool sw_program);

static inline struct hk_shader *
hk_fs_variant(struct hk_api_shader *obj, unsigned samples)
{
   if (!obj)
      return NULL;

   assert(obj->vk.stage == MESA_SHADER_FRAGMENT);
   if (obj->g17p_sample_variants)
      assert(samples == 0 || samples == 1 || samples == 2 || samples == 4 ||
             (samples == 8 && obj->g17p_sample_variants == 4));
   if (!obj->g17p_sample_variants)
      return hk_only_variant(obj);

   return &obj->variants[samples > 1 ? util_logbase2(samples) : 0];
}

static struct hk_shader *
hk_main_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_MAIN];
}

static struct hk_shader *
hk_count_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_COUNT];
}

static struct hk_shader *
hk_pre_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_PRE];
}

static struct hk_shader *
hk_rast_sw_gs_variant(struct hk_api_shader *obj)
{
   return &obj->variants[HK_GS_VARIANT_RAST_SW];
}

static struct hk_shader *
hk_main_mesh_variant(struct hk_api_shader *obj)
{
   assert(obj->vk.stage == MESA_SHADER_MESH);
   return &obj->variants[HK_MESH_VARIANT_MAIN];
}

/* Whether draws and dispatches with the shader have to record patch sites
 * (struct hk_lazy_twin_site). */
static inline bool
hk_api_shader_is_late_lazy(const struct hk_api_shader *api)
{
   return api && api->late_desc_lazy_twin &&
          (api->border_source || api->minmax_source || api->min_lod_source ||
           api->lod_bias_source || api->long_texel_source ||
           api->store_window_source);
}

static struct hk_shader *
hk_sw_mesh_variant(struct hk_api_shader *obj)
{
   assert(obj->vk.stage == MESA_SHADER_MESH);
   return obj->mesh_sw ? (struct hk_shader *)obj->mesh_sw
                       : &obj->variants[HK_MESH_VARIANT_SW];
}

static struct hk_shader *
hk_sw_task_variant(struct hk_api_shader *obj)
{
   assert(obj->vk.stage == MESA_SHADER_TASK);
   return obj->variants[HK_TASK_VARIANT_SW].compiled
             ? &obj->variants[HK_TASK_VARIANT_SW]
             : &obj->variants[HK_TASK_VARIANT_MAIN];
}

#define HK_MAX_LINKED_USC_SIZE                                                 \
   (AGX_USC_PRESHADER_LENGTH + AGX_USC_FRAGMENT_PROPERTIES_LENGTH +            \
    AGX_USC_REGISTERS_LENGTH + AGX_USC_SHADER_LENGTH + AGX_USC_SHARED_LENGTH + \
    AGX_USC_SAMPLER_LENGTH + (AGX_USC_UNIFORM_LENGTH * 9))

#include "hk_host_unif.h"

struct hk_linked_shader {
   struct agx_linked_shader b;

   /* The inline-blend program queued to replace this variant
    * (hk_fs_mono_queue_compile()), or NULL. */
   struct hk_fs_mono_job *mono_job;

   /* Linked at pipeline creation without its inline-blend program: the first
    * draw that uses this variant queues the compile. Under linked.lock. */
   bool mono_on_draw;

   /* A specialized fragment executable may own a different constant program
    * and uniform layout. Its launch source lives as long as this executable. */
   struct hk_shader *variant_source;

   /* Immutable G17P compute-program templates keyed by uniform-range shape.
    * Entries are published lock-free while command buffers record in
    * parallel and are released with this linked executable. */
   void *g17p_compute_templates;

   /* M5 compute loaders retain their exact native load schedule. */
   void *m5_compute_templates;

   /* G17P stage programs of this executable, one per uniform-range layout,
    * patched with each draw's range addresses (struct hk_ioto_gfx_loader). */
   void *g17p_gfx_loaders;

   /* Inline-immediate vertex Ioto programs for push-only vertex shaders
    * (struct hk_ioto_inline_push_loader), published lock-free. */
   void *g17p_inline_push_loaders;

   /* True if the VS prolog uses software indexing, either for geom/tess or
    * adjacency primitives.
    */
   bool sw_indexing;

   /* True when sw_indexing is set purely because the topology carries
    * adjacency, i.e. the bound program is still the hardware vertex shader
    * and only fetches its own indices. The geometry/tessellation case, where
    * the software vertex shader runs as a compute kernel, is a different
    * shape and keeps sw_indexing with this clear. */
   bool sw_indexing_hw_vs;

   /* Absolute uniform-half base selected by the fragment epilog key for its
    * dynamic blend constants. Zero means the standard half4 ABI. */
   uint16_t g17p_blend_constant_base;
   uint16_t g17p_emrt_heap_base;

   /* The fragment prolog or epilog loads from the descriptor root even when the
    * application fragment shader does not (hk_fs_key_uses_root()). */
   bool g17p_prolog_uses_root;

   /* The fragment program loads dynamic blend constants directly from
    * draw.blend_constant via the root pointer instead of an Ioto uniform
    * range, so launch range builders must omit HK_IOTO_RANGE_SOURCE_BLEND_CONST
    * and never bypass root upload for blend-constant updates. */
   bool g17p_blend_const_from_root;

   /* The fragment program is an inline-blend program on the API shader's
    * layout that reads uniforms the API shader's compile does not record as
    * read (hk_g17p_inline_blend_reads_recorded()), so the API shader's
    * root-uniform usage does not describe it. */
   bool g17p_unrecorded_reads;

   /* Linked fragment executable reads color input attachments directly from
    * on-chip tile memory instead of texture descriptors. */
   bool uses_local_read_tile;

   /* Linked fragment executable is translucent solely because it writes a
    * proper non-empty subset of the bound colour attachments without reading
    * the tilebuffer, blending, logic ops, partial channel/sample masks, or
    * spilling. Eligible for per-stream opaque/punch-through HSR promotion. */
   bool partial_mrt_opaque_eligible;
   bool m5_cf_general_varyings_ok;
   uint8_t partial_mrt_written_mask;

   /* See struct hk_host_unif_prog; n_out == 0 when unused. */
   struct hk_host_unif_prog host_unif;

   /* An inline-blend fragment program that forms its own constant program
    * (hk_g17p_inline_epilog_part()) has its own uniform layout: this shader
    * describes it, and the draw takes the program's launch (uniform ranges,
    * constant program, scratch) from it instead of the API shader. Owned by
    * this linked shader; NULL when the API shader's layout applies. */
   struct hk_shader *g17p_layout;

   /* Non-owning source override (e.g. dev->null_fs variant when a draw's
    * fragment stage is elided to a pure no-op). Lifetime is tied to the
    * device, so hk_destroy_linked_shader() does not free it. */
   struct hk_shader *borrowed_source;

   /* Distinct from hk_shader::counts due to addition of cf_binding_count, which
    * is delayed since it depends on cull distance.
    */
   struct agx_fragment_shader_word_0_packed fs_counts;

   /* Baked USC words to bind this linked shader */
   struct {
      uint8_t data[HK_MAX_LINKED_USC_SIZE];
      size_t size;
   } usc;

   /* Colour attachments written by a fast-linked fragment program
    * (hk_fs_color_written()), cached once at link time. */
   uint8_t fs_color_written;

   /* Cached 32-bit hash of fast_key (identical to shader->linked.ht's hash),
    * initialized before publishing into shader->linked.fast[]. */
   uint32_t fast_key_hash;

   /* Immutable fast-link key for lock-free lookups on shader->linked.
    * Initialized before publishing into shader->linked.fast[]. */
   union {
      struct hk_fast_link_key_vs vs;
      struct hk_fast_link_key_fs fs;
   } fast_key;
};

static inline size_t
hk_fast_link_key_size(mesa_shader_stage stage)
{
   if (stage == MESA_SHADER_VERTEX)
      return sizeof(struct hk_fast_link_key_vs);
   assert(stage == MESA_SHADER_FRAGMENT);
   return sizeof(struct hk_fast_link_key_fs);
}

static inline uint32_t
hk_shader_fast_link_key_hash(const void *key, size_t key_size)
{
   return _mesa_hash_data(key, key_size);
}

static inline struct hk_linked_shader *
hk_shader_fast_link_lookup_lockfree_hashed(const struct hk_shader *shader,
                                           const void *key, size_t key_size,
                                           uint32_t *hash_out,
                                           bool *hash_valid_out)
{
   if (hash_valid_out)
      *hash_valid_out = false;

   const uint8_t count =
      __atomic_load_n(&shader->linked.fast_count, __ATOMIC_ACQUIRE);
   if (!count)
      return NULL;

   /* Fast path for slot 0: avoids computing a full-key hash for single-variant
    * shaders and dominant variants. */
   /* Slots are only appended to or replaced by a program for the same key
    * (hk_shader_fast_link_replace_locked()), both with release stores. */
   struct hk_linked_shader *cand0 =
      __atomic_load_n(&shader->linked.fast[0], __ATOMIC_ACQUIRE);
   if (memcmp(&cand0->fast_key, key, key_size) == 0)
      return cand0;

   if (count == 1)
      return NULL;

   const uint32_t key_hash = hk_shader_fast_link_key_hash(key, key_size);
   if (hash_out && hash_valid_out) {
      *hash_out = key_hash;
      *hash_valid_out = true;
   }

   for (unsigned i = 1; i < count; ++i) {
      if (shader->linked.fast_hash[i] != key_hash)
         continue;
      struct hk_linked_shader *cand =
         __atomic_load_n(&shader->linked.fast[i], __ATOMIC_ACQUIRE);
      if (memcmp(&cand->fast_key, key, key_size) == 0)
         return cand;
   }
   return NULL;
}

static inline struct hk_linked_shader *
hk_shader_fast_link_lookup_lockfree(const struct hk_shader *shader,
                                    const void *key, size_t key_size)
{
   return hk_shader_fast_link_lookup_lockfree_hashed(shader, key, key_size,
                                                     NULL, NULL);
}

static inline void
hk_shader_fast_link_promote_locked(struct hk_shader *shader,
                                   struct hk_linked_shader *linked)
{
   simple_mtx_assert_locked(&shader->linked.lock);
   const uint8_t count = shader->linked.fast_count;
   if (count >= HK_SHADER_FAST_LINK_SLOTS)
      return;
   for (unsigned i = 0; i < count; ++i) {
      if (shader->linked.fast[i] == linked)
         return;
   }
   shader->linked.fast_hash[count] = linked->fast_key_hash;
   shader->linked.fast[count] = linked;
   /* Release-store fast_count LAST so lock-free readers acquire-loading
    * fast_count observe fast_hash[0..count], fast[0..count], and each
    * linked->fast_key on weakly ordered architectures (ARM64). */
   __atomic_store_n(&shader->linked.fast_count, (uint8_t)(count + 1),
                    __ATOMIC_RELEASE);
}

/* Returns false if the table could not take the variant (out of memory). */
static inline bool
hk_shader_fast_link_publish_locked_hashed(struct hk_shader *shader,
                                          struct hk_linked_shader *linked,
                                          const void *key, size_t key_size,
                                          uint32_t key_hash, bool promote_fast)
{
   simple_mtx_assert_locked(&shader->linked.lock);
   memcpy(&linked->fast_key, key, key_size);
   linked->fast_key_hash = key_hash;
   if (!_mesa_hash_table_insert_pre_hashed(shader->linked.ht, key_hash,
                                           &linked->fast_key, linked))
      return false;
   if (promote_fast)
      hk_shader_fast_link_promote_locked(shader, linked);
   return true;
}

/* Replace the published variant old with linked, a program for the same key.
 * Lock-free readers see either one; old stays valid for the command buffers
 * that recorded it. */
static inline void
hk_shader_fast_link_replace_locked(struct hk_shader *shader,
                                   struct hk_linked_shader *old,
                                   struct hk_linked_shader *linked)
{
   simple_mtx_assert_locked(&shader->linked.lock);
   memcpy(&linked->fast_key, &old->fast_key, sizeof(old->fast_key));
   linked->fast_key_hash = old->fast_key_hash;

   struct hash_entry *ent = _mesa_hash_table_search_pre_hashed(
      shader->linked.ht, old->fast_key_hash, &old->fast_key);
   assert(ent && ent->data == old);
   ent->key = &linked->fast_key;
   ent->data = linked;

   for (unsigned i = 0; i < shader->linked.fast_count; ++i) {
      if (shader->linked.fast[i] == old)
         __atomic_store_n(&shader->linked.fast[i], linked, __ATOMIC_RELEASE);
   }
   util_dynarray_append(&shader->linked.retired, old);
}

static inline void
hk_shader_fast_link_publish_locked(struct hk_shader *shader,
                                   struct hk_linked_shader *linked,
                                   const void *key, size_t key_size,
                                   bool promote_fast)
{
   const uint32_t key_hash = hk_shader_fast_link_key_hash(key, key_size);
   hk_shader_fast_link_publish_locked_hashed(shader, linked, key, key_size,
                                             key_hash, promote_fast);
}

struct hk_linked_shader *hk_get_fast_linked(struct hk_device *dev,
                                            struct hk_shader *shader,
                                            void *key);

/* Wait for, or drop, the inline-blend compiles queued for the shader's
 * variants. Before the shader is destroyed. */
void hk_fs_mono_drain(struct hk_device *dev, struct hk_shader *shader);

/* Executable resource requirements may differ from the API shader's after
 * specialization. Use this for both loader and surrounding launch records. */
static inline struct hk_shader *
hk_linked_shader_source(struct hk_shader *source,
                        const struct hk_linked_shader *linked)
{
   if (linked && linked->borrowed_source)
      return linked->borrowed_source;
   if (linked && linked->variant_source)
      return linked->variant_source;
   if (linked && linked->g17p_layout)
      return linked->g17p_layout;
   return source;
}

/* `main_part`, when non-NULL, replaces main->b as the linked main part
 * (the inline-blend monolithic fragment program); main still supplies the
 * API shader's uniform and resource layout. */
struct hk_linked_shader *hk_fast_link_part(struct hk_device *dev, bool fragment,
                                           struct hk_shader *main,
                                           struct agx_shader_part *main_part,
                                           struct agx_shader_part *prolog,
                                           struct agx_shader_part *epilog,
                                           unsigned nr_samples_shaded,
                                           const uint8_t *uvs_map);
/* A copy of `api` whose code, uniform layout and constant program are
 * `part`'s (an inline-blend program with its own constant program); takes
 * ownership of part->binary. */
struct hk_shader *hk_g17p_layout_shader_create(struct hk_device *dev,
                                               const struct hk_shader *api,
                                               struct agx_shader_part *part);
/* Like hk_g17p_layout_shader_create(), and replaces fragment resource metadata
 * with api->local_read_meta for a monolithic tile-memory local_read program. */
struct hk_shader *
hk_g17p_layout_shader_create_local_read(struct hk_device *dev,
                                        const struct hk_shader *api,
                                        struct agx_shader_part *part);
void hk_g17p_layout_shader_destroy(struct hk_device *dev,
                                   struct hk_shader *layout);

struct hk_linked_shader *hk_fast_link(struct hk_device *dev, bool fragment,
                                      struct hk_shader *main,
                                      struct agx_shader_part *prolog,
                                      struct agx_shader_part *epilog,
                                      unsigned nr_samples_shaded);

/* Link a non-fragment program. A hardware vertex program with a relocatable
 * UVS layout (agx_unlinked_uvs_layout::relocatable) places its varyings for
 * a fragment shader with these flat and linear inputs. */
struct hk_linked_shader *hk_fast_link_vertex(struct hk_device *dev,
                                             struct hk_shader *main,
                                             struct agx_shader_part *prolog,
                                             uint64_t flat, uint64_t linear);

/* A relocatable hardware vertex program that links without a prolog (the
 * post-tessellation or geometry raster program) linked for a fragment shader
 * with these flat and linear inputs, cached on the shader. Otherwise
 * shader->only_linked. */
struct hk_linked_shader *hk_only_linked_for_fs(struct hk_device *dev,
                                               struct hk_shader *shader,
                                               uint64_t flat, uint64_t linear);

struct hk_linked_shader *
hk_fast_link_fragment_variant(struct hk_device *dev,
                              const struct hk_shader *source,
                              const struct agx_shader_part *part,
                              const struct agx_fs_epilog_key *key);

extern const struct vk_device_shader_ops hk_device_shader_ops;

uint64_t
hk_physical_device_compiler_flags(const struct hk_physical_device *pdev);

bool hk_vertex_scratch_needs_compute(const struct agx_device *dev,
                                     const struct hk_shader *shader);

uint32_t
hk_graphics_max_scratch_B(const struct agx_device *dev, mesa_shader_stage stage);

/* The bounded native CProg shape both graphics stages admit: imported
 * uniform inputs stored in, and exactly filling, the preamble's TPS frame,
 * with a known staging footprint. */
static inline bool
hk_g17p_native_cprog_qualified(const struct agx_shader_info *info)
{
   return agx3_native_cprog_qualified(info);
}

/* The VDM mesh state template for a mesh shader's constant program: its
 * thread-invariant frame holds the TPS inputs and any spills above them.
 * Compile-time admission and draw-time state both use this. */
static inline bool
hk_g17p_mesh_cprog_template(const struct agx_shader_info *info,
                            uint32_t *raw_mesh_template)
{
   return agx_vdm_mesh_ti_template(
      MAX2((uint32_t)info->agx3_preamble_inputs.storage_bytes,
           info->preamble_scratch_size),
      raw_mesh_template);
}

/* Whether an ordinary or meta compute pipeline attempts to form a shader
 * preamble (constant program) on this device. Shared between hk_compile_nir()
 * and compute meta shader selection so preamble-dependent meta shaders do not
 * run on targets that compile with no_preamble = true (G18G, legacy G15). */
static inline bool
hk_compute_preamble_enabled(const struct agx_device *dev)
{
   return !agx_chip_is_agx3d(dev->chip) &&
          (agx_chip_g17_m5(dev->chip) || !agx_chip_native_agx3(dev->chip) ||
           agx_dev_native_compute_preamble(dev));
}

/* Whether a compiled compute shader's constant program (preamble) satisfies
 * the CDM launch contract on G17P or M5. Shared between compile-time fallback
 * (hk_compile_nir()) and record-time validation
 * (hk_g17p_compute_shader_supported()) so any kernel whose preamble dispatch
 * would refuse (including texture/sampler state promotion, scratch/local-size
 * caps, or staging metadata) falls back cleanly to compiling without a
 * preamble. */
static inline bool
hk_agx3_compute_cprog_supported(enum agx_chip chip, bool native_preamble,
                                mesa_shader_stage stage,
                                const struct hk_shader_info *hk_info,
                                const struct agx_shader_info *info,
                                unsigned max_spill_B)
{
   if (!info->has_preamble && info->preamble_scratch_size == 0)
      return true;

   const bool tex_sampler_ok =
      info->texture_state_count == 0 && !info->uses_sampler_heap &&
      (info->sampler_state_count == 0 ||
       ((hk_info->agx3_txf_texture_valid ||
         hk_info->agx3_storage_image_valid ||
         hk_info->agx3_sampled_storage_valid ||
         hk_info->agx3_indexed_sampler_valid) &&
        info->sampler_state_count == 1));

   return (agx_chip_g17_m5(chip) || native_preamble) &&
          stage == MESA_SHADER_COMPUTE &&
          info->agx3_staging_known &&
          info->agx3_preamble_staging_known &&
          info->scratch_size <= max_spill_B &&
          info->local_size <= 32768 &&
          info->preamble_scratch_size <= max_spill_B &&
          info->preamble_scratch_size >=
             info->agx3_preamble_inputs.storage_bytes &&
          tex_sampler_ok &&
          (agx_chip_g17_m5(chip) || hk_g17p_native_cprog_qualified(info));
}

/* Whether a hardware vertex shader should attempt a native vertex constant
 * program (preamble).
 *
 * A native vertex constant program imports its inputs through thread-private
 * storage (preamble_scratch_size > 0). On M5, any vertex-stage TPS allocation
 * sets cs->m5_vertex_tps and forces the vertex half to keep the full
 * render-subqueue prefix instead of overlapping earlier fragment work through
 * stage prefixes. When the kernel advertises stage-prefix overlap on M5 (both
 * DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS and either
 * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES or
 * DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2, matching queue submission
 * admission in hk_queue.c), omit the vertex constant program so non-spilling
 * hardware vertex shaders stay free of TPS and stage-prefix overlap can engage
 * (vertex shaders whose main body spills still set cs->m5_vertex_tps). API
 * vertex shaders receive driver-resolvable descriptors and push data through
 * uniform DMA (vs_dma), while GS raster and native TES variants keep their
 * root and descriptor pointers for direct loads. When the kernel lacks the
 * full stage-prefix submission capability on M5, preserve the existing vertex
 * constant program. */
static inline bool
hk_m5_stage_prefixes(enum agx_chip chip, uint64_t features)
{
   return agx_chip_g17_m5(chip) &&
          (features & DRM_ASAHI_FEATURE_EXACT_PRIOR_BARRIERS) &&
          (features & (DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES |
                       DRM_ASAHI_FEATURE_RENDER_STAGE_PREFIXES_V2));
}

static inline bool
hk_allow_vs_cprog(enum agx_chip chip, bool native_preamble, uint64_t features,
                  bool hw,
                  mesa_shader_stage stage, bool agx3_gen1_fragment_rq)
{
   const bool m5_cprog = agx_chip_g17_m5(chip) &&
                         !hk_m5_stage_prefixes(chip, features);
   return (native_preamble || m5_cprog) && hw &&
          stage == MESA_SHADER_VERTEX && !agx3_gen1_fragment_rq;
}

/* Whether a hardware vertex shader that hk_allow_vs_cprog() refuses because
 * the M5 kernel advertises stage prefixes may still take its native vertex
 * constant program when its main body uses TPS.
 *
 * The constant program costs a render its vertex-over-fragment overlap only
 * through the vertex TPS it adds. A vertex shader whose main body spills or
 * uses scratch already has vertex TPS of its own, which sets
 * cs->m5_vertex_tps for every render that draws with it, so the constant
 * program costs it no overlap. hk_compile_nir() compiles such a shader
 * without the constant program first, and compiles it again with one only
 * when that compile uses TPS. */
static inline bool
hk_m5_vs_cprog_beside_main_tps(enum agx_chip chip, uint64_t features, bool hw,
                               mesa_shader_stage stage,
                               bool agx3_gen1_fragment_rq)
{
   return hk_m5_stage_prefixes(chip, features) && hw &&
          stage == MESA_SHADER_VERTEX && !agx3_gen1_fragment_rq;
}

/* Complete graphics pipelines without a fragment shader cannot consume user
 * varyings (VAR0..VAR31) and can fix an empty interpolation contract so UVS
 * outputs stay on immediate-index UVSW: every AGX3 path chip (native AGX3,
 * M5, and G18G). */
static inline bool
hk_chip_prune_fragmentless_varyings(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip);
}

static inline enum agx_robustness_level
hk_vertex_robustness_from_vk(VkPipelineRobustnessBufferBehaviorEXT behavior)
{
   switch (behavior) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
      return AGX_ROBUSTNESS_DISABLED;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
      return AGX_ROBUSTNESS_GL;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return AGX_ROBUSTNESS_D3D;
   default:
      UNREACHABLE("Invalid VkPipelineRobustnessBufferBehaviorEXT");
   }
}

static inline enum agx_robustness_level
hk_vertex_robustness_level(const struct hk_device *dev,
                           const struct hk_shader *vs,
                           VkPipelineRobustnessBufferBehaviorEXT vi_robustness)
{
   if (vs && vs->info.vs.has_vertex_robustness) {
      if (vi_robustness !=
          VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DEVICE_DEFAULT_EXT)
         return hk_vertex_robustness_from_vk(vi_robustness);
      return (enum agx_robustness_level)vs->info.vs.vertex_robustness;
   }

   if (dev->vk.enabled_features.robustBufferAccess2)
      return AGX_ROBUSTNESS_D3D;
   if (dev->vk.enabled_features.robustBufferAccess)
      return AGX_ROBUSTNESS_GL;
   return AGX_ROBUSTNESS_DISABLED;
}

/* A null uniform buffer is based at the zero page, which spans
 * maxUniformBufferRange, so null descriptors need no bounds when uniform
 * buffer robustness is disabled. Null storage buffers still need them to
 * discard stores. */
static inline nir_address_format
hk_ubo_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness)
{
   return robustness == VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT
             ? nir_address_format_64bit_global_32bit_offset
             : nir_address_format_64bit_bounded_global;
}

/* G17P and Gen10 descriptor sets carry the 5-component SSBO address format
 * with the sparse residency map slot (matching hk_nir_lower_descriptors_ex()). */
static inline bool
hk_ssbo_addr_has_map(enum agx_chip chip)
{
   return agx_chip_always_sparse_map(chip) ||
          agx_chip_descriptor_generation(chip) == AGX_DESCRIPTOR_GENERATION_10;
}

/* hk_ssbo_addr_has_map() for a device: other chips carry the map slot where
 * unbound sparse pages are left unmapped (agx_sparse_unmapped_alias()). */
static inline bool
hk_device_ssbo_addr_has_map(const struct agx_device *dev)
{
   return hk_ssbo_addr_has_map(dev->chip) || agx_sparse_unmapped_alias(dev);
}

static inline bool
hk_cmat_robust_ssbo(bool feature_enabled,
                    const struct vk_pipeline_robustness_state *rs)
{
   return feature_enabled &&
          (rs->storage_buffers !=
              VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT ||
           rs->null_storage_buffer_descriptor);
}

/* Whether an FP16xFP16 cooperative matrix of dimension `size` executes with a
 * native FP16 accumulator in agx_nir_lower_cmat().
 *
 * AGX2 uses simd_matrix_fmadd16 (8x8), while AGX3B, AGX3C, and AGX3D use
 * native f16matmad8x8 (and tile four 8x8 products for 16x16 when GEMM16 is
 * absent).  Hardware 16x16 GEMM accumulates only in f32: widening f16
 * accumulators to f32 and rounding back on every multiply-add adds exact
 * conversion overhead per K-step, so only advertise native f16 accumulation. */
static inline bool
hk_cmat_has_native_f16_accum(enum agx_isa_encoding enc, bool gemm16,
                             unsigned size)
{
   const bool native_f16_accum8 = enc == AGX_ISA_ENCODING_AGX2 ||
                                  enc == AGX_ISA_ENCODING_AGX3B ||
                                  enc == AGX_ISA_ENCODING_AGX3C ||
                                  enc == AGX_ISA_ENCODING_AGX3D;
   return native_f16_accum8 && (size == 8 || !gemm16);
}

struct hk_cmat_wg_shape {
   uint32_t wg_invocations;
   uint32_t m_gran, n_gran, k_gran;
};

/* Return the supported workgroup-scope cooperative-matrix granularities.
 * Floating-point configs expose 32x16@64 (always 16x16 per subgroup) plus
 * 32x16@128 and 32x32@256 (whose 1x1 minimums fall back to 8x8 tiles while
 * larger multiples use 16x16 tiles). Integer configs (iGeMM16x16x16) have no
 * 8x8 fallback and require shapes whose 1x1 minimum splits into 16x16
 * subgroup tiles. */
static inline const struct hk_cmat_wg_shape *
hk_cmat_wg_shape_table(bool gemm16, bool is_int8, unsigned *count)
{
   static const struct hk_cmat_wg_shape fp_shapes[] = {
      {64, 32, 16, 16},
      {128, 32, 16, 16},
      {256, 32, 32, 16},
   };
   static const struct hk_cmat_wg_shape int8_shapes[] = {
      {64, 32, 16, 16},
      {128, 32, 32, 16},
      {256, 64, 32, 16},
   };
   if (is_int8) {
      if (!gemm16) {
         *count = 0;
         return NULL;
      }
      *count = ARRAY_SIZE(int8_shapes);
      return int8_shapes;
   }
   *count = ARRAY_SIZE(fp_shapes);
   return fp_shapes;
}

static inline uint32_t
hk_cmat_max_workgroup_size(void)
{
   unsigned n_fp = 0, n_i8 = 0;
   const struct hk_cmat_wg_shape *fp = hk_cmat_wg_shape_table(true, false, &n_fp);
   const struct hk_cmat_wg_shape *i8 = hk_cmat_wg_shape_table(true, true, &n_i8);
   uint32_t max_size = 0;
   for (unsigned i = 0; i < n_fp; ++i)
      max_size = MAX2(max_size, fp[i].wg_invocations);
   for (unsigned i = 0; i < n_i8; ++i)
      max_size = MAX2(max_size, i8[i].wg_invocations);
   return max_size;
}

static inline bool
hk_encoding_uses_ordered_tile_reduction(enum agx_isa_encoding enc)
{
   return enc == AGX_ISA_ENCODING_AGX3B ||
          enc == AGX_ISA_ENCODING_AGX3C ||
          enc == AGX_ISA_ENCODING_AGX3D;
}

static inline nir_address_format
hk_buffer_addr_format(VkPipelineRobustnessBufferBehaviorEXT robustness,
                      bool null_descriptor, bool map_metadata,
                      bool shader_64bit_indexing)
{
   if (shader_64bit_indexing) {
      if (null_descriptor ||
          robustness != VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT)
         return nir_address_format_64bit_bounded_global_64bit_offset;
      return nir_address_format_64bit_global_64bit_offset;
   }

   /* A null buffer descriptor has a zero range.  Preserve that range through
    * explicit-I/O lowering even when ordinary robustness is disabled so null
    * loads return zero and null stores are discarded before touching the
    * read-only zero page. */
   if (null_descriptor)
      return map_metadata ? nir_address_format_64bit_bounded_global_map
                          : nir_address_format_64bit_bounded_global;

   switch (robustness) {
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT:
      return map_metadata ? nir_address_format_64bit_global_32bit_offset_map
                          : nir_address_format_64bit_global_32bit_offset;
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_EXT:
   case VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2_EXT:
      return map_metadata ? nir_address_format_64bit_bounded_global_map
                          : nir_address_format_64bit_bounded_global;
   default:
      UNREACHABLE("Invalid robust buffer access behavior");
   }
}

bool hk_lower_uvs_index(nir_shader *s, mesa_shader_stage sw_stage,
                        unsigned nr_vbos, unsigned uniform_base);
bool hk_lower_uvs_index_local_read(nir_shader *s);
bool hk_nir_fold_tests_zs(nir_shader *s, bool tests);
bool hk_nir_fold_api_sample_mask(nir_shader *s, unsigned mask);

bool hk_nir_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust, bool soft_fault);

bool hk_nir_g16_version_aligned_robust_loops(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust);

bool hk_nir_layout_has_descriptors(
   const nir_shader *nir, uint32_t set_layout_count,
   struct vk_descriptor_set_layout *const *set_layouts);

bool
hk_nir_lower_descriptors_ex(nir_shader *nir,
                            const struct vk_pipeline_robustness_state *rs,
                            uint32_t set_layout_count,
                            struct vk_descriptor_set_layout *const *set_layouts,
                            bool sparse_buffer_residency,
                            bool sparse_soft_unmapped,
                            bool defer_sparse_ssbo,
                            bool ssbo_addr_has_map,
                            uint64_t sparse_ro_offset, bool scaled_sampling,
                            bool sampler_has_lod_bias, bool d3d_nearest_mip,
                            bool coherent_images_in_memory,
                            bool store_window,
                            bool lower_array_cube_lod_query,
                            bool gen5_shadow_gather_border,
                            bool soft_fault, bool gen10_alt_border,
                            bool defer_g17p_lod_bias);

/* Whether hk_nir_lower_descriptors() clamps descriptor array indices to their
 * binding. Code that relies on a handle staying inside its binding checks
 * this. */
bool hk_desc_index_clamped(const struct vk_pipeline_robustness_state *rs);

bool
hk_nir_lower_descriptors(nir_shader *nir,
                         const struct vk_pipeline_robustness_state *rs,
                         uint32_t set_layout_count,
                         struct vk_descriptor_set_layout *const *set_layouts,
                         bool sparse_buffer_residency,
                         bool sparse_soft_unmapped,
                         uint64_t sparse_ro_offset, bool scaled_sampling,
                         bool sampler_has_lod_bias, bool d3d_nearest_mip,
                         bool coherent_images_in_memory,
                         bool store_window,
                         bool lower_array_cube_lod_query,
                         bool gen5_shadow_gather_border);

/* Whether a sparse-residency soft-fault device guards any storage-buffer
 * store of this shader before its descriptors are lowered: a store whose
 * binding the shader can read back (hk_nir_lower_descriptors_ex()). */
bool hk_nir_has_sparse_guarded_ssbo_stores(nir_shader *nir);

bool
hk_nir_lower_sparse_ssbo_derefs(nir_shader *nir,
                                nir_address_format ssbo_addr_format,
                                bool sparse_soft_unmapped,
                                uint64_t sparse_ro_offset);

bool
hk_nir_lower_store_window_post_desc(nir_shader *nir, uint8_t active_mask);

VkResult hk_compile_shader(struct hk_device *dev,
                           struct vk_shader_compile_info *info,
                           const struct vk_graphics_pipeline_state *state,
                           const struct vk_features *features,
                           const VkAllocationCallbacks *pAllocator,
                           struct hk_api_shader **shader_out);

VkResult hk_compile_meta_shader(struct hk_device *dev,
                                const struct hk_internal_key *key,
                                const struct poly_passthrough_gs_key *gs,
                                struct hk_api_shader **out);

void hk_preprocess_nir_internal(struct vk_physical_device *vk_pdev,
                                nir_shader *nir);

bool hk_nir_lower_shader_clock(nir_shader *nir);

void hk_api_shader_destroy(struct vk_device *vk_dev,
                           struct vk_shader *vk_shader,
                           const VkAllocationCallbacks *pAllocator);

const nir_shader_compiler_options *
hk_get_nir_options(struct vk_physical_device *vk_pdev, mesa_shader_stage stage,
                   UNUSED const struct vk_pipeline_robustness_state *rs);

struct hk_api_shader *hk_meta_shader(struct hk_device *dev,
                                     enum hk_meta_gs_kind kind,
                                     const struct poly_passthrough_gs_key *gs,
                                     VkResult *result);
struct spirv_to_nir_options
hk_get_spirv_options(struct vk_physical_device *vk_pdev,
                     mesa_shader_stage stage,
                     const struct vk_pipeline_robustness_state *rs);

/* True when a native TES ray query runs in Poly's compute variant. */
bool hk_tes_ray_queries_in_compute(const struct hk_device *dev);

/* Lower a G17P task shader, after hk_lower_nir(), to the compute kernel of
 * the software task stage. */
void hk_g17p_lower_task_kernel(nir_shader *nir);
nir_shader *hk_build_predicated_mesh_object(enum agx_chip chip);
nir_shader *hk_build_task_mesh_object(enum agx_chip chip);

/* Lower provably non-overflowing 32-bit scalar uadd_sat(term, k) to iadd.nuw. */
bool hk_nir_lower_aligned_uadd_sat(nir_shader *nir);
bool hk_nir_merge_bounded_scalar_stores(nir_shader *nir);

/* Lower naturally aligned robust2 UBO loads via 64-byte record (or vec4
 * element) bounds checks. */
bool hk_lower_aligned_ubo_nir(nir_shader *nir, uint8_t static_set_mask);

/* Pre-explicit-IO SSBO/UBO load/store vectorization. Preserves SSBO element
 * bit size when robustness is active so explicit IO keeps exact bounds-check
 * granularity, and guards sparse SSBO stores against crossing page boundaries. */
bool hk_nir_pre_lower_vectorize(nir_shader *nir, nir_variable_mode modes,
                                nir_variable_mode robust_modes,
                                bool defer_sparse_store_guard,
                                bool preserve_ssbo_bit_size);

/* Lower bounded SSBO stores directly to vector store_global before
 * nir_lower_explicit_io scalarizes them into per-component branches. */
bool hk_nir_lower_bounded_ssbo_vector_stores(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   nir_address_format addr_format);

/* Lower non-robust nullDescriptor-only load_global_bounded SSBO reads without
 * per-access bounds checks. */
bool hk_nir_lower_null_only_ssbo_loads(nir_shader *nir, bool soft_fault);

/* Return true if NIR contains a soft-fault null-descriptor redirect into the
 * unmapped [AGX_SCRATCH_PAGE_ADDRESS + AIL_PAGESIZE, 64 GiB) reservation. */
bool hk_nir_has_null_buffer_redirect(const nir_shader *nir);

/* Drop mem/PBE-to-texture fences with no later consumer in the shader, where
 * the command stream orders image writes between dispatches and passes. */
bool hk_nir_opt_dead_tex_fences(nir_shader *nir, const struct hk_device *dev);

/* Merge adjacent reorderable 32-bit buffer word reads into vector loads. */
bool hk_nir_merge_buffer_words(nir_shader *nir);

/* Canonicalize usub_sat(bound, 3) limits and rewrite sibling main-program
 * bounds checks to reuse them so the raw descriptor size can die. */
bool hk_nir_share_bound_limits(nir_shader *nir);

/* Merge adjacent buffer loads on G16G without soft faults. */
bool hk_nir_g16_merge_bounded_loads(
   nir_shader *nir, VkPipelineRobustnessBufferBehaviorEXT ssbo_robust,
   VkPipelineRobustnessBufferBehaviorEXT ubo_robust);

/* Clamp shader-written FRAG_RESULT_DEPTH to root fs_depth_clamp, preserving NaN. */
bool hk_nir_clamp_frag_depth(nir_shader *nir);

/* Lazily compile and cache the 1-thread compute shader for a hoistable AGX3
 * vertex preamble. Returns NULL if the vertex shader has no hoistable preamble
 * or compilation fails. */
struct hk_shader *hk_shader_get_preamble_cs(struct hk_device *dev,
                                            struct hk_shader *vs);

struct hk_api_shader *hk_sw_vs_twin(struct hk_device *dev,
                                    struct hk_api_shader *obj);
struct hk_shader *hk_api_shader_sw_vs(struct hk_api_shader *api);

/* Whether the hardware can get other viewports than those of the application,
 * because this last vertex stage or its twin makes up for it. */
static inline bool
hk_can_remap_viewport(const struct hk_api_shader *last)
{
   return last && (last->viewport_source || last->viewport_remap);
}

/* The twin of a vertex/TES shader with a viewport_source that draws right with
 * every viewport and topology. NULL if there is no memory for it. */
struct hk_api_shader *hk_viewport_twin(struct hk_device *dev,
                                       struct hk_api_shader *obj);

struct blob;
struct blob_reader;

void hk_shader_serialize(struct vk_device *vk_dev,
                         const struct hk_shader *shader, struct blob *blob);
/* Shader creation steps the AGX import shares. */
extern const struct vk_shader_ops hk_shader_ops;
struct hk_agx3_g17p_vertex_compile_info;
VkResult hk_init_link_ht(struct hk_shader *shader, mesa_shader_stage sw_stage);
VkResult hk_upload_shader(struct hk_device *dev, struct hk_shader *shader);
void hk_g17p_vertex_compile_info_init(
   const struct hk_shader *shader, bool constant_program_allowed,
   struct hk_agx3_g17p_vertex_compile_info *info);

VkResult hk_deserialize_shader(struct hk_device *dev, struct blob_reader *blob,
                               struct hk_shader *shader, bool absent,
                               bool cache_candidate);

bool hk_shader_reads_images(const nir_shader *nir);
uint8_t hk_shader_reads_img_dims(const nir_shader *nir);
uint8_t hk_shader_writes_img_dims(const nir_shader *nir);
uint16_t hk_shader_img_read_sets_mask(const nir_shader *nir);
uint16_t hk_shader_img_write_sets_mask(const nir_shader *nir);
uint16_t hk_shader_reads_buf_sets_mask(const nir_shader *nir);
uint16_t hk_shader_reads_ubo_sets_mask(const nir_shader *nir);
uint16_t hk_shader_reads_ssbo_sets_mask(const nir_shader *nir);
uint16_t hk_shader_writes_ssbo_sets_mask(const nir_shader *nir);
uint64_t hk_shader_reads_ssbo_set0_bindings_mask(const nir_shader *nir);
uint64_t hk_shader_writes_ssbo_set0_bindings_mask(const nir_shader *nir);
bool hk_shader_reads_buffer_memory(nir_shader *nir);
bool hk_shader_writes_optimal_images_only(const nir_shader *nir);
bool hk_shader_reads_texel_buffers(const nir_shader *nir);
bool hk_shader_writes_texel_buffers(const nir_shader *nir);

struct hk_descriptor_set_layout;
struct vk_descriptor_set_layout;
struct agx_gen1_ray_query_layout;
bool hk_shader_writes_images(const nir_shader *nir);
bool hk_nir_cover_no_physical_writes(nir_shader *nir);

struct agx_gen1_ray_query_layout
hk_gen1_ray_query_layout(struct hk_device *dev, const nir_shader *nir);

bool hk_nir_lower_d3d_nan_texcoord(nir_shader *nir);

bool hk_sampler_deref_known_no_custom_border(
   const nir_deref_instr *deref,
   const struct hk_descriptor_set_layout *const *hk_layouts,
   struct vk_descriptor_set_layout *const *vk_layouts,
   uint32_t set_layout_count);

/* Graphics stages whose launch-time uniform ranges publish uniform DMA spans
 * (hk_g17p_graphics_uniform_ranges()): every AGX3 path chip (native AGX3, M5,
 * and G18G). */
static inline bool
hk_chip_gfx_uniform_dma(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip);
}

/* Chips whose hardware VS and FS trim root descriptor uploads to the highest
 * accessed byte floored at offsetof(push) (hk_shader_root_descriptor_size()). */
static inline bool
hk_chip_gfx_trimmed_root(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip) ||
          agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_AGX2;
}

/* Chips whose vertex attribute fetch lowers to raw device loads with native
 * format unpack/normflt conversions (agx_nir_lower_vbo_raw /
 * agx_nir_vs_prolog_raw): every AGX3 path chip (native AGX3, M5, and G18G). */
static inline bool
hk_chip_raw_vbo_fetch(enum agx_chip chip)
{
   return agx_chip_agx3_path(chip);
}

/* Single-sample AGX3 fragment shaders share one smooth 1/W reciprocal across
 * smooth pixel and smooth centroid interpolants because Borealis offers
 * programmable sample locations only for multisampling. */
static inline bool
hk_chip_shares_center_w(enum agx_chip chip, unsigned samples)
{
   return agx_chip_agx3_path(chip) && samples == 1;
}
