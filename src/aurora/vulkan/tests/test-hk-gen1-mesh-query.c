/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Ray queries in task and mesh shaders on AGX3B. Both stages run their queries
 * in a compute kernel: the task shader always is one, and a mesh shader with
 * queries draws through its compute variant. Checks the query lowering, what
 * the driver compiles, and the launch of a mesh kernel whose grid the GPU
 * wrote, also when the shader stores to an image or reads a task payload.
 * test-hk-gen1-mesh-query-draw.c records whole draws. Vertex, tessellation and
 * geometry kernels get such a grid from an indirect draw; their launch is
 * checked here too, and that of a vertex kernel against the one of a direct
 * draw.
 */

#include "hk_cmd_buffer.h"
#include "hk_descriptor_set.h"
#include "hk_descriptor_set_layout.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_nir_vertex_preamble.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "libagx_dgc.h"
#include "aurora/compiler/agx3_compute_program.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir_gen1_ray_query.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "util/u_dynarray.h"
#include "vk_alloc.h"
#include "vk_pipeline.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
         abort();                                                              \
      }                                                                        \
   } while (0)

static const enum agx_chip chips[] = {
   AGX_CHIP_G15G,
   AGX_CHIP_G16G,
   AGX_CHIP_G17P,
};

struct fake_code_bo {
   struct agx_bo bo;
   struct agx_va va;
   uint8_t *data;
};

static struct fake_code_bo fake_code_storage[512];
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
   slot->va.addr = dev->shader_base + 0x100000 +
                   (uint64_t)fake_code_next * 0x100000;
   slot->va.size_B = alloc_size;
   slot->bo.dev = dev;
   slot->bo.va = &slot->va;
   slot->bo.size = alloc_size;
   slot->bo._map = slot->data;
   p_atomic_set(&slot->bo.refcnt, 1);
   return &slot->bo;
}

VkResult __wrap___vk_errorf(const void *object, VkResult error,
                            const char *file, int line, const char *format,
                            ...);
struct agx_bo *__wrap_hk_code_alloc(struct hk_device *dev, size_t size,
                                    uint64_t *offset_out);
struct agx_bo *__wrap_agx_bo_create(struct agx_device *dev, unsigned size,
                                    unsigned align, enum agx_bo_flags flags,
                                    const char *label);
void __wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo);
bool __wrap_hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd,
                                          uint32_t *context,
                                          unsigned context_words, bool profile,
                                          bool candidates,
                                          struct agx3_ioto_uniform_range *range);

/* The fixture has no instance to log to. */
VkResult
__wrap___vk_errorf(const void *object, VkResult error, const char *file,
                   int line, const char *format, ...)
{
   fprintf(stderr, "driver error %d at %s:%d: %s\n", error, file, line,
           format ? format : "");
   return error;
}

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

void
__wrap_agx_bo_unreference(struct agx_device *dev, struct agx_bo *bo)
{
   (void)dev;
   (void)bo;
}

/* The query state itself needs device memory; keep the context it is told. The
 * workgroup is in three words of it. */
#define QUERY_CONTEXT_LOCAL 9
static unsigned query_uploads;
static uint32_t query_context[28];

bool
__wrap_hk_gen1_upload_rq_uniforms_ex(struct hk_cmd_buffer *cmd,
                                     uint32_t *context, unsigned context_words,
                                     bool profile, bool candidates,
                                     struct agx3_ioto_uniform_range *range)
{
   (void)cmd;
   (void)profile;
   CHECK(context_words == ARRAY_SIZE(query_context) && candidates);
   query_uploads++;
   memcpy(query_context, context, sizeof(query_context));
   *range = (struct agx3_ioto_uniform_range){
      .start_halfs = 0,
      .size_halfs = HK_NATIVE_QUERY_STATE_HALFS,
      .address = UINT64_C(0x5a80000000),
   };
   return true;
}

bool __real_agx3_g17p_compute_program_generate(
   enum agx_chip chip, const struct agx3_g17p_compute_program_desc *desc,
   struct agx3_g17p_compute_program *program);
bool __wrap_agx3_g17p_compute_program_generate(
   enum agx_chip chip, const struct agx3_g17p_compute_program_desc *desc,
   struct agx3_g17p_compute_program *program);

/* The last generated launch program: what it loads into the uniforms, the rest
 * of its description, and the launch words that come from it. */
static struct agx3_ioto_uniform_range loads[HK_G17P_COMPUTE_MAX_RANGES];
static unsigned load_count;
static struct agx3_g17p_compute_program_desc program_desc;
static struct agx3_cdm_direct_template launch_template;

bool
__wrap_agx3_g17p_compute_program_generate(
   enum agx_chip chip, const struct agx3_g17p_compute_program_desc *desc,
   struct agx3_g17p_compute_program *program)
{
   CHECK(desc->uniform_range_count <= ARRAY_SIZE(loads));
   load_count = desc->uniform_range_count;
   for (unsigned i = 0; i < load_count; ++i)
      loads[i] = desc->uniform_ranges[i];
   program_desc = *desc;
   if (!__real_agx3_g17p_compute_program_generate(chip, desc, program))
      return false;
   launch_template = program->launch.launch_template;
   return true;
}

/* A committed-hit query against the structure at a fixed address. */
static nir_def *
emit_query(nir_builder *b)
{
   nir_variable *query =
      nir_local_variable_create(b->impl, glsl_uint64_t_type(), "query");
   query->data.ray_query = true;
   nir_def *as = nir_load_global_constant(
      b, 1, 64, nir_imm_int64(b, UINT64_C(0x10003000000)), .align_mul = 8);
   nir_def *x = nir_u2f32(b, nir_load_local_invocation_index(b));
   nir_rq_initialize(b, &nir_build_deref_var(b, query)->def, as,
                     nir_imm_int(b, 0), nir_imm_int(b, 255),
                     nir_vec3(b, x, nir_imm_float(b, 0), nir_imm_float(b, 0)),
                     nir_imm_float(b, 0), nir_imm_vec3(b, 0, 0, 1),
                     nir_imm_float(b, 9));
   nir_push_loop(b);
   nir_break_if(b, nir_inot(b, nir_rq_proceed(
                                  b, 1, &nir_build_deref_var(b, query)->def)));
   nir_pop_loop(b, NULL);
   nir_def *type =
      nir_rq_load(b, 1, 32, &nir_build_deref_var(b, query)->def,
                  .ray_query_value = nir_ray_query_value_intersection_type,
                  .committed = true);
   return nir_b2f32(b, nir_ine_imm(b, type, 0));
}

/* With a format, the shader also stores to the image at set 0, binding 0. With
 * a payload element >= 0, it reads that one of the two the task shader wrote. */
static nir_shader *
build_mesh(enum mesa_prim prim, bool query, enum pipe_format image, int payload)
{
   const unsigned vpp = mesa_vertices_per_prim(prim);
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_MESH, &agx_nir_options, "mesh query");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.mesh.max_vertices_out = vpp;
   b.shader->info.mesh.max_primitives_out = 1;
   b.shader->info.mesh.primitive_type = prim;

   nir_variable *pos = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_array_type(glsl_vec4_type(), vpp, 0),
      "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   nir_variable *hit = nir_variable_create(
      b.shader, nir_var_shader_out, glsl_array_type(glsl_float_type(), vpp, 0),
      "hit");
   hit->data.location = VARYING_SLOT_VAR0;
   nir_variable *idx = nir_variable_create(
      b.shader, nir_var_shader_out,
      glsl_array_type(vpp == 1 ? glsl_uint_type()
                               : glsl_vector_type(GLSL_TYPE_UINT, vpp),
                      1, 0),
      "indices");
   idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
   idx->data.per_primitive = true;

   nir_def *value = query ? emit_query(&b) : nir_imm_float(&b, 0.5f);
   if (payload >= 0) {
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_mem_task_payload,
         glsl_array_type(glsl_float_type(), 2, 0), "payload");
      value = nir_fmul(&b, value,
                       nir_load_deref(&b, nir_build_deref_array_imm(
                                             &b, nir_build_deref_var(&b, var),
                                             payload)));
   }
   if (image != PIPE_FORMAT_NONE) {
      nir_variable *img = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_2D, false, GLSL_TYPE_UINT), "img");
      img->data.descriptor_set = 0;
      img->data.binding = 0;
      img->data.image.format = image;
      img->data.access = ACCESS_NON_READABLE;
      nir_def *texel = nir_f2u32(&b, value);
      nir_image_deref_store(
         &b, &nir_build_deref_var(&b, img)->def,
         nir_vec4(&b, nir_load_local_invocation_index(&b), nir_imm_int(&b, 0),
                  nir_imm_int(&b, 0), nir_imm_int(&b, 0)),
         nir_undef(&b, 1, 32), nir_replicate(&b, texel, 4), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = image,
         .access = ACCESS_NON_READABLE, .src_type = nir_type_uint32);
   }
   nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, vpp),
                                      nir_imm_int(&b, 1), nir_imm_int(&b, 0));
   nir_def *lid = nir_load_local_invocation_index(&b);
   nir_push_if(&b, nir_ult_imm(&b, lid, vpp));
   {
      nir_def *f = nir_u2f32(&b, lid);
      nir_store_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), lid),
         nir_vec4(&b, f, nir_imm_float(&b, 0), nir_imm_float(&b, 0),
                  nir_imm_float(&b, 1)),
         0xf);
      nir_store_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, hit), lid),
         nir_fadd(&b, value, f), 1);
   }
   nir_pop_if(&b, NULL);
   nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
   {
      nir_def *verts[3] = {nir_imm_int(&b, 0), nir_imm_int(&b, 1),
                           nir_imm_int(&b, 2)};
      nir_store_deref(
         &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, idx), 0),
         nir_vec(&b, verts, vpp), BITFIELD_MASK(vpp));
   }
   nir_pop_if(&b, NULL);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

static nir_shader *
build_task(void)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_TASK, &agx_nir_options, "task query");
   b.shader->info.internal = false;
   b.shader->info.workgroup_size[0] = 4;
   b.shader->info.workgroup_size[1] = 1;
   b.shader->info.workgroup_size[2] = 1;
   nir_store_global(&b, emit_query(&b),
                    nir_imm_int64(&b, UINT64_C(0x10004000000)), .align_mul = 4,
                    .write_mask = 1);
   nir_launch_mesh_workgroups(&b, nir_imm_ivec3(&b, 1, 1, 1));
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));
   return b.shader;
}

/* The query lowering takes both stages with the ABI of a compute kernel: the
 * two context dwords of a CDM launch, not the four a graphics stage stores. */
static void
check_lowering(void)
{
   const struct agx_gen1_ray_query_layout layout = {
      .payload_uniform = 118,
      .bvh_uniform = 96,
      .status_uniform = 128,
      .context_uniform = 160,
      .as_table_uniform = 164,
      .launch_header = 0x210000,
      .candidates = true,
      .compute_kernel = true,
   };

   for (unsigned task = 0; task < 2; ++task) {
      nir_shader *s = task ? build_task()
                              : build_mesh(MESA_PRIM_TRIANGLES, true,
                                           PIPE_FORMAT_NONE, -1);
      CHECK(s->info.ray_queries == 1);

      /* Only where graphics kernels have a query context at all. */
      struct agx_gen1_ray_query_layout no_kernel = layout;
      no_kernel.compute_kernel = false;
      CHECK(!agx_nir_lower_gen1_ray_query(s, &no_kernel));
      CHECK(agx_nir_lower_gen1_ray_query(s, &layout));
      nir_validate_shader(s, "after the query lowering");
      CHECK(s->info.ray_queries == 0);

      unsigned traversals = 0, footers = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            CHECK(!nir_intrinsic_is_ray_query(intr->intrinsic));
            traversals += intr->intrinsic == nir_intrinsic_intersect_ray_gen1_agx;
            if (intr->intrinsic == nir_intrinsic_store_scs_agx &&
                nir_intrinsic_base(intr) == 0x6068) {
               CHECK(intr->src[0].ssa->num_components == 2);
               footers++;
            }
         }
      }
      CHECK(traversals == 1 && footers == 1);
      ralloc_free(s);
   }
}

struct fake_device {
   struct hk_instance instance;
   struct hk_physical_device pdev;
   struct hk_device dev;
   /* One storage image. */
   struct hk_descriptor_set_layout *set;
};

static struct fake_device *
fake_device_create(enum agx_chip chip)
{
   struct fake_device *f = calloc(1, sizeof(*f));
   CHECK(f);
   f->pdev.vk.instance = &f->instance.vk;
   f->pdev.vk.properties.maxComputeWorkGroupInvocations = 1024;
   f->pdev.dev.chip = chip;
   f->pdev.dev.params.num_clusters_total = 1;
   f->pdev.dev.params.num_cores_per_cluster = 10;
   f->pdev.dev.shader_base = UINT64_C(0x1000000000);
   f->dev.vk.base.device = &f->dev.vk;
   f->dev.vk.physical = &f->pdev.vk;
   f->dev.vk.alloc = *vk_default_allocator();
   f->dev.vk.enabled_features.meshShader = true;
   f->dev.vk.enabled_features.taskShader = true;
   f->dev.vk.enabled_features.rayQuery = true;
   f->dev.vk.enabled_features.accelerationStructure = true;
   f->dev.dev = f->pdev.dev;
   f->dev.gen1_native_rq = true;

   uint32_t stride = 0, alignment = 0;
   hk_descriptor_stride_align_for_type(&f->pdev, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       NULL, &stride, &alignment);
   f->set = calloc(1, sizeof(*f->set) + sizeof(f->set->binding[0]));
   CHECK(f->set && stride);
   f->set->descriptor_generation = agx_chip_descriptor_generation(chip);
   f->set->binding_count = 1;
   f->set->binding[0] = (struct hk_descriptor_set_binding_layout){
      .type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
      .array_size = 1,
      .stride = stride,
   };
   return f;
}

static void
fake_device_destroy(struct fake_device *f)
{
   free(f->set);
   free(f);
}

/* As the runtime does: the NIR is preprocessed before the driver compiles it. */
static struct hk_api_shader *
compile_one(struct fake_device *f, nir_shader *nir, bool task_stage)
{
   const bool mesh = nir->info.stage == MESA_SHADER_MESH;
   hk_device_shader_ops.preprocess_nir(&f->pdev.vk, nir,
                                       &vk_robustness_disabled);
   CHECK(nir->info.io_lowered);
   struct vk_descriptor_set_layout *sets[] = {&f->set->vk};
   struct vk_shader_compile_info info = {
      .stage = nir->info.stage,
      .next_stage_mask = mesh ? VK_SHADER_STAGE_FRAGMENT_BIT
                              : VK_SHADER_STAGE_MESH_BIT_EXT,
      .flags = task_stage ? 0 : VK_SHADER_CREATE_NO_TASK_SHADER_BIT_EXT,
      .nir = nir,
      .robustness = &vk_robustness_disabled,
      .set_layout_count = ARRAY_SIZE(sets),
      .set_layouts = sets,
   };
   const struct vk_features features = f->dev.vk.enabled_features;
   struct vk_shader *shader = NULL;
   const VkResult result = hk_device_shader_ops.compile(
      &f->dev.vk, 1, &info, NULL, &features, &f->dev.vk.alloc, &shader);
   CHECK(result == VK_SUCCESS && shader != NULL);
   return container_of(shader, struct hk_api_shader, vk);
}

static void
check_compile(void)
{
   static const enum mesa_prim prims[] = {
      MESA_PRIM_POINTS, MESA_PRIM_LINES, MESA_PRIM_TRIANGLES,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);

      for (unsigned p = 0; p < ARRAY_SIZE(prims); ++p) {
         struct hk_api_shader *api =
            compile_one(f, build_mesh(prims[p], true, PIPE_FORMAT_NONE, -1), false);
         const struct hk_shader *hw = hk_main_mesh_variant(api);
         const struct hk_shader *sw = hk_sw_mesh_variant(api);
         CHECK(sw->compiled && sw->b.info.stage == MESA_SHADER_COMPUTE);
         CHECK(sw->b.info.uses_ray_traversal && sw->info.agx3_gen1_fragment_rq);
         CHECK(sw->info.stage == MESA_SHADER_MESH);
         CHECK(sw->info.mesh.prim == prims[p]);
         CHECK(sw->b.info.workgroup_size[0] == 4);
         CHECK(sw->b.info.outputs & VARYING_BIT_VAR(0));
         /* The query reached the compute variant only, and the fragment
          * shader still gets the interface the API shader declares. */
         CHECK(!hw->b.info.uses_ray_traversal);
         CHECK(hw->info.mesh.vertex_outputs & VARYING_BIT_VAR(0));
         hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
      }

      /* Points and lines without queries keep to the hardware stage. */
      struct hk_api_shader *plain =
         compile_one(f, build_mesh(MESA_PRIM_LINES, false, PIPE_FORMAT_NONE, -1),
                     false);
      CHECK(!hk_sw_mesh_variant(plain)->compiled);
      hk_api_shader_destroy(&f->dev.vk, &plain->vk, &f->dev.vk.alloc);

      struct hk_api_shader *task = compile_one(f, build_task(), true);
      const struct hk_shader *kernel = hk_sw_task_variant(task);
      CHECK(kernel->b.info.stage == MESA_SHADER_COMPUTE);
      CHECK(kernel->b.info.uses_ray_traversal &&
            kernel->info.agx3_gen1_fragment_rq);
      hk_api_shader_destroy(&f->dev.vk, &task->vk, &f->dev.vk.alloc);

      hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
      free_fake_bos();
      fake_device_destroy(f);
   }
}

/* Launch a kernel of a graphics stage that has a ray query. Returns the state
 * of the command buffer, and whether anything was recorded. */
static VkResult
record_grid(struct fake_device *f, struct hk_shader *s, struct agx_grid grid,
            struct agx_workgroup local, bool *launched)
{
   struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
   uint8_t *cs_buf = calloc(1, 0x4000);
   uint8_t *ioto_buf = calloc(1, 0x2000);
   CHECK(cmd && cs_buf && ioto_buf);

   cmd->vk.base.device = &f->dev.vk;
   cmd->vk.record_result = VK_SUCCESS;
   util_dynarray_init(&cmd->large_bos, NULL);
   cmd->ioto.map = ioto_buf;
   cmd->ioto.base = f->dev.dev.shader_base + 0x300000;
   cmd->ioto.capacity = 0x2000;
   cmd->state.gfx.root = UINT64_C(0x5a89abcde0);

   struct hk_cs cs = {
      .cmd = cmd,
      .type = HK_CS_CDM,
      .current = cs_buf,
      .end = cs_buf + 0x4000,
   };

   query_uploads = 0;
   hk_dispatch_g17p_native(cmd, &cs, s, grid, local);
   const VkResult result = cmd->vk.record_result;
   *launched = (uint8_t *)cs.current != cs_buf;
   CHECK(query_uploads == *launched && cs.gen1_native_rq == *launched);
   CHECK(!cs.gen1_native_rq_compact);

   util_dynarray_fini(&cmd->large_bos);
   free(ioto_buf);
   free(cs_buf);
   free(cmd);
   return result;
}

/* A grid that the driver wrote on the GPU. */
static struct agx_grid
gpu_grid(void)
{
   return agx_grid_indirect_local(UINT64_C(0x5a90000000));
}

static void
record_launch(struct fake_device *f, struct hk_shader *s,
              struct agx_workgroup local)
{
   bool launched;
   CHECK(record_grid(f, s, gpu_grid(), local, &launched) == VK_SUCCESS);
   CHECK(launched);

   const uint32_t *query_local = &query_context[QUERY_CONTEXT_LOCAL];
   CHECK(query_local[0] == local.x && query_local[1] == local.y &&
         query_local[2] == local.z);
}

/* A mesh kernel always launches over the grid libagx_mesh_conservative_prep
 * wrote, with the workgroup of the API shader. */
static void
record_mesh_launch(struct fake_device *f, struct hk_shader *s)
{
   const uint16_t *local = s->b.info.workgroup_size;
   record_launch(f, s, agx_workgroup(local[0], local[1], local[2]));
}

/* In an indirect draw the grid of Poly's kernels comes from
 * libagx_tess_setup_indirect or libagx_gs_setup_indirect, and behind the
 * tessellator it always does. These shaders declare no workgroup: the query
 * context gets that of the launch. */
static void
record_poly_launches(struct fake_device *f, struct hk_shader *s)
{
   static const struct {
      mesa_shader_stage stage, binary;
      unsigned threads;
   } kernels[] = {
      {MESA_SHADER_VERTEX, MESA_SHADER_COMPUTE, 64},
      {MESA_SHADER_TESS_CTRL, MESA_SHADER_TESS_CTRL, 3},
      {MESA_SHADER_TESS_EVAL, MESA_SHADER_COMPUTE, 64},
      {MESA_SHADER_GEOMETRY, MESA_SHADER_GEOMETRY, 64},
   };

   memset(s->b.info.workgroup_size, 0, sizeof(s->b.info.workgroup_size));
   for (unsigned i = 0; i < ARRAY_SIZE(kernels); ++i) {
      s->info.stage = kernels[i].stage;
      s->b.info.stage = kernels[i].binary;
      s->info.tess.tcs_output_patch_size =
         kernels[i].stage == MESA_SHADER_TESS_CTRL ? kernels[i].threads : 0;
      record_launch(f, s, agx_workgroup(kernels[i].threads, 1, 1));
   }
}

static void
check_launch(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;

      struct agx_va va = {.addr = f->dev.dev.shader_base + 0x200000};
      struct agx_bo bo = {.va = &va};
      p_atomic_set(&bo.refcnt, 1);
      struct hk_linked_shader linked = {0};
      linked.b.bo = &bo;
      linked.b.entry_offset = 0x40;
      linked.b.size = 256;
      linked.b.nr_gprs = 24;

      struct hk_shader *s = calloc(1, sizeof(*s));
      CHECK(s);
      s->only_linked = &linked;
      s->info.stage = MESA_SHADER_MESH;
      s->info.agx3_gen1_fragment_rq = true;
      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = HK_NATIVE_QUERY_STATE_HALFS;
      s->info.set_count = 1;
      s->b.info.stage = MESA_SHADER_COMPUTE;
      s->b.info.workgroup_size[0] = 5;
      s->b.info.workgroup_size[1] = 2;
      s->b.info.workgroup_size[2] = 1;
      s->b.info.binary_size = 256;
      s->b.info.agx3_staging_known = true;
      s->b.info.agx3_staging_halfs = 12;
      s->b.info.uses_ray_traversal = true;
      record_mesh_launch(f, s);
      record_poly_launches(f, s);

      hk_g17p_linked_compute_cache_finish(&linked);
      free(s);
      fake_device_destroy(f);
   }
}

/* The address that a uniform half is loaded from, or 0 if nothing loads it. No
 * two loads may name the same half. */
static uint64_t
load_address(unsigned half)
{
   uint64_t address = 0;
   for (unsigned i = 0; i < load_count; ++i) {
      const unsigned start = loads[i].start_halfs;
      if (half < start || half >= start + loads[i].size_halfs)
         continue;
      CHECK(address == 0);
      address = loads[i].address + 2 * (half - start);
   }
   return address;
}

/* The software variant of a vertex shader, which runs ahead of a geometry or
 * tessellation control shader. It finds the texture and sampler heaps in the
 * first uniform halves, or behind the state of its ray queries. */
static void
check_vertex_heaps(void)
{
   const uint64_t root = UINT64_C(0x5a89abcde0);
   const uint64_t heaps = UINT64_C(0x5a70000000);

   for (unsigned i = 0; i < 2 * ARRAY_SIZE(chips); ++i) {
      const bool query = i & 1;
      const unsigned heap_half = query ? HK_NATIVE_QUERY_STATE_HALFS : 0;
      struct fake_device *f = fake_device_create(chips[i / 2]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;

      struct agx_va va = {.addr = f->dev.dev.shader_base + 0x200000};
      struct agx_bo bo = {.va = &va};
      p_atomic_set(&bo.refcnt, 1);
      f->dev.sampled_images.base_va = UINT64_C(0x5a60000000);
      f->dev.samplers.table.bo = &bo;
      f->dev.rodata.indexed_heap_pointers = heaps;

      struct hk_linked_shader linked = {0};
      linked.b.bo = &bo;
      linked.b.entry_offset = 0x40;
      linked.b.size = 256;
      linked.b.nr_gprs = 24;

      struct hk_shader *s = calloc(1, sizeof(*s));
      struct hk_cmd_buffer *cmd = calloc(1, sizeof(*cmd));
      uint8_t *cs_buf = calloc(1, 0x4000);
      uint8_t *ioto_buf = calloc(1, 0x2000);
      CHECK(s && cmd && cs_buf && ioto_buf);
      s->only_linked = &linked;
      s->info.stage = MESA_SHADER_VERTEX;
      s->info.agx3_gen1_fragment_rq = query;
      s->info.agx3_indexed_sampler_valid = true;
      s->info.agx3_uses_root = true;
      s->info.set_count = 1;
      s->b.info.stage = MESA_SHADER_COMPUTE;
      s->b.info.binary_size = 256;
      s->b.info.agx3_staging_known = true;
      s->b.info.agx3_staging_halfs = 12;
      s->b.info.uses_ray_traversal = query;

      cmd->vk.base.device = &f->dev.vk;
      cmd->vk.record_result = VK_SUCCESS;
      util_dynarray_init(&cmd->large_bos, NULL);
      cmd->ioto.map = ioto_buf;
      cmd->ioto.base = f->dev.dev.shader_base + 0x300000;
      cmd->ioto.capacity = 0x2000;
      cmd->state.gfx.root = root;

      struct hk_cs cs = {
         .cmd = cmd,
         .type = HK_CS_CDM,
         .current = cs_buf,
         .end = cs_buf + 0x4000,
      };

      load_count = 0;
      query_uploads = 0;
      hk_dispatch_g17p_native(cmd, &cs, s, agx_3d(3, 1, 1),
                              agx_workgroup(64, 1, 1));
      CHECK(cmd->vk.record_result == VK_SUCCESS);
      CHECK((uint8_t *)cs.current > cs_buf);
      CHECK(query_uploads == query);

      for (unsigned h = 0; h < 8; ++h)
         CHECK(load_address(heap_half + h) == heaps + 2 * h);
      for (unsigned h = 0; h < heap_half; ++h)
         CHECK(load_address(h) == UINT64_C(0x5a80000000) + 2 * h);
      /* No vertex buffers. */
      CHECK(load_address(heap_half + 8 + AGX_ABI_VUNI_COUNT_VK(0)) == root);

      hk_g17p_linked_compute_cache_finish(&linked);
      util_dynarray_fini(&cmd->large_bos);
      free(ioto_buf);
      free(cs_buf);
      free(cmd);
      free(s);
      fake_device_destroy(f);
   }
}

/* In an indirect draw the GPU writes the grid of a vertex kernel: vertices by
 * instances. The launch must be that of the direct draw for the rest: the same
 * code with the same uniforms, scratch and query context. Only the loader
 * starts the threads in another way. */
static void
check_vertex_indirect(void)
{
   const struct agx_grid grids[] = {agx_3d(5, 2, 1), gpu_grid()};
   const struct agx_workgroup local = agx_workgroup(64, 1, 1);

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;

      struct agx_va va = {.addr = f->dev.dev.shader_base + 0x200000};
      struct agx_bo bo = {.va = &va};
      p_atomic_set(&bo.refcnt, 1);
      f->dev.sampled_images.base_va = UINT64_C(0x5a60000000);
      f->dev.samplers.table.bo = &bo;
      f->dev.rodata.indexed_heap_pointers = UINT64_C(0x5a70000000);

      struct hk_shader *s = calloc(1, sizeof(*s));
      CHECK(s);
      s->info.stage = MESA_SHADER_VERTEX;
      s->info.agx3_gen1_fragment_rq = true;
      s->info.agx3_indexed_sampler_valid = true;
      s->info.agx3_uses_root = true;
      s->info.set_count = 1;
      s->b.info.stage = MESA_SHADER_COMPUTE;
      s->b.info.binary_size = 256;
      s->b.info.agx3_staging_known = true;
      s->b.info.agx3_staging_halfs = 12;
      s->b.info.uses_ray_traversal = true;

      /* The driver keeps the programs it generates with the linked shader. Each
       * launch has its own, to generate one. */
      struct hk_linked_shader linked[ARRAY_SIZE(grids)] = {0};
      struct {
         struct agx3_g17p_compute_program_desc desc;
         struct agx3_cdm_direct_template launch;
         struct agx3_ioto_uniform_range loads[HK_G17P_COMPUTE_MAX_RANGES];
         unsigned load_count;
         uint32_t context[ARRAY_SIZE(query_context)];
      } got[ARRAY_SIZE(grids)];
      bool launched;

      for (unsigned i = 0; i < ARRAY_SIZE(grids); ++i) {
         linked[i].b.bo = &bo;
         linked[i].b.entry_offset = 0x40;
         linked[i].b.size = 256;
         linked[i].b.nr_gprs = 24;
         linked[i].b.scratch_size = 64;
         linked[i].sw_indexing = true;
         s->only_linked = &linked[i];

         load_count = 0;
         CHECK(record_grid(f, s, grids[i], local, &launched) == VK_SUCCESS);
         CHECK(launched && load_count);
         got[i].desc = program_desc;
         got[i].launch = launch_template;
         memcpy(got[i].loads, loads, sizeof(loads));
         got[i].load_count = load_count;
         memcpy(got[i].context, query_context, sizeof(query_context));
      }

      CHECK(got[0].desc.ldshdr_f1 != got[1].desc.ldshdr_f1);
      CHECK(got[0].desc.shader_va == got[1].desc.shader_va);
      CHECK(got[0].desc.shader_binary_size == got[1].desc.shader_binary_size);
      CHECK(got[0].desc.scratch_size == got[1].desc.scratch_size);
      CHECK(got[0].desc.nr_gprs == got[1].desc.nr_gprs);
      CHECK(got[0].desc.compiler_d == got[1].desc.compiler_d);
      CHECK(got[0].launch.word0 == got[1].launch.word0);
      CHECK(got[0].launch.word1 == got[1].launch.word1);
      CHECK(!memcmp(got[0].context, got[1].context, sizeof(got[0].context)));
      CHECK(got[0].load_count == got[1].load_count);
      for (unsigned i = 0; i < got[0].load_count; ++i) {
         const struct agx3_ioto_uniform_range *direct = &got[0].loads[i];
         const struct agx3_ioto_uniform_range *indirect = &got[1].loads[i];
         CHECK(direct->start_halfs == indirect->start_halfs);
         CHECK(direct->size_halfs == indirect->size_halfs);
         CHECK(direct->address == indirect->address);
      }

      /* No draw launches it with another workgroup, or with a grid that counts
       * workgroups. */
      CHECK(record_grid(f, s, gpu_grid(), agx_workgroup(32, 1, 1), &launched) ==
            VK_ERROR_FEATURE_NOT_PRESENT);
      CHECK(!launched);
      CHECK(record_grid(f, s, agx_grid_indirect(gpu_grid().ptr), local,
                        &launched) == VK_ERROR_FEATURE_NOT_PRESENT);
      CHECK(!launched);

      for (unsigned i = 0; i < ARRAY_SIZE(linked); ++i)
         hk_g17p_linked_compute_cache_finish(&linked[i]);
      free(s);
      fake_device_destroy(f);
   }
}

/* The compute variant names its images the way every kernel of a graphics
 * stage does. The state-0 storage image of a compute dispatch is refused at
 * the launch, and so the command buffer failed. */
static void
check_storage_image(void)
{
   static const enum pipe_format formats[] = {
      PIPE_FORMAT_R32_UINT, PIPE_FORMAT_R8G8B8A8_UINT,
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);

      for (unsigned i = 0; i < ARRAY_SIZE(formats); ++i) {
         struct hk_api_shader *api = compile_one(
            f, build_mesh(MESA_PRIM_TRIANGLES, true, formats[i], -1), false);
         struct hk_shader *sw = hk_sw_mesh_variant(api);
         CHECK(sw->compiled && sw->info.writes_images);
         CHECK(sw->b.info.uses_ray_traversal);
         record_mesh_launch(f, sw);
         hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
      }

      hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
      free_fake_bos();
      fake_device_destroy(f);
   }
}

/* Behind a task shader the compute variant reads the payload from the entry of
 * its task. Kernels that differ only in the element they read must differ: a
 * payload read that became undef leaves the same code for both. */
static void
check_payload(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);

      static const int elements[] = {0, 0, 1};
      struct hk_api_shader *api[ARRAY_SIZE(elements)];
      struct hk_shader *sw[ARRAY_SIZE(elements)];
      for (unsigned i = 0; i < ARRAY_SIZE(elements); ++i) {
         api[i] = compile_one(f, build_mesh(MESA_PRIM_TRIANGLES, true,
                                            PIPE_FORMAT_NONE, elements[i]),
                              true);
         sw[i] = hk_sw_mesh_variant(api[i]);
         CHECK(sw[i]->compiled && sw[i]->b.info.uses_ray_traversal);
         CHECK(sw[i]->code_ptr && sw[i]->code_size);
         record_mesh_launch(f, sw[i]);
      }
      CHECK(sw[0]->code_size == sw[1]->code_size &&
            !memcmp(sw[0]->code_ptr, sw[1]->code_ptr, sw[0]->code_size));
      CHECK(sw[0]->code_size != sw[2]->code_size ||
            memcmp(sw[0]->code_ptr, sw[2]->code_ptr, sw[0]->code_size));

      for (unsigned i = 0; i < ARRAY_SIZE(elements); ++i)
         hk_api_shader_destroy(&f->dev.vk, &api[i]->vk, &f->dev.vk.alloc);
      hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
      free_fake_bos();
      fake_device_destroy(f);
   }
}

/* Launch a kernel of a graphics stage on that many threads, known at recording.
 * Returns whether it recorded anything. */
static bool
record_direct_launch(struct fake_device *f, struct hk_shader *s,
                     unsigned threads, unsigned local)
{
   bool launched;
   CHECK(record_grid(f, s, agx_3d(threads, 1, 1), agx_workgroup(local, 1, 1),
                     &launched) == VK_SUCCESS);
   return launched;
}

/* A direct draw without a whole primitive or patch leaves these kernels an
 * empty grid. The command buffer failed if the shader had a query. */
static void
check_empty_launch(void)
{
   static const struct {
      mesa_shader_stage stage;
      unsigned local;
   } kernels[] = {
      {MESA_SHADER_TESS_CTRL, 3},
      {MESA_SHADER_GEOMETRY, 64},
   };

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;

      struct agx_va va = {.addr = f->dev.dev.shader_base + 0x200000};
      struct agx_bo bo = {.va = &va};
      p_atomic_set(&bo.refcnt, 1);
      struct hk_linked_shader linked = {0};
      linked.b.bo = &bo;
      linked.b.entry_offset = 0x40;
      linked.b.size = 256;
      linked.b.nr_gprs = 24;

      struct hk_shader *s = calloc(1, sizeof(*s));
      CHECK(s);
      s->only_linked = &linked;
      s->info.agx3_gen1_fragment_rq = true;
      s->info.agx3_uses_root = true;
      s->info.agx3_root_uniform = HK_NATIVE_QUERY_STATE_HALFS;
      s->info.set_count = 1;
      s->b.info.binary_size = 256;
      s->b.info.agx3_staging_known = true;
      s->b.info.agx3_staging_halfs = 12;
      s->b.info.uses_ray_traversal = true;

      for (unsigned k = 0; k < ARRAY_SIZE(kernels); ++k) {
         const unsigned local = kernels[k].local;
         s->info.stage = kernels[k].stage;
         s->b.info.stage = kernels[k].stage;
         CHECK(!record_direct_launch(f, s, 0, local));
         CHECK(record_direct_launch(f, s, local, local));
      }

      hk_g17p_linked_compute_cache_finish(&linked);
      free(s);
      fake_device_destroy(f);
   }
}

/* Native mesh shaders with indirect per-vertex outputs (including dynamic inner
 * indices into compact arrays like gl_ClipDistance[]) must keep the outer
 * per-vertex index indirect rather than expanding a full max_vertices_out
 * if-else tree in nir_lower_indirect_derefs(). */
static void
check_indirect_compact_output(void)
{
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      struct fake_device *f = fake_device_create(chips[c]);
      f->dev.dev.params.features = DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH;
      CHECK(hk_init_internal_shaders(&f->dev.prolog_epilog) == VK_SUCCESS);

      const unsigned max_verts = 64;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_MESH, &agx_nir_options, "mesh indirect compact out");
      b.shader->info.internal = false;
      b.shader->info.workgroup_size[0] = 32;
      b.shader->info.workgroup_size[1] = 1;
      b.shader->info.workgroup_size[2] = 1;
      b.shader->info.mesh.max_vertices_out = max_verts;
      b.shader->info.mesh.max_primitives_out = 32;
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
      b.shader->info.clip_distance_array_size = 4;

      nir_variable *pos = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_array_type(glsl_vec4_type(), max_verts, 0), "gl_Position");
      pos->data.location = VARYING_SLOT_POS;

      nir_variable *clip = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_array_type(glsl_array_type(glsl_float_type(), 4, 0), max_verts,
                         0),
         "gl_ClipDistance");
      clip->data.location = VARYING_SLOT_CLIP_DIST0;
      clip->data.compact = true;

      nir_variable *idx = nir_variable_create(
         b.shader, nir_var_shader_out,
         glsl_array_type(glsl_vector_type(GLSL_TYPE_UINT, 3), 32, 0),
         "indices");
      idx->data.location = VARYING_SLOT_PRIMITIVE_INDICES;
      idx->data.per_primitive = true;

      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, max_verts),
                                         nir_imm_int(&b, 1),
                                         nir_imm_int(&b, 0));
      nir_def *lid = nir_load_local_invocation_index(&b);
      nir_def *vidx = nir_iand_imm(&b, nir_iadd_imm(&b, lid, 1), max_verts - 1);
      nir_def *cidx = nir_iand_imm(&b, lid, 3);
      nir_def *fv = nir_u2f32(&b, lid);

      nir_store_deref(
         &b, nir_build_deref_array(&b, nir_build_deref_var(&b, pos), vidx),
         nir_vec4(&b, fv, nir_imm_float(&b, 0), nir_imm_float(&b, 0),
                  nir_imm_float(&b, 1)),
         0xf);
      nir_deref_instr *clip_v =
         nir_build_deref_array(&b, nir_build_deref_var(&b, clip), vidx);
      nir_store_deref(&b, nir_build_deref_array(&b, clip_v, cidx), fv, 1);

      nir_push_if(&b, nir_ieq_imm(&b, lid, 0));
      {
         nir_store_deref(
            &b, nir_build_deref_array_imm(&b, nir_build_deref_var(&b, idx), 0),
            nir_imm_ivec3(&b, 0, 1, 2), 0x7);
      }
      nir_pop_if(&b, NULL);

      struct hk_api_shader *api = compile_one(f, b.shader, false);
      struct hk_shader *main_ms = hk_main_mesh_variant(api);
      CHECK(main_ms && main_ms->compiled);
      /* Expanding a 64-vertex outer if-else tree would emit thousands of
       * instructions; keeping the outer index indirect stays compact. */
      CHECK(main_ms->b.info.stats.instrs < 400);

      hk_api_shader_destroy(&f->dev.vk, &api->vk, &f->dev.vk.alloc);
      hk_destroy_internal_shaders(&f->dev, &f->dev.prolog_epilog, true);
      free_fake_bos();
      fake_device_destroy(f);
   }
}

int
main(int argc, char **argv)
{
   /* With an argument, only that part. */
   const char *only = argc > 1 ? argv[1] : NULL;
   glsl_type_singleton_init_or_ref();
   if (!only || !strcmp(only, "lowering"))
      check_lowering();
   if (!only || !strcmp(only, "compile"))
      check_compile();
   if (!only || !strcmp(only, "launch"))
      check_launch();
   if (!only || !strcmp(only, "empty-launch"))
      check_empty_launch();
   if (!only || !strcmp(only, "storage-image"))
      check_storage_image();
   if (!only || !strcmp(only, "payload"))
      check_payload();
   if (!only || !strcmp(only, "vertex-heaps"))
      check_vertex_heaps();
   if (!only || !strcmp(only, "vertex-indirect"))
      check_vertex_indirect();
   if (!only || !strcmp(only, "indirect-compact-output"))
      check_indirect_compact_output();
   glsl_type_singleton_decref();
   printf("PASS: test-hk-gen1-mesh-query\n");
   return 0;
}
