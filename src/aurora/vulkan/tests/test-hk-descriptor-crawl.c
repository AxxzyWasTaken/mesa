/* Copyright 2026 Jonathan Goyvaerts
 * SPDX-License-Identifier: MIT
 *
 * hk_speculate_descriptor_crawls() may only mark reads of a texture's own
 * descriptor, and only when the handle stays inside its binding: a constant
 * offset, or a dynamic one that robustness clamps.
 */
#include "../hk_shader.c"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         abort();                                                              \
      }                                                                        \
   } while (0)

static bool
speculates(nir_intrinsic_instr *load)
{
   return nir_intrinsic_access(load) & ACCESS_CAN_SPECULATE;
}

/* A size query's crawl: a word of the descriptor, and a load through an
 * address read from the descriptor (a buffer texture's data). */
static void
check_crawl(bool constant_handle, bool clamped)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "hk-descriptor-crawl");
   nir_def *offset =
      constant_handle
         ? nir_imm_int(&b, 64)
         : nir_imul_imm(&b, nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0), 24);
   nir_def *handle = nir_bindless_image_agx(&b, offset, .desc_set = 0);
   nir_def *desc = nir_load_from_texture_handle_agx(&b, handle);

   nir_def *word = nir_load_global_constant(&b, 2, 32, nir_iadd_imm(&b, desc, 8),
                                            .align_mul = 8);
   nir_def *data = nir_load_global_constant(
      &b, 1, 32, nir_pack_64_2x32(&b, word), .align_mul = 4);
   nir_store_global(&b, data, nir_imm_int64(&b, 0x100000), .align_mul = 4);

   nir_shader_intrinsics_pass(b.shader, hk_speculate_descriptor_crawls,
                              nir_metadata_all, &clamped);

   nir_intrinsic_instr *word_load = nir_def_as_intrinsic(word);
   nir_intrinsic_instr *data_load = nir_def_as_intrinsic(data);
   CHECK(speculates(word_load) == (constant_handle || clamped));
   CHECK(!speculates(data_load));
   ralloc_free(b.shader);
}

static void
check_reads_images_texel_buffers(void)
{
   /* A recorded zero remains authoritative for dimensions and sets, but
    * lowering may introduce a texel-buffer access after recording. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs-recorded-access");
      BITSET_WORD *tb = b.shader->info.texture_buffers;
      BITSET_SET(tb, HK_NIR_TB_IMG_DIMS_RECORDED);
      BITSET_SET(tb, HK_NIR_TB_IMG_SETS_RECORDED);
      BITSET_SET(tb, HK_NIR_TB_READS_DIM_SHIFT + 2);
      BITSET_SET(tb, HK_NIR_TB_IMG_WRITE_SET_SHIFT + HK_MAX_SETS - 1);
      CHECK(hk_shader_reads_img_dims(b.shader) == HK_IMG_DIM_3D);
      CHECK(!hk_shader_writes_img_dims(b.shader));
      CHECK(!hk_shader_img_read_sets_mask(b.shader));
      CHECK(hk_shader_img_write_sets_mask(b.shader) == BITFIELD_BIT(HK_MAX_SETS - 1));

      b.shader->info.use_lowered_image_to_global = true;
      CHECK(!hk_shader_reads_texel_buffers(b.shader));
      nir_bindless_image_load(
         &b, 4, 32, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT);
      CHECK(hk_shader_reads_texel_buffers(b.shader));
      BITSET_SET(tb, HK_NIR_TB_READS_TEXEL_BUF);
      struct hk_nir_image_access img = hk_shader_image_access(b.shader);
      CHECK(img.read_dims == HK_IMG_DIM_ALL && img.write_dims == HK_IMG_DIM_ALL);
      CHECK(img.read_sets == BITFIELD_MASK(HK_MAX_SETS));
      CHECK(img.write_sets == BITFIELD_MASK(HK_MAX_SETS));
      CHECK(img.reads_texel_buffers && img.writes_texel_buffers);
      CHECK(img.writes_images && img.reads_storage);
      ralloc_free(b.shader);
   }

   /* 1. Uniform texel buffer txf (GLSL_SAMPLER_DIM_BUF): NOT reads_images,
    * IS reads_texel_buffers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs-texel-buf-tex");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
      tex->coord_components = 1;
      tex->dest_type = nir_type_float32;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_int(&b, 0));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      CHECK(!hk_shader_reads_images(b.shader));
      CHECK(hk_shader_reads_texel_buffers(b.shader));
      CHECK(!hk_shader_writes_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }

   /* 2. Storage texel buffer bindless_image_load (GLSL_SAMPLER_DIM_BUF):
    * NOT reads_images, IS reads_texel_buffers, NOT writes_texel_buffers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs-texel-buf-bindless");
      nir_bindless_image_load(
         &b, 4, 32, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
      CHECK(!hk_shader_reads_images(b.shader));
      CHECK(hk_shader_reads_texel_buffers(b.shader));
      CHECK(!hk_shader_writes_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }

   /* 3. Storage texel buffer image_deref_load (GLSL_SAMPLER_DIM_BUF):
    * NOT reads_images, IS reads_texel_buffers, NOT writes_texel_buffers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs-texel-buf-deref");
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_FLOAT), "buf");
      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_image_deref_load(
         &b, 4, 32, &deref->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
      CHECK(!hk_shader_reads_images(b.shader));
      CHECK(hk_shader_reads_texel_buffers(b.shader));
      CHECK(!hk_shader_writes_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }

   /* 3b. Storage texel buffer stores/atomics: IS writes_texel_buffers, whereas
    * 2D image stores are NOT writes_texel_buffers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs-texel-buf-store");
      nir_bindless_image_store(
         &b, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_vec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_BUF,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
      CHECK(hk_shader_reads_texel_buffers(b.shader));
      CHECK(hk_shader_writes_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs-texel-buf-deref-atomic");
      nir_variable *var = nir_variable_create(
         b.shader, nir_var_image,
         glsl_image_type(GLSL_SAMPLER_DIM_BUF, false, GLSL_TYPE_UINT), "buf");
      nir_deref_instr *deref = nir_build_deref_var(&b, var);
      nir_image_deref_atomic(
         &b, 32, &deref->def, nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 1),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
         .atomic_op = nir_atomic_op_iadd);
      CHECK(hk_shader_reads_texel_buffers(b.shader));
      CHECK(hk_shader_writes_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "cs-2d-img-store");
      nir_bindless_image_store(
         &b, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_vec4(&b, 0, 0, 0, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D,
         .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
      CHECK(!hk_shader_reads_texel_buffers(b.shader));
      CHECK(!hk_shader_writes_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }

   /* 4. Real 2D sampled texture & 2D storage image negative controls:
    * IS reads_images, NOT reads_texel_buffers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs-2d-tex");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 1);
      tex->op = nir_texop_txl;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->coord_components = 2;
      tex->dest_type = nir_type_float32;
      tex->src[0] =
         nir_tex_src_for_ssa(nir_tex_src_coord, nir_imm_vec2(&b, 0.0f, 0.0f));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      CHECK(hk_shader_reads_images(b.shader));
      CHECK(!hk_shader_reads_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs-2d-img");
      nir_bindless_image_load(
         &b, 4, 32, nir_imm_int(&b, 0), nir_imm_ivec4(&b, 0, 0, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0),
         .image_dim = GLSL_SAMPLER_DIM_2D, .format = PIPE_FORMAT_R32G32B32A32_FLOAT);
      CHECK(hk_shader_reads_images(b.shader));
      CHECK(!hk_shader_reads_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }

   /* 5. Size query (txs) on texel buffer: neither reads_images nor
    * reads_texel_buffers. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vs-texel-buf-txs");
      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 0);
      tex->op = nir_texop_txs;
      tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
      tex->dest_type = nir_type_int32;
      nir_def_init(&tex->instr, &tex->def, 1, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      CHECK(!hk_shader_reads_images(b.shader));
      CHECK(!hk_shader_reads_texel_buffers(b.shader));
      ralloc_free(b.shader);
   }
}

int
main(void)
{
   glsl_type_singleton_init_or_ref();
   check_crawl(true, false);
   check_crawl(false, false);
   check_crawl(false, true);
   check_reads_images_texel_buffers();
   glsl_type_singleton_decref();
   printf("hk_descriptor_crawl: PASS\n");
   return 0;
}
