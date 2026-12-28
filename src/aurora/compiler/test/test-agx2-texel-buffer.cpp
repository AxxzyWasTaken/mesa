/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Verify AGX2 (Gen7/Gen8) texel buffer lowering in agx_nir_lower_texture() and
 * libagx_texture_load_rgb32():
 *   - RGB32 loads take the raw view coordinate and add buffer_offset_sw (the
 *     sub-16-byte tail in 4-byte components, 0..3) inside
 *     libagx_texture_load_rgb32(), so 4/8/12-byte-aligned views and Gallium's
 *     16-byte-aligned (buffer_offset_sw = 0) views both compute the exact
 *     element address.
 *   - Out-of-bounds RGB32 coordinates (coord >= elements, negative/UINT32_MAX,
 *     elements == 0) bypass the raw global load and route to the 2D hardware
 *     fetch with OOB coordinate (-1).
 *   - Non-RGB32 texel buffers still add buffer_offset_sw (tail_offset_el) to
 *     the view coordinate before 2D remapping by AGX_TEXTURE_BUFFER_WIDTH.
 *
 * OpenGL on M5 also reads RGB32 through its descriptor, but that is a Gen10
 * one, which has the address elsewhere.
 */
#include <array>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "agx_pack.h"
#include "aurora/lib/agx_abi.h"
}

static nir_tex_instr *
build_buffer_fetch(nir_builder *b, nir_def *handle, nir_def *coord,
                   nir_alu_type dest_type)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->dest_type = dest_type;
   tex->coord_components = 1;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static void
lower_agx2_buffer_shader(nir_shader *shader, unsigned generation = 7)
{
   nir_validate_shader(shader, "before AGX2 texture lowering");
   EXPECT_TRUE(agx_nir_lower_texture_for_generation(shader, generation));
   bool progress;
   do {
      progress = nir_opt_constant_folding(shader);
      progress |= nir_opt_algebraic(shader);
      progress |= nir_opt_dead_cf(shader);
      progress |= nir_opt_dce(shader);
   } while (progress);
   /* libagx reads an RGB32 texel with vload3 (three scalar words); the
    * compiler merges them the way agx_optimize_loop_nir does. */
   nir_load_store_vectorize_options vec_opts = {};
   vec_opts.modes = (nir_variable_mode)(nir_var_mem_global | nir_var_mem_constant);
   vec_opts.callback = agx_mem_vectorize_cb;
   nir_opt_load_store_vectorize(shader, &vec_opts);
   nir_opt_dce(shader);
   nir_validate_shader(shader, "after AGX2 texture lowering");
}

struct Agx2BufferEvaluator {
   static constexpr uint64_t DESC_ADDR = UINT64_C(0x20000);
   static constexpr uint64_t DATA_BASE = UINT64_C(0x40000000);

   using Value = std::array<uint64_t, NIR_MAX_VEC_COMPONENTS>;
   std::unordered_map<nir_def *, Value> values;
   Value output = {};
   nir_block *previous = nullptr;

   struct agx_texture_packed desc = {};
   struct agx_pbe_packed pbe_desc = {};
   struct agx_texture_gen10_packed gen10_desc = {};
   bool gen10 = false;
   uint32_t coord_input = 0;

   unsigned raw_reads = 0;
   uint64_t last_raw_addr = 0;
   unsigned tex_reads = 0;
   uint32_t last_tex_x = 0;
   uint32_t last_tex_y = 0;
   unsigned img_loads = 0;
   uint32_t last_img_load_x = 0;
   uint32_t last_img_load_y = 0;
   unsigned img_stores = 0;
   uint32_t last_img_store_x = 0;
   uint32_t last_img_store_y = 0;

   static uint32_t data_word(uint64_t word_index)
   {
      return uint32_t(word_index * UINT64_C(0x9e3779b1) + UINT64_C(0x13579bdf));
   }

   uint64_t scalar(nir_def *def, unsigned c = 0)
   {
      auto it = values.find(def);
      EXPECT_NE(it, values.end());
      return it == values.end() ? 0 : it->second[c];
   }

   uint64_t read_desc(uint64_t addr, unsigned bit_size)
   {
      EXPECT_GE(addr, DESC_ADDR);
      uint64_t off = addr - DESC_ADDR;
      unsigned bytes = bit_size / 8;
      if (gen10) {
         uint64_t v = 0;
         EXPECT_LE(off + bytes, sizeof(gen10_desc));
         if (off + bytes <= sizeof(gen10_desc))
            memcpy(&v, reinterpret_cast<const uint8_t *>(&gen10_desc) + off,
                   bytes);
         return v;
      }
      if (off + bytes <= sizeof(desc)) {
         uint64_t v = 0;
         memcpy(&v, reinterpret_cast<const uint8_t *>(&desc) + off, bytes);
         return v;
      }
      EXPECT_GE(off, AGX_TEXTURE_LENGTH);
      uint64_t pbe_off = off - AGX_TEXTURE_LENGTH;
      EXPECT_LE(pbe_off + bytes, sizeof(pbe_desc));
      uint64_t v = 0;
      if (pbe_off + bytes <= sizeof(pbe_desc))
         memcpy(&v, reinterpret_cast<const uint8_t *>(&pbe_desc) + pbe_off,
                bytes);
      return v;
   }

   void eval_instr(nir_instr *instr)
   {
      Value result = {};
      nir_def *def = nullptr;

      if (instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *c = nir_instr_as_load_const(instr);
         def = &c->def;
         for (unsigned i = 0; i < def->num_components; ++i)
            result[i] = nir_const_value_as_uint(c->value[i], def->bit_size);
      } else if (instr->type == nir_instr_type_alu) {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         def = &alu->def;
         for (unsigned c = 0; c < def->num_components; ++c) {
            auto src = [&](unsigned i) {
               return scalar(alu->src[i].src.ssa, alu->src[i].swizzle[c]);
            };
            switch (alu->op) {
            case nir_op_mov: result[c] = src(0); break;
            case nir_op_vec2:
            case nir_op_vec3:
            case nir_op_vec4:
               result[c] = scalar(alu->src[c].src.ssa, alu->src[c].swizzle[0]);
               break;
            case nir_op_iadd: result[c] = src(0) + src(1); break;
            case nir_op_isub: result[c] = src(0) - src(1); break;
            case nir_op_imul: result[c] = src(0) * src(1); break;
            case nir_op_udiv: result[c] = src(0) / src(1); break;
            case nir_op_umod: result[c] = src(0) % src(1); break;
            case nir_op_ishl: result[c] = src(0) << (src(1) & 63); break;
            case nir_op_ushr: result[c] = src(0) >> (src(1) & 63); break;
            case nir_op_iand: result[c] = src(0) & src(1); break;
            case nir_op_ior: result[c] = src(0) | src(1); break;
            case nir_op_ixor: result[c] = src(0) ^ src(1); break;
            case nir_op_inot: result[c] = ~src(0); break;
            case nir_op_ieq: result[c] = src(0) == src(1); break;
            case nir_op_ine: result[c] = src(0) != src(1); break;
            case nir_op_uge: result[c] = src(0) >= src(1); break;
            case nir_op_ult: result[c] = src(0) < src(1); break;
            case nir_op_bcsel: result[c] = src(0) ? src(1) : src(2); break;
            case nir_op_u2u8:
            case nir_op_u2u16:
            case nir_op_u2u32:
            case nir_op_u2u64:
               result[c] = src(0);
               break;
            case nir_op_ubitfield_extract: {
               unsigned off = unsigned(src(1)) & 63;
               unsigned bits = unsigned(src(2)) & 63;
               uint64_t mask = bits >= 64 ? ~UINT64_C(0) : ((UINT64_C(1) << bits) - 1);
               result[c] = (src(0) >> off) & mask;
               break;
            }
            case nir_op_pack_64_2x32_split:
               result[c] = (src(0) & 0xffffffffu) | ((src(1) & 0xffffffffu) << 32);
               break;
            case nir_op_pack_32_2x16_split:
               result[c] = (src(0) & 0xffffu) | ((src(1) & 0xffffu) << 16);
               break;
            case nir_op_unpack_64_2x32_split_x:
               result[c] = src(0) & 0xffffffffu;
               break;
            case nir_op_unpack_64_2x32_split_y:
               result[c] = (src(0) >> 32) & 0xffffffffu;
               break;
            default:
               ADD_FAILURE() << "Unhandled ALU op " << nir_op_infos[alu->op].name;
            }
         }
      } else if (instr->type == nir_instr_type_undef) {
         def = &nir_instr_as_undef(instr)->def;
      } else if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         def = &phi->def;
         bool found = false;
         nir_foreach_phi_src(s, phi) {
            if (s->pred == previous) {
               result = values.at(s->src.ssa);
               found = true;
            }
         }
         EXPECT_TRUE(found);
      } else if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         EXPECT_EQ(tex->op, nir_texop_txf);
         EXPECT_EQ(tex->sampler_dim, GLSL_SAMPLER_DIM_2D);
         int xy = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
         ASSERT_GE(xy, 0);
         nir_def *coords = tex->src[xy].src.ssa;
         last_tex_x = uint32_t(scalar(coords, 0));
         last_tex_y = uint32_t(scalar(coords, 1));
         ++tex_reads;
         def = &tex->def;
         result = {last_tex_x, last_tex_y, 0xdeadbeefu, 0xcafebabeu};
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         def = nir_intrinsic_infos[intr->intrinsic].has_dest ? &intr->def : nullptr;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_global_invocation_id:
            result[0] = coord_input;
            break;
         case nir_intrinsic_load_from_texture_handle_agx:
            result[0] = DESC_ADDR + scalar(intr->src[0].ssa);
            break;
         case nir_intrinsic_bindless_image_load:
            EXPECT_EQ(nir_intrinsic_image_dim(intr), GLSL_SAMPLER_DIM_2D);
            last_img_load_x = uint32_t(scalar(intr->src[1].ssa, 0));
            last_img_load_y = uint32_t(scalar(intr->src[1].ssa, 1));
            ++img_loads;
            result = {last_img_load_x, last_img_load_y, 0, 0};
            break;
         case nir_intrinsic_bindless_image_store:
            EXPECT_EQ(nir_intrinsic_image_dim(intr), GLSL_SAMPLER_DIM_2D);
            last_img_store_x = uint32_t(scalar(intr->src[1].ssa, 0));
            last_img_store_y = uint32_t(scalar(intr->src[1].ssa, 1));
            ++img_stores;
            break;
         case nir_intrinsic_fence_pbe_to_tex_agx:
         case nir_intrinsic_fence_mem_to_tex_agx:
            break;
         case nir_intrinsic_load_global_constant:
         case nir_intrinsic_load_global: {
            uint64_t addr = scalar(intr->src[0].ssa);
            if (addr >= DESC_ADDR &&
                addr < DESC_ADDR + AGX_TEXTURE_LENGTH + sizeof(pbe_desc)) {
               unsigned step = intr->def.bit_size / 8;
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  result[c] = read_desc(addr + c * step, intr->def.bit_size);
            } else {
               EXPECT_EQ(intr->def.bit_size, 32u);
               EXPECT_EQ(intr->def.num_components, 3u);
               EXPECT_EQ(nir_intrinsic_align_mul(intr), 4u);
               EXPECT_GE(addr, DATA_BASE);
               EXPECT_EQ((addr - DATA_BASE) % 4, 0u);
               last_raw_addr = addr;
               uint64_t word = (addr - DATA_BASE) / 4;
               for (unsigned c = 0; c < 3; ++c)
                  result[c] = data_word(word + c);
               ++raw_reads;
            }
            break;
         }
         case nir_intrinsic_store_global:
            output = values.at(intr->src[0].ssa);
            break;
         default:
            ADD_FAILURE() << "Unhandled intrinsic "
                          << nir_intrinsic_infos[intr->intrinsic].name;
         }
      } else {
         ADD_FAILURE() << "Unhandled instruction type " << instr->type;
      }

      if (def) {
         if (def->bit_size < 64) {
            uint64_t mask = (UINT64_C(1) << def->bit_size) - 1;
            for (unsigned c = 0; c < def->num_components; ++c)
               result[c] &= mask;
         }
         values[def] = result;
      }
   }

   void eval_list(struct exec_list *nodes)
   {
      foreach_list_typed(nir_cf_node, node, node, nodes) {
         if (node->type == nir_cf_node_block) {
            nir_block *block = nir_cf_node_as_block(node);
            nir_foreach_instr(instr, block)
               eval_instr(instr);
            previous = block;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            eval_list(scalar(nif->condition.ssa) ? &nif->then_list
                                                 : &nif->else_list);
         } else {
            ADD_FAILURE() << "Unexpected control flow";
         }
      }
   }
};

static void
pack_agx2_buffer_desc(struct agx_texture_packed *out,
                      enum agx_channels channels, uint64_t address,
                      uint32_t elements, uint32_t buffer_offset_sw,
                      uint32_t blocksize_B)
{
   struct AGX_TEXTURE tex = {AGX_TEXTURE_header};
   tex.dimension = AGX_TEXTURE_DIMENSION_2D;
   tex.layout = AGX_LAYOUT_LINEAR;
   tex.channels = channels;
   tex.type = AGX_TEXTURE_TYPE_UINT;
   tex.swizzle_r = AGX_CHANNEL_R;
   tex.swizzle_g = AGX_CHANNEL_G;
   tex.swizzle_b = AGX_CHANNEL_B;
   tex.swizzle_a = AGX_CHANNEL_1;
   tex.width = AGX_TEXTURE_BUFFER_WIDTH;
   uint32_t tail_el =
      channels == AGX_CHANNELS_R32G32B32_EMULATED ? 0 : buffer_offset_sw;
   tex.height = MAX2(DIV_ROUND_UP(elements + tail_el, AGX_TEXTURE_BUFFER_WIDTH), 1);
   tex.address = address;
   tex.buffer_size_sw = elements;
   tex.buffer_offset_sw = buffer_offset_sw;
   tex.depth = 1;
   tex.stride = AGX_TEXTURE_BUFFER_WIDTH * blocksize_B - 16;
   AGX_TEXTURE_pack(out->opaque, &tex);
}

TEST(Agx2TexelBuffer, Rgb32WordTailOffsetAndBounds)
{
   for (nir_alu_type dest_type : {nir_type_uint32, nir_type_float32}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_rgb32_texel_buffer");
      nir_def *coord =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_tex_instr *tex =
         build_buffer_fetch(&b, nir_imm_int(&b, 0), coord, dest_type);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x80000));
      lower_agx2_buffer_shader(b.shader);

      const uint32_t expected_alpha =
         dest_type == nir_type_float32 ? 0x3f800000u : 1u;

      /* Test all four 4-byte-aligned sub-16-byte offsets (0, 4, 8, 12). */
      for (uint32_t tail_B : {0u, 4u, 8u, 12u}) {
         const uint32_t elements = 8;
         for (uint32_t x : {0u, 1u, 7u, 8u, 100u, UINT32_MAX}) {
            SCOPED_TRACE(::testing::Message()
                         << "type=" << dest_type << " tail_B=" << tail_B
                         << " x=" << x);
            Agx2BufferEvaluator eval;
            pack_agx2_buffer_desc(&eval.desc,
                                  AGX_CHANNELS_R32G32B32_EMULATED,
                                  Agx2BufferEvaluator::DATA_BASE, elements,
                                  tail_B / 4, 12);
            eval.coord_input = x;
            eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);

            if (x < elements) {
               const uint64_t expected_addr =
                  Agx2BufferEvaluator::DATA_BASE + tail_B + uint64_t(x) * 12;
               const uint64_t word = (tail_B / 4) + uint64_t(x) * 3;
               EXPECT_EQ(eval.raw_reads, 1u);
               EXPECT_EQ(eval.tex_reads, 0u);
               EXPECT_EQ(eval.last_raw_addr, expected_addr);
               EXPECT_EQ(eval.output[0], Agx2BufferEvaluator::data_word(word));
               EXPECT_EQ(eval.output[1], Agx2BufferEvaluator::data_word(word + 1));
               EXPECT_EQ(eval.output[2], Agx2BufferEvaluator::data_word(word + 2));
               EXPECT_EQ(eval.output[3], expected_alpha);
            } else {
               EXPECT_EQ(eval.raw_reads, 0u);
               EXPECT_EQ(eval.tex_reads, 1u);
               EXPECT_EQ(eval.last_tex_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
               EXPECT_EQ(eval.last_tex_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
            }
         }

         /* Zero-element RGB32 view must treat x = 0 as OOB and never load. */
         Agx2BufferEvaluator eval;
         pack_agx2_buffer_desc(&eval.desc, AGX_CHANNELS_R32G32B32_EMULATED,
                               Agx2BufferEvaluator::DATA_BASE, 0, tail_B / 4, 12);
         eval.coord_input = 0;
         eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.raw_reads, 0u);
         EXPECT_EQ(eval.tex_reads, 1u);
         EXPECT_EQ(eval.last_tex_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_tex_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
      }

      ralloc_free(b.shader);
   }
}

/* As the OpenGL driver packs and lowers it on M5: the element count is in the
 * last word of the descriptor. */
TEST(Gen10TexelBuffer, Rgb32AddressAndBounds)
{
   for (nir_alu_type dest_type : {nir_type_uint32, nir_type_float32}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "gen10_rgb32_texel_buffer");
      nir_def *coord =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_tex_instr *tex =
         build_buffer_fetch(&b, nir_imm_int(&b, 0), coord, dest_type);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x80000));
      lower_agx2_buffer_shader(b.shader, 10 | AGX_NIR_TEXTURE_GENERATION_G18G);

      /* Both the lowest bits that an address can have, and high ones */
      for (uint64_t offset : {UINT64_C(0), UINT64_C(0x10), UINT64_C(0x30),
                              UINT64_C(0xabcdef01230)}) {
         const uint64_t address = Agx2BufferEvaluator::DATA_BASE + offset;
         const uint32_t elements = 8;
         for (uint32_t x : {0u, 1u, 7u, 8u, UINT32_MAX}) {
            SCOPED_TRACE(::testing::Message()
                         << "type=" << dest_type << " address=" << address
                         << " x=" << x);
            struct AGX_TEXTURE_GEN10 desc = {AGX_TEXTURE_GEN10_header};
            desc.dimension = AGX_TEXTURE_DIMENSION_2D;
            desc.layout = AGX_LAYOUT_LINEAR;
            desc.channels = AGX_CHANNELS_R32G32B32_EMULATED;
            desc.type = AGX_TEXTURE_TYPE_UINT;
            desc.swizzle_r = AGX_CHANNEL_R;
            desc.swizzle_g = AGX_CHANNEL_G;
            desc.swizzle_b = AGX_CHANNEL_B;
            desc.swizzle_a = AGX_CHANNEL_1;
            desc.width = AGX_TEXTURE_BUFFER_WIDTH;
            desc.height = 1;
            desc.address = address;
            desc.stride = AGX_TEXTURE_BUFFER_WIDTH * 12 - 16;
            desc.depth_linear = 1;

            Agx2BufferEvaluator eval;
            eval.gen10 = true;
            AGX_TEXTURE_GEN10_pack(eval.gen10_desc.opaque, &desc);
            eval.gen10_desc.opaque[AGX_GEN10_BUFFER_TEXTURE_SIZE_OFFSET / 4] =
               elements;
            eval.coord_input = x;
            eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);

            if (x < elements) {
               const uint64_t word = offset / 4 + uint64_t(x) * 3;
               EXPECT_EQ(eval.raw_reads, 1u);
               EXPECT_EQ(eval.tex_reads, 0u);
               EXPECT_EQ(eval.last_raw_addr, address + uint64_t(x) * 12);
               for (unsigned c = 0; c < 3; ++c)
                  EXPECT_EQ(eval.output[c],
                            Agx2BufferEvaluator::data_word(word + c));
               EXPECT_EQ(eval.output[3],
                         dest_type == nir_type_float32 ? 0x3f800000u : 1u);
            } else {
               EXPECT_EQ(eval.raw_reads, 0u);
               EXPECT_EQ(eval.tex_reads, 1u);
            }
         }
      }

      ralloc_free(b.shader);
   }
}

TEST(Agx2TexelBuffer, NonRgb32StillAppliesTailOffsetAndRowWrap)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_r32_texel_buffer");
   nir_def *coord = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_tex_instr *tex =
      build_buffer_fetch(&b, nir_imm_int(&b, 0), coord, nir_type_uint32);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x80000));
   lower_agx2_buffer_shader(b.shader);

   const uint32_t elements = AGX_TEXTURE_BUFFER_WIDTH;
   const uint32_t tail_el = 1;

   /* Valid last texel x = 16383 with tail_el = 1 wraps to (0, 1). */
   for (uint32_t x : {0u, 16382u, 16383u, 16384u, UINT32_MAX}) {
      Agx2BufferEvaluator eval;
      pack_agx2_buffer_desc(&eval.desc, AGX_CHANNELS_R32,
                            Agx2BufferEvaluator::DATA_BASE, elements, tail_el,
                            4);
      eval.coord_input = x;
      eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);

      EXPECT_EQ(eval.raw_reads, 0u);
      EXPECT_EQ(eval.tex_reads, 1u);
      if (x < elements) {
         uint32_t eff = x + tail_el;
         EXPECT_EQ(eval.last_tex_x, eff % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_tex_y, eff / AGX_TEXTURE_BUFFER_WIDTH);
      } else {
         EXPECT_EQ(eval.last_tex_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_tex_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
      }
   }

   /* Null descriptor (AGX_ZERO_PAGE_ADDRESS) reports size 0 -> OOB. */
   {
      Agx2BufferEvaluator eval;
      struct AGX_TEXTURE null_tex = {AGX_TEXTURE_header};
      null_tex.layout = AGX_LAYOUT_TWIDDLED;
      null_tex.channels = AGX_CHANNELS_R8;
      null_tex.type = AGX_TEXTURE_TYPE_UNORM;
      null_tex.address = AGX_ZERO_PAGE_ADDRESS;
      AGX_TEXTURE_pack(eval.desc.opaque, &null_tex);
      eval.coord_input = 0;
      eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(eval.raw_reads, 0u);
      EXPECT_EQ(eval.tex_reads, 1u);
      EXPECT_EQ(eval.last_tex_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
      EXPECT_EQ(eval.last_tex_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
   }

   ralloc_free(b.shader);
}

TEST(Agx2TexelBuffer, StorageTexelBufferLoadAndStoreBounds)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_storage_texel_buffer");
   nir_def *coord = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *val = nir_bindless_image_load(
      &b, 4, 32, zero, nir_pad_vec4(&b, coord), zero, zero,
      .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT);
   nir_bindless_image_store(
      &b, nir_imm_int(&b, AGX_TEXTURE_LENGTH),
      nir_pad_vec4(&b, coord), zero, val, zero,
      .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
      .src_type = nir_type_uint32);
   lower_agx2_buffer_shader(b.shader);

   const uint32_t elements = 100000;
   const uint32_t load_tail_el = 3;
   const uint32_t store_tail_el = 5;

   /* Large view (> 0xFFF0 = 65520 elements): OOB must remap to -1 ->
    * (16383, 262143) after adding the descriptor's tail offset, never to
    * 0xFFF0 (which lies in bounds at row 3) and never wrapping -1 + tail back
    * into the view. Use distinct tail offsets for texture vs PBE so a store
    * reading the wrong descriptor's tail fails. */
   for (uint32_t x : {0u, 65520u, elements - 1, elements, UINT32_MAX}) {
      Agx2BufferEvaluator eval;
      pack_agx2_buffer_desc(&eval.desc, AGX_CHANNELS_R32,
                            Agx2BufferEvaluator::DATA_BASE, elements,
                            load_tail_el, 4);
      struct AGX_PBE pbe = {AGX_PBE_header};
      pbe.dimension = AGX_TEXTURE_DIMENSION_2D;
      pbe.layout = AGX_LAYOUT_LINEAR;
      pbe.channels = AGX_CHANNELS_R32;
      pbe.type = AGX_TEXTURE_TYPE_UINT;
      pbe.buffer = Agx2BufferEvaluator::DATA_BASE;
      pbe.buffer_offset_sw = store_tail_el;
      pbe.width = AGX_TEXTURE_BUFFER_WIDTH;
      pbe.height =
         DIV_ROUND_UP(elements + store_tail_el, AGX_TEXTURE_BUFFER_WIDTH);
      pbe.stride = AGX_TEXTURE_BUFFER_WIDTH * 4 - 4;
      pbe.layers = 1;
      pbe.levels = 1;
      AGX_PBE_pack(eval.pbe_desc.opaque, &pbe);

      eval.coord_input = x;
      eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);

      EXPECT_EQ(eval.img_loads, 1u);
      EXPECT_EQ(eval.img_stores, 1u);
      if (x < elements) {
         uint32_t load_eff = x + load_tail_el;
         uint32_t store_eff = x + store_tail_el;
         EXPECT_EQ(eval.last_img_load_x, load_eff % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_img_load_y, load_eff / AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_img_store_x, store_eff % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_img_store_y, store_eff / AGX_TEXTURE_BUFFER_WIDTH);
      } else {
         EXPECT_EQ(eval.last_img_load_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_img_load_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_img_store_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
         EXPECT_EQ(eval.last_img_store_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
      }
   }

   /* Null descriptor (AGX_ZERO_PAGE_ADDRESS) reports size 0 -> OOB for both
    * load and store. */
   {
      Agx2BufferEvaluator eval;
      struct AGX_TEXTURE null_tex = {AGX_TEXTURE_header};
      null_tex.layout = AGX_LAYOUT_TWIDDLED;
      null_tex.channels = AGX_CHANNELS_R8;
      null_tex.type = AGX_TEXTURE_TYPE_UNORM;
      null_tex.address = AGX_ZERO_PAGE_ADDRESS;
      AGX_TEXTURE_pack(eval.desc.opaque, &null_tex);
      eval.coord_input = 0;
      eval.eval_list(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(eval.img_loads, 1u);
      EXPECT_EQ(eval.img_stores, 1u);
      EXPECT_EQ(eval.last_img_load_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
      EXPECT_EQ(eval.last_img_load_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
      EXPECT_EQ(eval.last_img_store_x, UINT32_MAX % AGX_TEXTURE_BUFFER_WIDTH);
      EXPECT_EQ(eval.last_img_store_y, UINT32_MAX / AGX_TEXTURE_BUFFER_WIDTH);
   }

   ralloc_free(b.shader);

   /* ACCESS_IN_BOUNDS on an AGX2 store must skip the bounds check while still
    * applying the PBE software tail offset (distinct from the texture tail). */
   {
      nir_builder ib = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "agx2_image_buffer_in_bounds");
      nir_def *coord = nir_channel(&ib, nir_load_global_invocation_id(&ib, 32), 0);
      nir_def *zero = nir_imm_int(&ib, 0);
      nir_bindless_image_store(
         &ib, nir_imm_int(&ib, AGX_TEXTURE_LENGTH),
         nir_pad_vec4(&ib, coord), zero, nir_imm_ivec4(&ib, 7, 0, 0, 0), zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
         .access = ACCESS_IN_BOUNDS, .src_type = nir_type_uint32);
      lower_agx2_buffer_shader(ib.shader);

      Agx2BufferEvaluator eval;
      pack_agx2_buffer_desc(&eval.desc, AGX_CHANNELS_R32,
                            Agx2BufferEvaluator::DATA_BASE, elements,
                            load_tail_el, 4);

      struct AGX_PBE pbe = {AGX_PBE_header};
      pbe.dimension = AGX_TEXTURE_DIMENSION_2D;
      pbe.layout = AGX_LAYOUT_LINEAR;
      pbe.channels = AGX_CHANNELS_R32;
      pbe.type = AGX_TEXTURE_TYPE_UINT;
      pbe.buffer = Agx2BufferEvaluator::DATA_BASE;
      pbe.buffer_offset_sw = store_tail_el;
      pbe.width = AGX_TEXTURE_BUFFER_WIDTH;
      pbe.height =
         DIV_ROUND_UP(elements + store_tail_el, AGX_TEXTURE_BUFFER_WIDTH);
      pbe.stride = AGX_TEXTURE_BUFFER_WIDTH * 4 - 4;
      pbe.layers = 1;
      pbe.levels = 1;
      AGX_PBE_pack(eval.pbe_desc.opaque, &pbe);

      eval.coord_input = elements;
      eval.eval_list(&nir_shader_get_entrypoint(ib.shader)->body);
      EXPECT_EQ(eval.img_stores, 1u);
      uint32_t store_eff = elements + store_tail_el;
      EXPECT_EQ(eval.last_img_store_x, store_eff % AGX_TEXTURE_BUFFER_WIDTH);
      EXPECT_EQ(eval.last_img_store_y, store_eff / AGX_TEXTURE_BUFFER_WIDTH);
      ralloc_free(ib.shader);
   }
}

namespace {

struct LayerLowerCounts {
   unsigned fround_even = 0;
   unsigned f2u32 = 0;
   unsigned u2f32 = 0;
   unsigned i2f32 = 0;
   unsigned b2f32 = 0;
   unsigned b2i32 = 0;
   unsigned imax_zero = 0;
   unsigned umin_65535 = 0;
};

LayerLowerCounts
count_layer_ops(nir_shader *shader)
{
   LayerLowerCounts c;
   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu)
            continue;
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         switch (alu->op) {
         case nir_op_fround_even:
            c.fround_even++;
            break;
         case nir_op_f2u32:
            c.f2u32++;
            break;
         case nir_op_u2f32:
            c.u2f32++;
            break;
         case nir_op_i2f32:
            c.i2f32++;
            break;
         case nir_op_b2f32:
            c.b2f32++;
            break;
         case nir_op_b2i32:
            if (!nir_src_is_const(alu->src[0].src))
               c.b2i32++;
            break;
         case nir_op_imax:
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(alu->src[s].src) &&
                   nir_src_as_int(alu->src[s].src) == 0)
                  c.imax_zero++;
            }
            break;
         case nir_op_umin:
            for (unsigned s = 0; s < 2; ++s) {
               if (nir_src_is_const(alu->src[s].src) &&
                   nir_src_as_uint(alu->src[s].src) == 65535u)
                  c.umin_65535++;
            }
            break;
         default:
            break;
         }
      }
   }
   return c;
}

enum ArrayLayerKind {
   LAYER_B2F32,
   LAYER_U2F32_U16,
   LAYER_U2F32_BOUNDED_U16,
   LAYER_U2F32_BOUNDED_24,
   LAYER_U2F32_UNBOUNDED,
   LAYER_I2F32_NONNEG_U16,
   LAYER_I2F32_I16,
   LAYER_I2F32_UNBOUNDED,
   LAYER_FROUND_U2F32_BOUNDED,
   LAYER_FRACTIONAL_FLOAT,
   LAYER_U2F32_U64,
};

nir_shader *
build_sampled_array_layer_shader(ArrayLayerKind kind)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "array_layer_lower");
   b.shader->info.workgroup_size[0] = 8;
   b.shader->info.workgroup_size[1] = 8;
   b.shader->info.workgroup_size[2] = 1;
   b.shader->info.num_ubos = 1;

   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *x = nir_channel(&b, gid, 0);
   nir_def *u = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                             .align_mul = 4, .range_base = 0, .range = 64);
   nir_def *v = nir_load_ubo(&b, 1, 32, nir_imm_int(&b, 0), nir_imm_int(&b, 4),
                             .align_mul = 4, .range_base = 0, .range = 64);

   nir_def *layer_f = NULL;
   switch (kind) {
   case LAYER_B2F32:
      layer_f = nir_b2f32(&b, nir_ine_imm(&b, x, 0));
      break;
   case LAYER_U2F32_U16:
      layer_f = nir_u2f32(&b, nir_u2u16(&b, x));
      break;
   case LAYER_U2F32_BOUNDED_U16:
      layer_f = nir_u2f32(&b, nir_iand_imm(&b, x, 0x3ffu));
      break;
   case LAYER_U2F32_BOUNDED_24:
      layer_f = nir_u2f32(&b, nir_iand_imm(&b, x, 0xffffffu));
      break;
   case LAYER_U2F32_UNBOUNDED:
      layer_f = nir_u2f32(&b, x);
      break;
   case LAYER_I2F32_NONNEG_U16:
      layer_f = nir_i2f32(&b, nir_iand_imm(&b, x, 0xffu));
      break;
   case LAYER_I2F32_I16:
      layer_f = nir_i2f32(&b, nir_i2i16(&b, x));
      break;
   case LAYER_I2F32_UNBOUNDED:
      layer_f = nir_i2f32(&b, x);
      break;
   case LAYER_FROUND_U2F32_BOUNDED:
      layer_f = nir_fround_even(&b, nir_u2f32(&b, nir_iand_imm(&b, x, 0x3ffu)));
      break;
   case LAYER_FRACTIONAL_FLOAT:
      layer_f = nir_fadd_imm(&b, u, 0.5f);
      break;
   case LAYER_U2F32_U64:
      layer_f = nir_u2f32(&b, nir_load_ubo(&b, 1, 64, nir_imm_int(&b, 0),
                                           nir_imm_int(&b, 16), .align_mul = 8,
                                           .range_base = 0, .range = 64));
      break;
   }

   nir_def *coord = nir_vec3(&b, u, v, layer_f);
   nir_def *tex_h =
      nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 0);
   nir_def *smp_h = nir_bindless_sampler_agx(
      &b, nir_imm_int(&b, 32), nir_imm_intN_t(&b, 28, 16), .desc_set = 0);

   nir_tex_instr *tex = nir_tex_instr_create(b.shader, 4);
   tex->op = nir_texop_txl;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->is_array = true;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 3;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_float(&b, 0.0f));
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[3] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, smp_h);
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(&b, &tex->instr);

   nir_store_scratch(&b, &tex->def, nir_imm_int(&b, 0), .align_mul = 16,
                     .write_mask = 0xf);
   return b.shader;
}

} /* namespace */

TEST(TextureLayerLowering, IntegerArrayLayerRoundTripElimination)
{
   for (unsigned gen : {7u, 9u, 10u}) {
      const bool skip_clamp = gen >= 9u;

      auto run = [&](ArrayLayerKind kind) {
         nir_shader *s = build_sampled_array_layer_shader(kind);
         nir_validate_shader(s, "before array layer lower");
         EXPECT_TRUE(agx_nir_lower_texture_for_generation(s, gen));
         nir_opt_copy_prop(s);
         nir_opt_constant_folding(s);
         nir_opt_dce(s);
         nir_validate_shader(s, "after array layer lower");
         LayerLowerCounts counts = count_layer_ops(s);
         ralloc_free(s);
         return counts;
      };

      /* b2f32 -> b2i32 with zero float round-trip on all generations. */
      {
         LayerLowerCounts c = run(LAYER_B2F32);
         EXPECT_EQ(c.fround_even, 0u) << "gen=" << gen;
         EXPECT_EQ(c.f2u32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.b2f32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.b2i32, 1u) << "gen=" << gen;
         EXPECT_EQ(c.umin_65535, 0u) << "gen=" << gen;
      }

      /* u2f32 of 16-bit or <=65535-bounded 32-bit -> zero float ops, zero umin 65535. */
      for (ArrayLayerKind kind :
           {LAYER_U2F32_U16, LAYER_U2F32_BOUNDED_U16,
            LAYER_FROUND_U2F32_BOUNDED}) {
         LayerLowerCounts c = run(kind);
         EXPECT_EQ(c.fround_even, 0u) << "gen=" << gen << " kind=" << kind;
         EXPECT_EQ(c.f2u32, 0u) << "gen=" << gen << " kind=" << kind;
         EXPECT_EQ(c.u2f32, 0u) << "gen=" << gen << " kind=" << kind;
         EXPECT_EQ(c.umin_65535, 0u) << "gen=" << gen << " kind=" << kind;
      }

      /* u2f32 bounded <= 2^24 (> 65535): zero float ops on all gens; Gen9/10
       * keep integer umin(..., 65535). */
      {
         LayerLowerCounts c = run(LAYER_U2F32_BOUNDED_24);
         EXPECT_EQ(c.fround_even, 0u) << "gen=" << gen;
         EXPECT_EQ(c.f2u32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.u2f32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.umin_65535, skip_clamp ? 1u : 0u) << "gen=" << gen;
      }

      /* Unbounded 32-bit u2f32: Gen9/10 lower to umin(x, 65535); AGX2 keeps
       * the float conversion because > 2^24 is not exact in float32. */
      {
         LayerLowerCounts c = run(LAYER_U2F32_UNBOUNDED);
         EXPECT_EQ(c.fround_even, skip_clamp ? 0u : 1u) << "gen=" << gen;
         EXPECT_EQ(c.f2u32, skip_clamp ? 0u : 1u) << "gen=" << gen;
         EXPECT_EQ(c.umin_65535, skip_clamp ? 1u : 0u) << "gen=" << gen;
      }

      /* Non-negative bounded i2f32 -> zero float ops, zero imax, zero umin 65535. */
      {
         LayerLowerCounts c = run(LAYER_I2F32_NONNEG_U16);
         EXPECT_EQ(c.fround_even, 0u) << "gen=" << gen;
         EXPECT_EQ(c.f2u32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.i2f32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.imax_zero, 0u) << "gen=" << gen;
         EXPECT_EQ(c.umin_65535, 0u) << "gen=" << gen;
      }

      /* Signed 16-bit i2f32 -> imax(i2i32(x), 0) on all gens, no umin 65535. */
      {
         LayerLowerCounts c = run(LAYER_I2F32_I16);
         EXPECT_EQ(c.fround_even, 0u) << "gen=" << gen;
         EXPECT_EQ(c.f2u32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.i2f32, 0u) << "gen=" << gen;
         EXPECT_EQ(c.imax_zero, 1u) << "gen=" << gen;
         EXPECT_EQ(c.umin_65535, 0u) << "gen=" << gen;
      }

      /* Unbounded signed 32-bit i2f32: Gen9/10 emit umin(imax(x, 0), 65535);
       * AGX2 keeps the float path. */
      {
         LayerLowerCounts c = run(LAYER_I2F32_UNBOUNDED);
         EXPECT_EQ(c.fround_even, skip_clamp ? 0u : 1u) << "gen=" << gen;
         EXPECT_EQ(c.f2u32, skip_clamp ? 0u : 1u) << "gen=" << gen;
         EXPECT_EQ(c.imax_zero, skip_clamp ? 1u : 0u) << "gen=" << gen;
         EXPECT_EQ(c.umin_65535, skip_clamp ? 1u : 0u) << "gen=" << gen;
      }

      /* Negative controls: fractional float and 64-bit u2f32 stay on float path. */
      for (ArrayLayerKind kind : {LAYER_FRACTIONAL_FLOAT, LAYER_U2F32_U64}) {
         LayerLowerCounts c = run(kind);
         EXPECT_EQ(c.fround_even, 1u) << "gen=" << gen << " kind=" << kind;
         EXPECT_EQ(c.f2u32, 1u) << "gen=" << gen << " kind=" << kind;
      }
   }
}

TEST(TextureLayerLowering, BoundedHwTxfAndImageLoadElideU16Saturation)
{
   /* 1. Bounded 2D-array txf (gid.z with wg_size.z == 1 -> <= 65534, masked
    *    LOD <= 15) elides both umin(..., 65535) saturations; unbounded layer
    *    and LOD retain both. */
   for (bool bounded : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "txf_bounded_sat");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = bounded ? 1 : 2;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 64), .desc_set = 0);
      nir_def *lod =
         bounded ? nir_iand_imm(&b, nir_channel(&b, gid, 0), 15)
                 : nir_channel(&b, gid, 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->is_array = true;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 3;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, gid);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_scratch(&b, &tex->def, nir_imm_int(&b, 0), .align_mul = 16,
                        .write_mask = 0xf);

      EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
         b.shader, 10 | AGX_NIR_TEXTURE_HW_TXF_BOUNDS, false, 0, false));
      nir_validate_shader(b.shader, "after bounded txf lower");
      LayerLowerCounts c = count_layer_ops(b.shader);
      EXPECT_EQ(c.umin_65535, bounded ? 0u : 2u) << "bounded=" << bounded;
      ralloc_free(b.shader);
   }

   /* 2. Bounded 2D_MS_ARRAY txf_ms (sample <= 7, layer <= 255) elides both
    *    saturations; unbounded keeps both. */
   for (bool bounded : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "txf_ms_bounded_sat");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *layer = bounded ? nir_iand_imm(&b, x, 255) : x;
      nir_def *sample = bounded ? nir_iand_imm(&b, x, 7) : x;
      nir_def *coord = nir_vec3(&b, x, nir_channel(&b, gid, 1), layer);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 64), .desc_set = 0);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txf_ms;
      tex->sampler_dim = GLSL_SAMPLER_DIM_MS;
      tex->is_array = true;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 3;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
      tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_ms_index, sample);
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_scratch(&b, &tex->def, nir_imm_int(&b, 0), .align_mul = 16,
                        .write_mask = 0xf);

      EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
         b.shader, 10 | AGX_NIR_TEXTURE_HW_TXF_BOUNDS, false, 0, false));
      nir_validate_shader(b.shader, "after bounded txf_ms lower");
      LayerLowerCounts c = count_layer_ops(b.shader);
      EXPECT_EQ(c.umin_65535, bounded ? 0u : 2u) << "bounded=" << bounded;
      ralloc_free(b.shader);
   }

   /* 3. Gen10 robust bindless_image_load on 2D array: bounded layer (<= 65535)
    *    elides umin(..., 65535); unbounded 32-bit layer keeps it. */
   for (bool bounded : {true, false}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "img_load_bounded_sat");
      b.shader->info.workgroup_size[0] = 8;
      b.shader->info.workgroup_size[1] = 8;
      b.shader->info.workgroup_size[2] = 1;

      nir_def *gid = nir_load_global_invocation_id(&b, 32);
      nir_def *x = nir_channel(&b, gid, 0);
      nir_def *layer = bounded ? nir_iand_imm(&b, x, 0x3ffu) : x;
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *coord = nir_vec4(&b, x, nir_channel(&b, gid, 1), layer, zero);
      nir_def *handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
      nir_def *load = nir_bindless_image_load(
         &b, 4, 32, handle, coord, zero, nir_imm_intN_t(&b, 0, 16),
         .image_dim = GLSL_SAMPLER_DIM_2D, .image_array = true,
         .format = PIPE_FORMAT_R32_FLOAT, .dest_type = nir_type_float32);
      nir_store_scratch(&b, load, zero, .align_mul = 16, .write_mask = 0xf);

      EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
         b.shader, 10 | AGX_NIR_TEXTURE_HW_TXF_BOUNDS, true, 0, false));
      nir_validate_shader(b.shader, "after bounded image_load lower");
      LayerLowerCounts c = count_layer_ops(b.shader);
      EXPECT_EQ(c.umin_65535, bounded ? 0u : 1u) << "bounded=" << bounded;
      ralloc_free(b.shader);
   }
}
