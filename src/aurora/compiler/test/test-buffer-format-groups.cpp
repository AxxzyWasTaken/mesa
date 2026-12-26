#include <algorithm>
#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>
#include <gtest/gtest.h>
#include "agx_test.h"
extern "C" {
#include "agx_nir.h"
#include "agx_nir_texture.h"
#include "aurora/layout/layout.h"
#include "aurora/lib/agx_abi.h"
}

static nir_tex_instr *
buffer_fetch(nir_builder *b, nir_def *handle, nir_def *coord,
             nir_def *lod, nir_alu_type type = nir_type_uint32,
             bool sparse = false, unsigned bit_size = 32)
{
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
   tex->dest_type = type;
   tex->coord_components = 1;
   tex->is_sparse = sparse;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, lod);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
   nir_def_init(&tex->instr, &tex->def, sparse ? 5 : 4, bit_size);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

static bool
is_metadata(nir_def *def, unsigned offset)
{
   nir_intrinsic_instr *load = nir_src_as_intrinsic(nir_src_for_ssa(def));
   if (!load || load->intrinsic != nir_intrinsic_load_global_constant)
      return false;
   nir_scalar addr = nir_scalar_chase_movs(nir_get_scalar(load->src[0].ssa, 0));
   if (!nir_scalar_is_alu(addr) || nir_scalar_alu_op(addr) != nir_op_iadd)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      nir_scalar value = nir_scalar_chase_alu_src(addr, i);
      if (nir_scalar_is_const(value) && nir_scalar_as_uint(value) == offset)
         return true;
   }
   return false;
}

static bool
is_format_choice(nir_if *nif)
{
   nir_alu_instr *cond = nir_src_as_alu(nif->condition);
   if (!cond || (cond->op != nir_op_ine && cond->op != nir_op_ieq))
      return false;
   int meta_src = -1;
   if (is_metadata(cond->src[0].src.ssa, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET))
      meta_src = 0;
   else if (is_metadata(cond->src[1].src.ssa, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET))
      meta_src = 1;
   if (meta_src < 0)
      return false;
   nir_scalar imm = nir_scalar_resolved(cond->src[1 - meta_src].src.ssa, 0);
   if (!nir_scalar_is_const(imm))
      return false;
   uint64_t val = nir_scalar_as_uint(imm);
   return (cond->op == nir_op_ine && val == AGX_G17P_BUFFER_TEXTURE_RAW_NONE) ||
          (cond->op == nir_op_ieq && val == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32);
}

static std::vector<nir_if *>
format_choices(nir_shader *shader)
{
   std::vector<nir_if *> result;
   nir_foreach_function_impl(impl, shader) {
      nir_foreach_block(block, impl) {
         nir_if *nif = nir_block_get_following_if(block);
         if (nif && is_format_choice(nif))
            result.push_back(nif);
      }
   }
   return result;
}

static unsigned
count_path(struct exec_list *list, bool raw)
{
   unsigned count = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count += count_path(&nif->then_list, raw);
         count += count_path(&nif->else_list, raw);
      } else if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (raw && instr->type == nir_instr_type_intrinsic) {
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               count += intr->intrinsic == nir_intrinsic_load_global_constant &&
                        intr->def.num_components == 3;
            } else if (!raw && instr->type == nir_instr_type_tex) {
               count += nir_instr_as_tex(instr)->op == nir_texop_txf;
            }
         }
      }
   }
   return count;
}

static void
lower_buffer_shader(nir_shader *shader, bool sparse_feature = false,
                    bool no_long_buffer = false)
{
   nir_validate_shader(shader, "before buffer format groups");
   unsigned gen = 9 | (no_long_buffer ? AGX_NIR_TEXTURE_NO_LONG_BUFFER : 0u);
   EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
      shader, gen, false, 0, sparse_feature));
   bool progress;
   do {
      progress = nir_opt_constant_folding(shader);
      progress |= nir_opt_algebraic(shader);
      progress |= nir_opt_dead_cf(shader);
      progress |= nir_opt_dce(shader);
   } while (progress);
   nir_validate_shader(shader, "after buffer format groups");
}

struct BufferGraphEvaluator {
   using Value = std::array<uint64_t, NIR_MAX_VEC_COMPONENTS>;
   std::unordered_map<nir_def *, Value> values;
   std::vector<Value> outputs;
   nir_block *previous = nullptr;
   uint32_t index, elements, tail;
   uint32_t rgb32 = 0;
   /* The view's residency word, and the map it names: its header, then one
    * word for the first 32 pages (plus optional extra bitmap words). */
   static constexpr uint64_t map_address = UINT64_C(0x40000000);
   uint32_t sparse = 0, bound_pages = 0;
   uint32_t map_page_count = 32;
   uint64_t map_resource_base = UINT64_C(0x100000);
   uint64_t view_base = UINT64_C(0x100000);
   std::unordered_map<uint32_t, uint32_t> extra_bitmap_words;
   bool use_handle_offset = false;
   unsigned map_reads = 0;
   unsigned tail_reads = 0;
   unsigned raw_reads = 0, rgba_reads = 0, texture_reads = 0;
   unsigned storage_raw_reads = 0, storage_raw_writes = 0, pbe_stores = 0;
   unsigned mem_fences = 0, pbe_fences = 0, global_atomics = 0;
   unsigned mem_fences_before_tex_or_pbe = 0;
   std::unordered_map<uint64_t, uint32_t> raw_mem;
   std::vector<std::string> events;

   static uint32_t raw_word(uint64_t word)
   {
      return uint32_t(word * UINT64_C(0x9e3779b1) + UINT64_C(0x12345f67));
   }

   static uint32_t texture_word(uint32_t coord, unsigned component)
   {
      return coord == UINT32_MAX ? 0u :
         uint32_t(coord * 0x85ebca6bu + component * 0xc2b2ae35u + 0x456789abu);
   }

   uint64_t scalar(nir_def *def, unsigned component = 0)
   {
      auto it = values.find(def);
      EXPECT_NE(it, values.end());
      return it == values.end() ? 0 : it->second[component];
   }

   void instruction(nir_instr *instr)
   {
      Value result = {};
      nir_def *def = nullptr;
      if (instr->type == nir_instr_type_load_const) {
         nir_load_const_instr *constant = nir_instr_as_load_const(instr);
         def = &constant->def;
         for (unsigned c = 0; c < def->num_components; ++c)
            result[c] = nir_const_value_as_uint(constant->value[c], def->bit_size);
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
            case nir_op_vec5: result[c] = scalar(alu->src[c].src.ssa,
                                                    alu->src[c].swizzle[0]); break;
            case nir_op_iadd: result[c] = src(0) + src(1); break;
            case nir_op_isub: result[c] = src(0) - src(1); break;
            case nir_op_ineg: result[c] = -src(0); break;
            case nir_op_imul: result[c] = src(0) * src(1); break;
            case nir_op_umul_2x32_64:
               result[c] = uint64_t(uint32_t(src(0))) * uint64_t(uint32_t(src(1)));
               break;
            case nir_op_pack_64_2x32_split:
               result[c] = uint64_t(uint32_t(src(0))) |
                           (uint64_t(uint32_t(src(1))) << 32);
               break;
            case nir_op_pack_64_2x32:
               result[c] = uint64_t(uint32_t(scalar(alu->src[0].src.ssa, 0))) |
                           (uint64_t(uint32_t(scalar(alu->src[0].src.ssa, 1))) << 32);
               break;
            case nir_op_umax: result[c] = std::max(src(0), src(1)); break;
            case nir_op_umin: result[c] = std::min(src(0), src(1)); break;
            case nir_op_usub_sat: result[c] = src(0) > src(1) ? src(0) - src(1) : 0; break;
            case nir_op_ult: result[c] = src(0) < src(1); break;
            case nir_op_ishl:
               result[c] = src(0) << (src(1) & (def->bit_size - 1));
               break;
            case nir_op_ushr:
               result[c] = src(0) >> (src(1) & (def->bit_size - 1));
               break;
            case nir_op_udiv: result[c] = src(0) / src(1); break;
            case nir_op_umod: result[c] = src(0) % src(1); break;
            case nir_op_u2u16:
            case nir_op_i2i16: result[c] = src(0) & 0xffffu; break;
            case nir_op_extract_u16:
               result[c] = (src(0) >> (16 * src(1))) & 0xffffu;
               break;
            case nir_op_b2f32: result[c] = src(0) ? 0x3f800000u : 0u; break;
            case nir_op_b2i32:
            case nir_op_u2u32:
            case nir_op_u2u64: result[c] = src(0); break;
            case nir_op_uge: result[c] = src(0) >= src(1); break;
            case nir_op_ieq: result[c] = src(0) == src(1); break;
            case nir_op_ine: result[c] = src(0) != src(1); break;
            case nir_op_iand: result[c] = src(0) & src(1); break;
            case nir_op_ior: result[c] = src(0) | src(1); break;
            case nir_op_ixor: result[c] = src(0) ^ src(1); break;
            case nir_op_inot: result[c] = ~src(0); break;
            case nir_op_bcsel: result[c] = src(0) ? src(1) : src(2); break;
            default: ADD_FAILURE() << "Unhandled ALU " << nir_op_infos[alu->op].name;
            }
         }
      } else if (instr->type == nir_instr_type_phi) {
         nir_phi_instr *phi = nir_instr_as_phi(instr);
         def = &phi->def;
         bool found = false;
         nir_foreach_phi_src(src, phi) {
            if (src->pred == previous) {
               result = values.at(src->src.ssa);
               found = true;
            }
         }
         EXPECT_TRUE(found);
      } else if (instr->type == nir_instr_type_tex) {
         nir_tex_instr *tex = nir_instr_as_tex(instr);
         EXPECT_EQ(tex->op, nir_texop_txf);
         int xy = nir_tex_instr_src_index(tex, nir_tex_src_backend1);
         EXPECT_GE(xy, 0);
         if (xy < 0)
            return;
         nir_def *coords = tex->src[xy].src.ssa;
         uint32_t coord = uint32_t(scalar(coords, 0) +
                                  scalar(coords, 1) * AGX_TEXTURE_BUFFER_WIDTH);
         def = &tex->def;
         uint64_t mask = def->bit_size == 16 ? 0xffffu : UINT64_C(0xffffffff);
         for (unsigned c = 0; c < def->num_components; ++c)
            result[c] = texture_word(coord, c) & mask;
         ++texture_reads;
         events.push_back("txf");
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         def = nir_intrinsic_infos[intr->intrinsic].has_dest ? &intr->def : nullptr;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_global_invocation_id:
            result[0] = index;
            break;
         case nir_intrinsic_load_from_texture_handle_agx:
            result[0] =
               0x10000 + (use_handle_offset ? scalar(intr->src[0].ssa) : 0);
            break;
         case nir_intrinsic_load_sysval_agx:
            result[0] = 0x10000;
            break;
         case nir_intrinsic_load_vertex_id:
            result[0] = index;
            break;
         case nir_intrinsic_bindless_image_load:
         case nir_intrinsic_bindless_image_sparse_load: {
            const uint32_t coord =
               uint32_t(scalar(intr->src[1].ssa, 0) +
                        scalar(intr->src[1].ssa, 1) * AGX_TEXTURE_BUFFER_WIDTH);
            for (unsigned c = 0; c < 4; ++c)
               result[c] = texture_word(coord, c);
            /* The hardware does not know the buffer's residency. */
            if (intr->intrinsic == nir_intrinsic_bindless_image_sparse_load)
               result[4] = 0xdead;
            ++texture_reads;
            events.push_back("img_load");
            break;
         }
         case nir_intrinsic_bindless_image_store:
            ++pbe_stores;
            events.push_back("img_store");
            break;
         case nir_intrinsic_fence_mem_to_tex_agx:
            ++mem_fences;
            events.push_back("fence_mem");
            break;
         case nir_intrinsic_fence_pbe_to_tex_agx:
            ++pbe_fences;
            events.push_back("fence_pbe");
            break;
         case nir_intrinsic_global_atomic:
            ++global_atomics;
            result[0] = 42;
            events.push_back("atomic");
            break;
         case nir_intrinsic_load_global: {
            uint64_t addr = scalar(intr->src[0].ssa);
            EXPECT_GE(addr, view_base);
            EXPECT_FALSE(addr >= UINT64_C(0x200000) && addr < UINT64_C(0x400000));
            uint64_t word = (addr - view_base) / 4;
            for (unsigned c = 0; c < intr->def.num_components; ++c) {
               auto it = raw_mem.find(word + c);
               result[c] = it != raw_mem.end() ? it->second : raw_word(word + c);
            }
            ++storage_raw_reads;
            events.push_back("raw_load");
            break;
         }
         case nir_intrinsic_load_texture_handle_agx:
         case nir_intrinsic_bindless_image_agx:
            result[0] = scalar(intr->src[0].ssa);
            break;
         case nir_intrinsic_load_global_constant: {
            uint64_t addr = scalar(intr->src[0].ssa);
            if (addr == AGX_ZERO_PAGE_ADDRESS) {
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  result[c] = 0;
               ++rgba_reads;
            } else if (addr >= map_address &&
                       addr < map_address + UINT64_C(0x10000000)) {
               EXPECT_NE(sparse, 0u) << "read a map that does not exist";
               const uint64_t off = addr - map_address;
               if (off == AGX_SPARSE_BUFFER_MAP_RESOURCE_BASE_OFFSET) {
                  result[0] = map_resource_base;
               } else if (off == AGX_SPARSE_BUFFER_MAP_PAGE_COUNT_OFFSET) {
                  result[0] = map_page_count;
               } else if (off >= AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET &&
                          ((off - AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET) & 3u) == 0) {
                  uint32_t widx =
                     uint32_t((off - AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET) / 4);
                  if (widx == 0) {
                     result[0] = bound_pages;
                  } else {
                     auto it = extra_bitmap_words.find(widx);
                     result[0] = it != extra_bitmap_words.end() ? it->second : 0u;
                  }
                  ++map_reads;
               } else {
                  ADD_FAILURE() << "Unexpected map read " << addr;
               }
            } else if (addr >= view_base) {
               uint64_t word = (addr - view_base) / 4;
               EXPECT_GT(elements, 0u) << "raw read on empty buffer view";
               unsigned raw_comps = 0;
               if (rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ||
                   rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32)
                  raw_comps = 1;
               else if (rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ||
                        rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32)
                  raw_comps = 2;
               else if (rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32)
                  raw_comps = 3;
               else if (rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ||
                        rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32)
                  raw_comps = 4;
               for (unsigned c = 0; c < intr->def.num_components; ++c) {
                  if (raw_comps) {
                     EXPECT_LT(word + c, uint64_t(elements) * raw_comps)
                        << "out-of-bounds raw buffer read";
                  }
                  result[c] = raw_word(word + c);
               }
               if (rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ||
                   rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32)
                  ++rgba_reads;
               else
                  ++raw_reads;
            } else {
               switch (addr - 0x10000) {
               case AGX_G17P_BUFFER_TEXTURE_SIZE_OFFSET: result[0] = elements; break;
               case AGX_G17P_BUFFER_TEXTURE_TAIL_OFFSET:
                  result[0] = tail;
                  ++tail_reads;
                  break;
               case AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET: result[0] = view_base; break;
               case AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET: result[0] = rgb32; break;
               case AGX_G17P_BUFFER_TEXTURE_SPARSE_OFFSET: result[0] = sparse; break;
               default: ADD_FAILURE() << "Unexpected metadata " << addr;
               }
            }
            break;
         }
         case nir_intrinsic_store_global: {
            uint64_t addr = scalar(intr->src[1].ssa);
            if (addr >= UINT64_C(0x200000) && addr < UINT64_C(0x400000)) {
               outputs.push_back(values.at(intr->src[0].ssa));
            } else if (addr >= view_base) {
               uint64_t word = (addr - view_base) / 4;
               const unsigned wmask = nir_intrinsic_write_mask(intr);
               const Value &v = values.at(intr->src[0].ssa);
               for (unsigned c = 0; c < intr->src[0].ssa->num_components; ++c) {
                  if (wmask & (1u << c))
                     raw_mem[word + c] = uint32_t(v[c]);
               }
               ++storage_raw_writes;
               events.push_back("raw_store");
            } else {
               outputs.push_back(values.at(intr->src[0].ssa));
            }
            break;
         }
         default: ADD_FAILURE() << "Unhandled intrinsic " <<
                     nir_intrinsic_infos[intr->intrinsic].name;
         }
      } else if (instr->type == nir_instr_type_undef) {
         def = &nir_instr_as_undef(instr)->def;
      } else {
         ADD_FAILURE() << "Unhandled instruction " << instr->type;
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

   void list(struct exec_list *nodes)
   {
      foreach_list_typed(nir_cf_node, node, node, nodes) {
         if (node->type == nir_cf_node_block) {
            nir_block *block = nir_cf_node_as_block(node);
            nir_foreach_instr(instr, block)
               instruction(instr);
            previous = block;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            list(scalar(nif->condition.ssa) ? &nif->then_list : &nif->else_list);
         } else {
            ADD_FAILURE() << "Unexpected control flow";
         }
      }
   }
};

/* Only a view with a residency map looks a page up, once per read, and an
 * unbound page reads zero. A sparse fetch also reports it. */
TEST(BufferResidency, LooksUpPagesOfSparseViewsOnly)
{
   const uint32_t elsize_log2 = 2, texels_per_page = AIL_PAGESIZE / 4;
   const uint32_t map =
      uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
         << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT | elsize_log2;

   for (unsigned kind = 0; kind < 4; ++kind) {
      const bool sparse_fetch = kind & 1, image = kind & 2;
      SCOPED_TRACE(::testing::Message() << (image ? "image" : "texture")
                                        << (sparse_fetch ? ", sparse" : ""));
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "sparse buffer view");
      nir_def *index = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *texel;
      if (image) {
         nir_def *handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
         nir_def *coord = nir_vec4(&b, index, zero, zero, zero);
         texel = sparse_fetch
            ? nir_bindless_image_sparse_load(
                 &b, 5, 32, handle, coord, zero, zero,
                 .image_dim = GLSL_SAMPLER_DIM_BUF,
                 .format = PIPE_FORMAT_R32G32B32A32_UINT,
                 .access = ACCESS_NON_WRITEABLE,
                 .dest_type = nir_type_uint32)
            : nir_bindless_image_load(
                 &b, 4, 32, handle, coord, zero, zero,
                 .image_dim = GLSL_SAMPLER_DIM_BUF,
                 .format = PIPE_FORMAT_R32G32B32A32_UINT,
                 .access = ACCESS_NON_WRITEABLE,
                 .dest_type = nir_type_uint32);
      } else {
         texel = &buffer_fetch(&b, nir_imm_int(&b, 7), index, zero,
                               nir_type_uint32, sparse_fetch)->def;
      }
      nir_store_global(&b, nir_trim_vector(&b, texel, 4),
                       nir_imm_int64(&b, 0x200000));
      if (sparse_fetch)
         nir_store_global(&b, nir_channel(&b, texel, 4),
                          nir_imm_int64(&b, 0x200010));
      lower_buffer_shader(b.shader, true);

      auto run = [&](uint32_t word, uint32_t index) {
         BufferGraphEvaluator e;
         e.index = index;
         e.elements = 4 * texels_per_page;
         e.tail = 0;
         e.sparse = word;
         e.bound_pages = 0x5;
         e.list(&nir_shader_get_entrypoint(b.shader)->body);
         return e;
      };

      for (uint32_t page = 0; page < 5; ++page) {
         for (uint32_t offset : {0u, texels_per_page - 1}) {
            const uint32_t index = page * texels_per_page + offset;
            SCOPED_TRACE(index);
            const bool oob = page == 4, bound = page == 0 || page == 2;
            auto plain = run(0, index), sparse = run(map, index);
            ASSERT_EQ(plain.outputs.size(), 1u + sparse_fetch);
            ASSERT_EQ(sparse.outputs.size(), 1u + sparse_fetch);

            EXPECT_EQ(plain.map_reads, 0u);
            EXPECT_EQ(plain.rgba_reads, 0u) << "reads the zero page";
            EXPECT_EQ(sparse.map_reads, 1u);
            for (unsigned c = 0; c < 4; ++c) {
               const uint32_t texel = BufferGraphEvaluator::texture_word(
                  oob ? UINT32_MAX : index, c);
               EXPECT_EQ(plain.outputs[0][c], texel);
               EXPECT_EQ(sparse.outputs[0][c], bound || oob ? texel : 0u);
            }
            if (sparse_fetch) {
               EXPECT_EQ(plain.outputs[1][0], 0u);
               EXPECT_EQ(sparse.outputs[1][0], bound || oob ? 0u : 1u);
            }
         }
      }
      ralloc_free(b.shader);
   }
}

/* Each residency guard refuses flattening, keeps its per-texel bitmap load
 * non-speculatable, and updates control-flow metadata across consecutive
 * buffer image and texture reads in one block. */
TEST(BufferResidency, BranchControlAndDominance)
{
   const uint32_t elsize_log2 = 2, texels_per_page = AIL_PAGESIZE / 4;
   const uint32_t map =
      uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
         << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT | elsize_log2;

   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sparse buffer guards");
   nir_def *index = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
   nir_def *coord0 = nir_vec4(&b, index, zero, zero, zero);
   nir_def *coord1 = nir_vec4(&b, nir_iadd_imm(&b, index, 1), zero, zero, zero);

   nir_def *img0 = nir_bindless_image_load(
      &b, 4, 32, handle, coord0, zero, zero,
      .image_dim = GLSL_SAMPLER_DIM_BUF,
      .format = PIPE_FORMAT_R32G32B32A32_UINT,
      .access = ACCESS_NON_WRITEABLE,
      .dest_type = nir_type_uint32);
   nir_def *img1 = nir_bindless_image_sparse_load(
      &b, 5, 32, handle, coord1, zero, zero,
      .image_dim = GLSL_SAMPLER_DIM_BUF,
      .format = PIPE_FORMAT_R32G32B32A32_UINT,
      .access = ACCESS_NON_WRITEABLE,
      .dest_type = nir_type_uint32);
   nir_def *tex0 = &buffer_fetch(&b, nir_imm_int(&b, 7), index, zero,
                                 nir_type_uint32, false)->def;
   nir_def *tex1 = &buffer_fetch(&b, nir_imm_int(&b, 7),
                                 nir_iadd_imm(&b, index, 1), zero,
                                 nir_type_uint32, true)->def;

   nir_store_global(&b, img0, nir_imm_int64(&b, 0x200000));
   nir_store_global(&b, nir_trim_vector(&b, img1, 4),
                    nir_imm_int64(&b, 0x200010));
   nir_store_global(&b, tex0, nir_imm_int64(&b, 0x200020));
   nir_store_global(&b, nir_trim_vector(&b, tex1, 4),
                    nir_imm_int64(&b, 0x200030));

   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_dominance);
   lower_buffer_shader(b.shader, true);
   nir_metadata_require(impl, nir_metadata_dominance);

   unsigned dont_flatten_ifs = 0;
   unsigned bitmap_loads = 0;
   unsigned speculative_header_loads = 0;
   auto inspect = [&](auto &self, struct exec_list *list,
                      bool in_guard) -> void {
      foreach_list_typed(nir_cf_node, node, node, list) {
         if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            bool guard = nif->control == nir_selection_control_dont_flatten;
            if (guard)
               ++dont_flatten_ifs;
            self(self, &nif->then_list, in_guard || guard);
            self(self, &nif->else_list, in_guard);
         } else if (node->type == nir_cf_node_block && in_guard) {
            nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic != nir_intrinsic_load_global_constant)
                  continue;
               unsigned acc = nir_intrinsic_access(intr);
               if (intr->def.num_components == 1 && intr->def.bit_size == 32 &&
                   !(acc & ACCESS_CAN_SPECULATE)) {
                  EXPECT_NE(acc & ACCESS_CAN_REORDER, 0u);
                  ++bitmap_loads;
               } else if (acc & ACCESS_CAN_SPECULATE) {
                  ++speculative_header_loads;
               }
            }
         }
      }
   };
   inspect(inspect, &impl->body, false);

   EXPECT_EQ(dont_flatten_ifs, 4u);
   EXPECT_EQ(bitmap_loads, 4u);
   EXPECT_GE(speculative_header_loads, 4u);

   BufferGraphEvaluator plain, sparse;
   plain.index = sparse.index = texels_per_page;
   plain.elements = sparse.elements = 4 * texels_per_page;
   plain.tail = sparse.tail = 0;
   plain.sparse = 0;
   sparse.sparse = map;
   sparse.bound_pages = 0x5; /* page 1 unbound */

   plain.list(&impl->body);
   sparse.list(&impl->body);

   EXPECT_EQ(plain.map_reads, 0u);
   EXPECT_EQ(plain.rgba_reads, 0u);
   EXPECT_EQ(sparse.map_reads, 4u);
   ASSERT_EQ(plain.outputs.size(), 4u);
   ASSERT_EQ(sparse.outputs.size(), 4u);
   for (unsigned r = 0; r < 4; ++r) {
      const uint32_t expected_idx = texels_per_page + (r & 1);
      for (unsigned c = 0; c < 4; ++c) {
         EXPECT_EQ(plain.outputs[r][c],
                   BufferGraphEvaluator::texture_word(expected_idx, c));
         EXPECT_EQ(sparse.outputs[r][c], 0u);
      }
   }

   ralloc_free(b.shader);
}

/* Reads of a view past 2^28 texels (AGX_G17P_BUFFER_TEXTURE_RAW_LONG_*) */
static unsigned
count_long_reads(struct exec_list *list)
{
   unsigned count = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count += count_long_reads(&nif->then_list);
         count += count_long_reads(&nif->else_list);
      } else if (node->type == nir_cf_node_block) {
         /* libagx_buffer_raw_load() starts by comparing the kind with
          * its first long kind. */
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type != nir_instr_type_alu ||
                nir_instr_as_alu(instr)->op != nir_op_ieq)
               continue;
            nir_alu_instr *alu = nir_instr_as_alu(instr);
            for (unsigned i = 0; i < 2; ++i) {
               count += nir_src_is_const(alu->src[1 - i].src) &&
                        nir_src_as_uint(alu->src[1 - i].src) ==
                           AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8 &&
                        is_metadata(alu->src[i].src.ssa,
                                    AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET);
            }
         }
      }
   }
   return count;
}

/* A long view is raw memory on whichever side of a group's choice it lands:
 * a 32-bit group sends every kind but RAW_NONE to the memory side, a narrower
 * one only RGB32, so its hardware side must still read long views as memory.
 */
TEST(BufferFormatGroups, ReadsLongViewsOnEitherSideOfTheChoice)
{
   /* A 32-bit float fetch can be bound to a long R32_UINT view. */
   for (nir_alu_type type : {nir_type_uint32, nir_type_uint16, nir_type_float32}) {
      const unsigned bit_size = nir_alu_type_get_type_size(type);
      SCOPED_TRACE(::testing::Message() << bit_size << "-bit type " << type);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "long buffer views");
      nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle = nir_imm_int(&b, 7);
      nir_def *lod = nir_imm_int(&b, 0);
      std::vector<nir_def *> reads;
      for (unsigned i = 0; i < 4; ++i)
         reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i),
                                      lod, type, false, bit_size)->def);
      for (unsigned i = 0; i < 4; ++i)
         nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));
      lower_buffer_shader(b.shader);
      auto choices = format_choices(b.shader);
      ASSERT_EQ(choices.size(), 1u);
      /* Float32 only binds 32-bit long views (RAW_LONG_{R32,RG32,RGBA32}) and
       * remaps them onto the fast raw path instead of emitting the 10-way
       * libagx_buffer_raw_load switch. Integer accesses keep the full switch. */
      EXPECT_EQ(count_long_reads(&choices[0]->then_list),
                type == nir_type_float32 ? 0u : 2 * 4u);
      EXPECT_EQ(count_long_reads(&choices[0]->else_list),
                bit_size == 32 ? 0u : 4u);
      if (type == nir_type_float32) {
         for (const auto &cfg : std::array<std::pair<uint32_t, unsigned>, 3>{{
                 {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 1},
                 {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, 2},
                 {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4},
              }}) {
            for (uint32_t base_idx : {5u, (1u << 30) + 7u}) {
               BufferGraphEvaluator eval;
               eval.index = base_idx;
               eval.elements = base_idx + 16u;
               eval.tail = 0;
               eval.rgb32 = cfg.first;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);
               ASSERT_EQ(eval.outputs.size(), 4u);
               for (unsigned i = 0; i < 4; ++i) {
                  const uint64_t word = uint64_t(base_idx + i) * cfg.second;
                  for (unsigned c = 0; c < 4; ++c) {
                     uint32_t expected = c < cfg.second
                        ? BufferGraphEvaluator::raw_word(word + c)
                        : (c == 3 ? 0x3f800000u : 0u);
                     EXPECT_EQ(eval.outputs[i][c], expected);
                  }
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(BufferFormatGroups, GroupsIndependentReadsAndPreservesBothReadPaths)
{
   for (unsigned count : {4u, 16u, 32u, 33u}) {
      for (nir_alu_type type : {nir_type_uint32, nir_type_int32, nir_type_float32}) {
         SCOPED_TRACE(::testing::Message() << count << " type " << type);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "independent buffer format paths");
         nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *handle = nir_imm_int(&b, 7);
         nir_def *lod = nir_imm_int(&b, 0);
         std::vector<nir_def *> reads;
         for (unsigned i = 0; i < count; ++i)
            reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i),
                                         lod, type)->def);
         for (unsigned i = 0; i < count; ++i)
            nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));
         const bool fast_raw_only = type == nir_type_float32;
         lower_buffer_shader(b.shader);
         auto choices = format_choices(b.shader);
         ASSERT_EQ(choices.size(), 1u);
         const unsigned grouped = std::min(count, 32u);
         EXPECT_EQ(count_path(&choices[0]->then_list, true),
                   fast_raw_only ? grouped : 2 * grouped);
         EXPECT_EQ(count_path(&choices[0]->then_list, false),
                   fast_raw_only ? 0u : grouped);
         EXPECT_EQ(count_path(&choices[0]->else_list, true), 0u);
         EXPECT_EQ(count_path(&choices[0]->else_list, false), grouped);
         for (bool rgb : {false, true}) {
            for (uint32_t elements : {0u, 1u, 16u, 0xfffffff0u}) {
               for (uint32_t tail : {0u, 1u, 17u, 0xfffffffcu}) {
                  for (uint32_t index : {0u, 1u, 15u, 16u, 0xfffffff0u, UINT32_MAX}) {
                     SCOPED_TRACE(::testing::Message() << rgb << "," << elements <<
                                   "," << tail << "," << index);
                     BufferGraphEvaluator eval;
                     eval.index = index; eval.elements = elements;
                     eval.tail = tail; eval.rgb32 = rgb;
                     eval.list(&nir_shader_get_entrypoint(b.shader)->body);
                     ASSERT_EQ(eval.outputs.size(), count);
                     unsigned expected_raw = 0;
                     unsigned expected_tex = 0;
                     bool all_group_ib = true;
                     for (unsigned i = 0; i < grouped; ++i)
                        all_group_ib &= uint32_t(index + i) < elements;
                     for (unsigned i = 0; i < count; ++i) {
                        uint32_t coord = index + i;
                        bool raw = rgb && coord < elements;
                        bool stays_raw_oob =
                           fast_raw_only && rgb &&
                           (i < grouped || elements > 0);
                        if (!fast_raw_only) {
                           expected_raw += raw;
                           expected_tex += !raw;
                        } else if (!rgb) {
                           expected_tex += 1;
                        } else if (i >= grouped) {
                           expected_raw += elements > 0;
                           expected_tex += elements == 0;
                        }
                        /* Only the texture adds the tail; RGB32 reads the
                         * view's exact address (agx_abi.h). */
                        uint32_t adjusted = coord + tail;
                        uint64_t word = uint32_t(coord * 3u);
                        for (unsigned c = 0; c < 4; ++c) {
                           uint32_t expected;
                           if (raw) {
                              expected =
                                 c < 3 ? BufferGraphEvaluator::raw_word(word + c) :
                                 type == nir_type_float32 ? 0x3f800000u : 1u;
                           } else if (stays_raw_oob) {
                              expected = c == 3 ? 0x3f800000u : 0u;
                           } else {
                              expected = BufferGraphEvaluator::texture_word(
                                 coord >= elements ? UINT32_MAX : adjusted, c);
                           }
                           EXPECT_EQ(eval.outputs[i][c], expected);
                        }
                     }
                     if (fast_raw_only && rgb) {
                        if (all_group_ib)
                           expected_raw += grouped;
                        else if (elements > 0)
                           expected_raw += 3 * grouped;
                     }
                     EXPECT_EQ(eval.raw_reads, expected_raw);
                     EXPECT_EQ(eval.texture_reads, expected_tex);
                  }
               }
            }
         }
         ralloc_free(b.shader);
      }
   }
}

enum class BufferGroupControl {
   Three, Dependent, Store, Atomic, Barrier, DifferentResource,
   DifferentType, SparseOpcode
};

TEST(BufferFormatGroups, RecognizesRepeatedPureHandlesAndEqualLodConstants)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "repeated buffer handles");
   nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   std::vector<nir_def *> reads;
   for (unsigned i = 0; i < 16; ++i) {
      nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0),
                                               .desc_set = 2);
      nir_def *lod = nir_imm_intN_t(&b, 0, 16);
      reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i),
                                   lod)->def);
   }
   for (unsigned i = 0; i < reads.size(); ++i)
      nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));
   lower_buffer_shader(b.shader);
   auto choices = format_choices(b.shader);
   ASSERT_EQ(choices.size(), 1u);
   EXPECT_EQ(count_path(&choices[0]->then_list, true), 32u);
   EXPECT_EQ(count_path(&choices[0]->then_list, false), 16u);
   EXPECT_EQ(count_path(&choices[0]->else_list, true), 0u);
   EXPECT_EQ(count_path(&choices[0]->else_list, false), 16u);
   ralloc_free(b.shader);
}

TEST(BufferFormatGroups, LeavesIneligibleReadSequencesSeparate)
{
   for (BufferGroupControl control : {
           BufferGroupControl::Three, BufferGroupControl::Dependent,
           BufferGroupControl::Store, BufferGroupControl::Atomic,
           BufferGroupControl::Barrier, BufferGroupControl::DifferentResource,
           BufferGroupControl::DifferentType, BufferGroupControl::SparseOpcode}) {
      SCOPED_TRACE(unsigned(control));
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "buffer format grouping exclusions");
      nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle = nir_imm_int(&b, 7);
      nir_def *other = nir_imm_int(&b, 8);
      nir_def *lod = nir_imm_int(&b, 0);
      nir_def *previous = input;
      std::vector<nir_def *> reads;
      unsigned count = control == BufferGroupControl::Three ? 3 : 4;
      for (unsigned i = 0; i < count; ++i) {
         nir_def *coord = nir_iadd_imm(&b,
            control == BufferGroupControl::Dependent ? previous : input, i);
         nir_alu_type type = control == BufferGroupControl::DifferentType && i == 2
                               ? nir_type_float32 : nir_type_uint32;
         nir_def *resource = control == BufferGroupControl::DifferentResource && (i & 1)
                               ? other : handle;
         nir_tex_instr *tex = buffer_fetch(&b, resource, coord, lod, type,
                                     control == BufferGroupControl::SparseOpcode);
         reads.push_back(&tex->def);
         if (control == BufferGroupControl::Dependent)
            previous = nir_channel(&b, &tex->def, 0);
         if (i == 1) {
            if (control == BufferGroupControl::Store)
               nir_store_global(&b, input, nir_imm_int64(&b, 0x300000));
            if (control == BufferGroupControl::Atomic) {
               nir_def *value = nir_global_atomic(&b, 32,
                  nir_imm_int64(&b, 0x300000), input);
               nir_intrinsic_set_atomic_op(nir_def_as_intrinsic(value), nir_atomic_op_iadd);
            }
            if (control == BufferGroupControl::Barrier) {
               nir_intrinsic_instr *barrier = nir_barrier(&b);
               nir_intrinsic_set_execution_scope(barrier, SCOPE_WORKGROUP);
               nir_intrinsic_set_memory_scope(barrier, SCOPE_DEVICE);
               nir_intrinsic_set_memory_semantics(barrier, NIR_MEMORY_ACQ_REL);
               nir_intrinsic_set_memory_modes(barrier, nir_var_mem_global);
            }
         }
      }
      for (unsigned i = 0; i < count; ++i)
         nir_store_global(&b, nir_trim_vector(&b, reads[i], 4),
                          nir_imm_int64(&b, 0x200000 + 16 * i));
      lower_buffer_shader(b.shader, false);
      EXPECT_TRUE(format_choices(b.shader).empty());
      ralloc_free(b.shader);
   }
}

TEST(BufferFormatGroups, DoesNotCSEUnrelatedCodeWithoutAGroup)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "nongroupable CSE preservation");
   nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *constant = nir_imm_int(&b, 17);
   nir_def *a = nir_iadd(&b, input, constant);
   nir_def *other = nir_iadd(&b, input, constant);
   nir_intrinsic_instr *store_a = nir_store_global(
      &b, a, nir_imm_int64(&b, 0x400000));
   nir_intrinsic_instr *store_b = nir_store_global(
      &b, other, nir_imm_int64(&b, 0x400010));
   std::vector<nir_def *> reads;
   for (unsigned i = 0; i < 4; ++i)
      reads.push_back(&buffer_fetch(&b, nir_imm_int(&b, 7 + (i & 1)),
         nir_iadd_imm(&b, input, i), nir_imm_int(&b, 0))->def);
   for (unsigned i = 0; i < reads.size(); ++i)
      nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x500000 + 16 * i));
   lower_buffer_shader(b.shader);
   EXPECT_TRUE(format_choices(b.shader).empty());
   EXPECT_EQ(store_a->src[0].ssa, a);
   EXPECT_EQ(store_b->src[0].ssa, other);
   EXPECT_NE(store_a->src[0].ssa, store_b->src[0].ssa);
   ralloc_free(b.shader);
}

TEST(BufferFormatGroups, PureHandlesRequireTheSameHeapAndOffset)
{
   for (bool change_heap : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "pure handle identity controls");
      nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      std::vector<nir_def *> reads;
      for (unsigned i = 0; i < 4; ++i) {
         nir_def *handle = nir_bindless_image_agx(&b,
            nir_imm_int(&b, change_heap ? 0 : 16 * (i & 1)),
            .desc_set = 2 + (change_heap ? (i & 1) : 0));
         reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i),
                                      nir_imm_int(&b, 0))->def);
      }
      for (unsigned i = 0; i < reads.size(); ++i)
         nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));
      lower_buffer_shader(b.shader);
      EXPECT_TRUE(format_choices(b.shader).empty());
      ralloc_free(b.shader);
   }
}

TEST(BufferFormatGroups, WalksOriginalSequencesAcrossControlFlow)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options, "groups across control flow");
   nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *handle = nir_imm_int(&b, 7);
   nir_def *lod = nir_imm_int(&b, 0);
   nir_if *nif = nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, input, 1), 0));
   for (unsigned path = 0; path < 2; ++path) {
      if (path)
         nir_push_else(&b, nif);
      for (unsigned g = 0; g < (path ? 5u : 3u); ++g) {
         unsigned count = (g & 1) ? 8 : 4;
         std::vector<nir_def *> reads;
         for (unsigned i = 0; i < count; ++i)
            reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, 16*g+i), lod)->def);
         for (unsigned i = 0; i < count; ++i)
            nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000+256*g+16*i));
      }
   }
   nir_pop_if(&b, nif);
   lower_buffer_shader(b.shader);
   ASSERT_EQ(format_choices(b.shader).size(), 8u);
   for (bool rgb : {false, true}) {
      for (uint32_t elements : {0u, 1u, 37u, UINT32_MAX}) {
         for (uint32_t tail : {0u, 1u, 0xfffffffcu}) {
            for (uint32_t index : {0u, 1u, 17u, UINT32_MAX}) {
               BufferGraphEvaluator eval;
               eval.index = index; eval.elements = elements;
               eval.tail = tail; eval.rgb32 = rgb;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);
               unsigned output = 0;
               for (unsigned g = 0; g < ((index & 1) ? 5u : 3u); ++g) {
                  for (unsigned i = 0; i < ((g & 1) ? 8u : 4u); ++i) {
                     uint32_t coord = index+16*g+i;
                     bool raw = rgb && coord < elements;
                     uint32_t adjusted = coord+tail;
                     uint64_t word = uint32_t(coord*3u);
                     ASSERT_LT(output, eval.outputs.size());
                     for (unsigned c = 0; c < 4; ++c) {
                        uint32_t expected = raw ? (c < 3 ? BufferGraphEvaluator::raw_word(word+c) : 1u) : BufferGraphEvaluator::texture_word(coord >= elements ? UINT32_MAX : adjusted, c);
                        EXPECT_EQ(eval.outputs[output][c], expected);
                     }
                     ++output;
                  }
               }
               EXPECT_EQ(eval.outputs.size(), output);
            }
         }
      }
   }
   ralloc_free(b.shader);
}


static nir_def *
test_gallium_buffer_metadata_cb(nir_builder *b, nir_tex_instr *tex)
{
   return nir_load_sysval_agx(b, 1, 64, .desc_set = 0, .binding = 0);
}

TEST(BufferFormatGroups, GraphicsDependentSpanAndRgba32RawPath)
{
   for (bool use_gallium_handle : {false, true}) {
      SCOPED_TRACE(use_gallium_handle ? "gallium" : "borealis");
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "vertex pulling terrain span");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *lod = nir_imm_int(&b, 0);
      auto make_handle = [&]() {
         return use_gallium_handle
                   ? nir_load_texture_handle_agx(&b, nir_imm_int(&b, 0))
                   : nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      };

      /* Pair 1: two independent fetches (4 comps, 2 comps read) */
      nir_tex_instr *t0 = buffer_fetch(&b, make_handle(), vid, lod);
      nir_tex_instr *t1 =
         buffer_fetch(&b, make_handle(), nir_iadd_imm(&b, vid, 1), lod);

      /* Post-only ALU depending on t0 (must sink after group) */
      nir_def *post_only = nir_iadd_imm(&b, nir_channel(&b, &t0->def, 0), 5);

      /* Connecting pure ALU computing Pair 2 coords from t1.y */
      nir_def *dep_idx = nir_iand_imm(&b, nir_channel(&b, &t1->def, 1), 15);
      nir_tex_instr *t2 = buffer_fetch(&b, make_handle(), dep_idx, lod);
      nir_tex_instr *t3 =
         buffer_fetch(&b, make_handle(), nir_iadd_imm(&b, dep_idx, 1), lod);

      /* Store t0 (all 4), t1.xy (2), t2 (all 4), t3.x (1), plus post_only */
      nir_store_global(&b, &t0->def, nir_imm_int64(&b, 0x200000));
      nir_store_global(&b, nir_channels(&b, &t1->def, 0x3),
                       nir_imm_int64(&b, 0x200010));
      nir_store_global(&b, &t2->def, nir_imm_int64(&b, 0x200020));
      nir_store_global(&b, nir_channel(&b, &t3->def, 0),
                       nir_imm_int64(&b, 0x200030));
      nir_store_global(&b, post_only, nir_imm_int64(&b, 0x200040));

      nir_validate_shader(b.shader, "before vertex span lowering");
      if (use_gallium_handle) {
         EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata_cb(
            b.shader, 9, test_gallium_buffer_metadata_cb, false));
      } else {
         EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
            b.shader, 9, false, 0, false));
      }
      bool progress;
      do {
         progress = nir_opt_constant_folding(b.shader);
         progress |= nir_opt_algebraic(b.shader);
         progress |= nir_opt_dead_cf(b.shader);
         progress |= nir_opt_dce(b.shader);
      } while (progress);
      nir_validate_shader(b.shader, "after vertex span lowering");

      auto choices = format_choices(b.shader);
      ASSERT_EQ(choices.size(), 1u);
      EXPECT_EQ(count_path(&choices[0]->else_list, false), 4u);

      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
         for (uint32_t elements : {0u, 1u, 4u, 37u}) {
            for (uint32_t idx : {0u, 1u, 3u, 36u, 37u, UINT32_MAX}) {
               BufferGraphEvaluator eval;
               eval.index = idx;
               eval.elements = elements;
               eval.tail = 2;
               eval.rgb32 = mode;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);

               auto expect_fetch = [&](uint32_t coord) {
                  std::array<uint32_t, 4> out = {};
                  if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32) {
                     if (coord < elements) {
                        uint64_t word = uint64_t(coord) * 4u;
                        for (unsigned c = 0; c < 4; ++c)
                           out[c] = BufferGraphEvaluator::raw_word(word + c);
                     }
                  } else if (mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
                             coord < elements) {
                     unsigned comps =
                        mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32    ? 1u
                        : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ? 2u
                                                                   : 3u;
                     uint64_t word = uint32_t(coord * comps);
                     for (unsigned c = 0; c < comps; ++c)
                        out[c] = BufferGraphEvaluator::raw_word(word + c);
                     out[3] = 1u;
                  } else {
                     uint32_t eff = coord >= elements ? UINT32_MAX : coord + 2u;
                     for (unsigned c = 0; c < 4; ++c)
                        out[c] = BufferGraphEvaluator::texture_word(eff, c);
                  }
                  return out;
               };

               auto e0 = expect_fetch(idx);
               auto e1 = expect_fetch(idx + 1u);
               uint32_t dep = e1[1] & 15u;
               auto e2 = expect_fetch(dep);
               auto e3 = expect_fetch(dep + 1u);

               ASSERT_EQ(eval.outputs.size(), 5u);
               for (unsigned c = 0; c < 4; ++c)
                  EXPECT_EQ(eval.outputs[0][c], e0[c]);
               for (unsigned c = 0; c < 2; ++c)
                  EXPECT_EQ(eval.outputs[1][c], e1[c]);
               for (unsigned c = 0; c < 4; ++c)
                  EXPECT_EQ(eval.outputs[2][c], e2[c]);
               EXPECT_EQ(eval.outputs[3][0], e3[0]);
               EXPECT_EQ(eval.outputs[4][0], uint32_t(e0[0] + 5u));

               unsigned in_bounds =
                  unsigned(idx < elements) + unsigned(idx + 1u < elements) +
                  unsigned(dep < elements) + unsigned(dep + 1u < elements);
               if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32) {
                  EXPECT_EQ(eval.rgba_reads, elements ? 4u : 0u);
                  EXPECT_EQ(eval.texture_reads, 0u);
               } else if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
                  EXPECT_EQ(eval.rgba_reads, 0u);
                  EXPECT_EQ(eval.texture_reads, 4u);
               } else {
                  EXPECT_EQ(eval.raw_reads, in_bounds);
                  EXPECT_EQ(eval.texture_reads, 4u - in_bounds);
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(BufferFormatGroups, ComputeRgba32RawPathAndOobZero)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "compute rgba32 raw path");
   nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *handle = nir_imm_int(&b, 7);
   nir_def *lod = nir_imm_int(&b, 0);
   std::vector<nir_def *> reads;
   for (unsigned i = 0; i < 4; ++i)
      reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i), lod)->def);
   for (unsigned i = 0; i < 4; ++i)
      nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));

   lower_buffer_shader(b.shader);
   ASSERT_EQ(format_choices(b.shader).size(), 1u);

   for (uint32_t elements : {0u, 2u, 37u}) {
      for (uint32_t idx : {0u, 1u, 35u, 37u, UINT32_MAX}) {
         BufferGraphEvaluator eval;
         eval.index = idx;
         eval.elements = elements;
         eval.tail = 3;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         ASSERT_EQ(eval.outputs.size(), 4u);
         EXPECT_EQ(eval.rgba_reads, elements ? 4u : 0u);
         EXPECT_EQ(eval.texture_reads, 0u);
         for (unsigned i = 0; i < 4; ++i) {
            uint32_t coord = idx + i;
            for (unsigned c = 0; c < 4; ++c) {
               uint32_t expected =
                  coord < elements
                     ? BufferGraphEvaluator::raw_word(uint64_t(coord) * 4u + c)
                     : 0u;
               EXPECT_EQ(eval.outputs[i][c], expected);
            }
         }
      }
   }
   ralloc_free(b.shader);
}

TEST(BufferFormatGroups, Non32BitTxfIgnoresRgba32RawMode)
{
   for (bool dependent : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         dependent ? MESA_SHADER_VERTEX : MESA_SHADER_COMPUTE,
         &agx_nir_options,
         dependent ? "vs 16bit txf rgba32" : "cs 16bit txf rgba32");
      nir_def *input = dependent
         ? nir_load_vertex_id(&b)
         : nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle = nir_imm_int(&b, 7);
      nir_def *lod = nir_imm_int(&b, 0);

      nir_def *f0 = &buffer_fetch(&b, handle, input, lod, nir_type_uint16, false, 16)->def;
      nir_def *f1 = &buffer_fetch(&b, handle, nir_iadd_imm(&b, input, 1), lod,
                                  nir_type_uint16, false, 16)->def;
      nir_def *coord2 = dependent
         ? nir_iand_imm(&b, nir_u2u32(&b, nir_channel(&b, f1, 0)), 15)
         : nir_iadd_imm(&b, input, 2);
      nir_def *f2 = &buffer_fetch(&b, handle, coord2, lod, nir_type_uint16, false, 16)->def;
      nir_def *f3 = &buffer_fetch(&b, handle, nir_iadd_imm(&b, coord2, 1), lod,
                                  nir_type_uint16, false, 16)->def;

      nir_store_global(&b, nir_u2u32(&b, f0), nir_imm_int64(&b, 0x200000));
      nir_store_global(&b, nir_u2u32(&b, f1), nir_imm_int64(&b, 0x200010));
      nir_store_global(&b, nir_u2u32(&b, f2), nir_imm_int64(&b, 0x200020));
      nir_store_global(&b, nir_u2u32(&b, f3), nir_imm_int64(&b, 0x200030));

      lower_buffer_shader(b.shader);
      ASSERT_EQ(format_choices(b.shader).size(), 1u);

      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
         for (uint32_t elements : {0u, 4u, 37u}) {
            for (uint32_t idx : {0u, 3u, 36u, 37u}) {
               BufferGraphEvaluator eval;
               eval.index = idx;
               eval.elements = elements;
               eval.tail = 2;
               eval.rgb32 = mode;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);

               auto expect_tex16 = [&](uint32_t coord) {
                  std::array<uint32_t, 4> out = {};
                  uint32_t eff = coord >= elements ? UINT32_MAX : coord + 2u;
                  for (unsigned c = 0; c < 4; ++c)
                     out[c] = BufferGraphEvaluator::texture_word(eff, c) & 0xffffu;
                  return out;
               };

               auto e0 = expect_tex16(idx);
               auto e1 = expect_tex16(idx + 1u);
               uint32_t c2 = dependent ? (e1[0] & 15u) : (idx + 2u);
               auto e2 = expect_tex16(c2);
               auto e3 = expect_tex16(c2 + 1u);

               ASSERT_EQ(eval.outputs.size(), 4u);
               EXPECT_EQ(eval.raw_reads, 0u);
               EXPECT_EQ(eval.rgba_reads, 0u);
               EXPECT_EQ(eval.texture_reads, 4u);
               for (unsigned c = 0; c < 4; ++c) {
                  EXPECT_EQ(eval.outputs[0][c], e0[c]);
                  EXPECT_EQ(eval.outputs[1][c], e1[c]);
                  EXPECT_EQ(eval.outputs[2][c], e2[c]);
                  EXPECT_EQ(eval.outputs[3][c], e3[c]);
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(BufferFormatGroups, Rgba32FastPathKeepsUniformBaseAndShift4)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs rgba32 uniform base");
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *handle = nir_imm_int(&b, 7);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *f0 = &buffer_fetch(&b, handle, vid, lod)->def;
   nir_def *f1 = &buffer_fetch(&b, handle, nir_iadd_imm(&b, vid, 1), lod)->def;
   nir_def *dep = nir_iand_imm(&b, nir_channel(&b, f1, 1), 15);
   nir_def *f2 = &buffer_fetch(&b, handle, dep, lod)->def;
   nir_def *f3 = &buffer_fetch(&b, handle, nir_iadd_imm(&b, dep, 1), lod)->def;

   nir_store_global(&b, f0, nir_imm_int64(&b, 0x200000));
   nir_store_global(&b, nir_channels(&b, f1, 0x3), nir_imm_int64(&b, 0x200010));
   nir_store_global(&b, f2, nir_imm_int64(&b, 0x200020));
   nir_store_global(&b, nir_channel(&b, f3, 0), nir_imm_int64(&b, 0x200030));

   EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
      b.shader, 9, false, 0, false));
   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_algebraic(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_cse(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);
   nir_lower_mem_access_bit_sizes_options mem_opts = {};
   mem_opts.modes = (nir_variable_mode)(nir_var_mem_global | nir_var_mem_constant);
   mem_opts.callback = [](nir_intrinsic_op, uint8_t bytes, uint8_t bit_size,
                          uint32_t, uint32_t, bool, enum gl_access_qualifier,
                          const void *) -> nir_mem_access_size_align {
      uint8_t bs = bit_size == 64 ? 32 : bit_size;
      uint8_t comps = MIN2((unsigned)(bytes / (bs / 8)), 4u);
      nir_mem_access_size_align res = {};
      res.num_components = comps;
      res.bit_size = bs;
      res.align = bs / 8;
      res.shift = nir_mem_access_shift_method_scalar;
      return res;
   };
   NIR_PASS(_, b.shader, nir_lower_mem_access_bit_sizes, &mem_opts);
   NIR_PASS(_, b.shader, agx_nir_fuse_lea);
   NIR_PASS(_, b.shader, agx_nir_lower_address, true, true, false);
   nir_opt_dce(b.shader);
   nir_divergence_analysis(b.shader);
   nir_validate_shader(b.shader, "after rgba32 address lowering");

   unsigned uniform_shift2_loads = 0;
   unsigned byte_off16_loads = 0;
   unsigned zero_page_consts = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_load_const) {
            nir_load_const_instr *lc = nir_instr_as_load_const(instr);
            if (lc->def.bit_size == 64 &&
                nir_const_value_as_uint(lc->value[0], 64) ==
                   AGX_ZERO_PAGE_ADDRESS)
               ++zero_page_consts;
         } else if (instr->type == nir_instr_type_intrinsic) {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                !intr->src[0].ssa->divergent &&
                nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT) {
               unsigned mem_base = nir_intrinsic_base(intr);
               unsigned shift = mem_base & ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK;
               int16_t byte_off =
                  (int16_t)(mem_base >> AGX_NIR_MEMORY_BYTE_OFFSET_SHIFT);
               if (shift == 2) {
                  ++uniform_shift2_loads;
                  if (byte_off == 16)
                     ++byte_off16_loads;
               }
            }
         }
      }
   }

   /* Both waves fast paths (2+2) plus slow-path fallbacks (2+2) all keep
    * uniform 64-bit base + hardware shift=2 (*16B); fast paths also fold +16B
    * byte offset on the second load of each pair, with zero zero-page refs. */
   EXPECT_GE(uniform_shift2_loads, 8u);
   EXPECT_GE(byte_off16_loads, 2u);
   EXPECT_EQ(zero_page_consts, 0u);
   ralloc_free(b.shader);
}

TEST(BufferFormatGroups, Rgba32BatchEdgeCasesWrapAndArbitraryCoords)
{
   /* Test offset-only pair (idx+1, idx+2) where idx == UINT32_MAX wraps to 0
    * (in-bounds) and arbitrary non-offset coords (idx, idx ^ 3). */
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "vs rgba32 batch edge cases");
   nir_def *vid = nir_load_vertex_id(&b);
   nir_def *handle = nir_imm_int(&b, 7);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *f0 = &buffer_fetch(&b, handle, nir_iadd_imm(&b, vid, 1), lod)->def;
   nir_def *f1 = &buffer_fetch(&b, handle, nir_iadd_imm(&b, vid, 2), lod)->def;
   nir_def *dep = nir_iand_imm(&b, nir_channel(&b, f1, 0), 15);
   nir_def *f2 = &buffer_fetch(&b, handle, dep, lod)->def;
   nir_def *f3 = &buffer_fetch(&b, handle, nir_ixor(&b, dep, nir_imm_int(&b, 3)), lod)->def;

   nir_store_global(&b, f0, nir_imm_int64(&b, 0x200000));
   nir_store_global(&b, f1, nir_imm_int64(&b, 0x200010));
   nir_store_global(&b, f2, nir_imm_int64(&b, 0x200020));
   nir_store_global(&b, f3, nir_imm_int64(&b, 0x200030));

   EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(
      b.shader, 9, false, 0, false));
   bool progress;
   do {
      progress = nir_opt_constant_folding(b.shader);
      progress |= nir_opt_algebraic(b.shader);
      progress |= nir_opt_dead_cf(b.shader);
      progress |= nir_opt_cse(b.shader);
      progress |= nir_opt_dce(b.shader);
   } while (progress);
   nir_validate_shader(b.shader, "after rgba32 edge cases");

   for (uint32_t elements : {0u, 1u, 2u, 4u, 37u}) {
      for (uint32_t idx : {0u, 1u, 2u, 35u, 36u, UINT32_MAX - 1u, UINT32_MAX}) {
         BufferGraphEvaluator eval;
         eval.index = idx;
         eval.elements = elements;
         eval.tail = 2;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);

         auto expect_fetch = [&](uint32_t coord) {
            std::array<uint32_t, 4> out = {};
            if (coord < elements) {
               uint64_t word = uint64_t(coord) * 4u;
               for (unsigned c = 0; c < 4; ++c)
                  out[c] = BufferGraphEvaluator::raw_word(word + c);
            }
            return out;
         };

         auto e0 = expect_fetch(idx + 1u);
         auto e1 = expect_fetch(idx + 2u);
         uint32_t d = e1[0] & 15u;
         auto e2 = expect_fetch(d);
         auto e3 = expect_fetch(d ^ 3u);

         ASSERT_EQ(eval.outputs.size(), 4u);
         for (unsigned c = 0; c < 4; ++c) {
            EXPECT_EQ(eval.outputs[0][c], e0[c]);
            EXPECT_EQ(eval.outputs[1][c], e1[c]);
            EXPECT_EQ(eval.outputs[2][c], e2[c]);
            EXPECT_EQ(eval.outputs[3][c], e3[c]);
         }
      }
   }
   ralloc_free(b.shader);
}

TEST(BufferFormatGroups, SingleFetchScalarXUnifiedRawPath)
{
   for (bool no_long : {true, false}) {
      for (nir_alu_type type : {nir_type_uint32, nir_type_int32, nir_type_float32}) {
         SCOPED_TRACE(::testing::Message() << "no_long=" << no_long << " type=" << type);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "single scalar x raw fetch");
         nir_def *vid = nir_load_vertex_id(&b);
         nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
         nir_def *val = &buffer_fetch(&b, handle, vid, nir_imm_int(&b, 0), type)->def;
         nir_store_global(&b, nir_channel(&b, val, 0), nir_imm_int64(&b, 0x200000));

         lower_buffer_shader(b.shader, false, no_long);
         EXPECT_TRUE(format_choices(b.shader).empty());

         /* Verify no_long_buffer scalar .x lowering has exactly one outer if
          * (no nested format dispatch branches). */
         if (no_long) {
            unsigned if_count = 0;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               if (nir_block_get_following_if(block))
                  ++if_count;
            }
            EXPECT_EQ(if_count, 1u);
         }

         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
            const unsigned stride =
               mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32      ? 1u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32   ? 2u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32  ? 3u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u
                                                            : 0u;
            for (uint32_t elements : {0u, 1u, 37u}) {
               for (uint32_t idx : {0u, 1u, 36u, 37u, UINT32_MAX}) {
                  BufferGraphEvaluator eval;
                  eval.index = idx;
                  eval.elements = elements;
                  eval.tail = 5;
                  eval.rgb32 = mode;
                  eval.list(&nir_shader_get_entrypoint(b.shader)->body);

                  ASSERT_EQ(eval.outputs.size(), 1u);
                  const bool uniform_clamped =
                     no_long || type == nir_type_float32;
                  if (mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
                      (idx < elements || (uniform_clamped && elements > 0))) {
                     uint32_t expected =
                        idx < elements
                           ? BufferGraphEvaluator::raw_word(uint64_t(idx) * stride)
                           : 0u;
                     EXPECT_EQ(eval.outputs[0][0], expected);
                     EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 1u);
                     EXPECT_EQ(eval.texture_reads, 0u);
                     EXPECT_EQ(eval.tail_reads, 0u);
                  } else {
                     uint32_t eff = idx >= elements ? UINT32_MAX : idx + 5u;
                     EXPECT_EQ(eval.outputs[0][0],
                               BufferGraphEvaluator::texture_word(eff, 0));
                     EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 0u);
                     EXPECT_EQ(eval.texture_reads, 1u);
                     EXPECT_EQ(eval.tail_reads, 1u);
                  }
               }
            }
         }

         /* Verify the scalar .x fast path lowers to a uniform-base indexed
          * load_constant_agx (R32_UINT, shift=0). */
         if (no_long && type == nir_type_int32) {
            nir_lower_mem_access_bit_sizes_options mem_opts = {};
            mem_opts.modes =
               (nir_variable_mode)(nir_var_mem_global | nir_var_mem_constant);
            mem_opts.callback = [](nir_intrinsic_op, uint8_t bytes, uint8_t bit_size,
                                   uint32_t, uint32_t, bool, enum gl_access_qualifier,
                                   const void *) -> nir_mem_access_size_align {
               uint8_t bs = bit_size == 64 ? 32 : bit_size;
               uint8_t comps = MIN2((unsigned)(bytes / (bs / 8)), 4u);
               nir_mem_access_size_align res = {};
               res.num_components = comps;
               res.bit_size = bs;
               res.align = bs / 8;
               res.shift = nir_mem_access_shift_method_scalar;
               return res;
            };
            NIR_PASS(_, b.shader, nir_lower_mem_access_bit_sizes, &mem_opts);
            NIR_PASS(_, b.shader, agx_nir_fuse_lea);
            NIR_PASS(_, b.shader, agx_nir_lower_address, true, true, false);
            nir_opt_dce(b.shader);
            nir_divergence_analysis(b.shader);
            nir_validate_shader(b.shader, "after scalar x address lowering");

            unsigned uniform_r32_loads = 0;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_foreach_instr(instr, block) {
                  if (instr->type != nir_instr_type_intrinsic)
                     continue;
                  nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
                  if (intr->intrinsic == nir_intrinsic_load_constant_agx &&
                      !intr->src[0].ssa->divergent &&
                      intr->def.num_components == 1 &&
                      nir_intrinsic_format(intr) == PIPE_FORMAT_R32_UINT &&
                      (nir_intrinsic_base(intr) &
                       ~AGX_NIR_MEMORY_BYTE_OFFSET_MASK) == 0u) {
                     ++uniform_r32_loads;
                  }
               }
            }
            EXPECT_GE(uniform_r32_loads, 1u);
         }

         ralloc_free(b.shader);
      }
   }
}

TEST(BufferFormatGroups, SingleFetchMultiComponentRawFormats)
{
   for (unsigned mask : {0x3u, 0x7u, 0xfu, 0x8u}) {
      for (nir_alu_type type : {nir_type_uint32, nir_type_float32}) {
         SCOPED_TRACE(::testing::Message() << "mask=" << mask << " type=" << type);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_VERTEX, &agx_nir_options, "single multi-comp raw fetch");
         nir_def *vid = nir_load_vertex_id(&b);
         nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
         nir_def *val = &buffer_fetch(&b, handle, vid, nir_imm_int(&b, 0), type)->def;
         nir_store_global(&b, nir_channels(&b, val, mask), nir_imm_int64(&b, 0x200000));

         lower_buffer_shader(b.shader, false, true);
         EXPECT_TRUE(format_choices(b.shader).empty());

         const uint32_t one_bits = type == nir_type_float32 ? 0x3f800000u : 1u;
         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
            const unsigned comps =
               mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32      ? 1u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32   ? 2u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32  ? 3u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u
                                                            : 0u;
            for (uint32_t elements : {0u, 1u, 17u}) {
               for (uint32_t idx : {0u, 3u, 16u, 17u, UINT32_MAX}) {
                  BufferGraphEvaluator eval;
                  eval.index = idx;
                  eval.elements = elements;
                  eval.tail = 3;
                  eval.rgb32 = mode;
                  eval.list(&nir_shader_get_entrypoint(b.shader)->body);

                  ASSERT_EQ(eval.outputs.size(), 1u);
                  unsigned out_idx = 0;
                  if (mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
                      elements > 0) {
                     const bool needs_mem = (mask & ((1u << comps) - 1u)) != 0;
                     EXPECT_EQ(eval.raw_reads + eval.rgba_reads,
                               needs_mem ? 1u : 0u);
                     EXPECT_EQ(eval.texture_reads, 0u);
                     EXPECT_EQ(eval.tail_reads, 0u);
                     for (unsigned c = 0; c < 4; ++c) {
                        if (!(mask & (1u << c)))
                           continue;
                        uint32_t expected;
                        if (idx < elements) {
                           expected =
                              c < comps
                                 ? BufferGraphEvaluator::raw_word(uint64_t(idx) * comps + c)
                                 : (c == 3 ? one_bits : 0u);
                        } else {
                           expected = (c == 3 && comps < 4) ? one_bits : 0u;
                        }
                        EXPECT_EQ(eval.outputs[0][out_idx++], expected);
                     }
                  } else {
                     uint32_t eff = idx >= elements ? UINT32_MAX : idx + 3u;
                     EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 0u);
                     EXPECT_EQ(eval.texture_reads, 1u);
                     for (unsigned c = 0; c < 4; ++c) {
                        if (!(mask & (1u << c)))
                           continue;
                        EXPECT_EQ(eval.outputs[0][out_idx++],
                                  BufferGraphEvaluator::texture_word(eff, c));
                     }
                  }
               }
            }
         }
         ralloc_free(b.shader);
      }
   }
}

TEST(BufferFormatGroups, SingleFetchNon32BitAndSparseFeature)
{
   /* 16-bit single fetch ignores R32/RG32/RGBA32 uniform-only raw modes. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "single 16-bit raw ignore");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      nir_def *val = &buffer_fetch(&b, handle, vid, nir_imm_int(&b, 0),
                                   nir_type_uint16, false, 16)->def;
      nir_store_global(&b, nir_u2u32(&b, val), nir_imm_int64(&b, 0x200000));
      lower_buffer_shader(b.shader, false, true);

      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
         BufferGraphEvaluator eval;
         eval.index = 2;
         eval.elements = 16;
         eval.tail = 3;
         eval.rgb32 = mode;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         ASSERT_EQ(eval.outputs.size(), 1u);
         EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 0u);
         EXPECT_EQ(eval.texture_reads, 1u);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(eval.outputs[0][c],
                      BufferGraphEvaluator::texture_word(5, c) & 0xffffu);
      }
      ralloc_free(b.shader);
   }

   /* Single 32-bit fetch with sparse_buffer_residency enabled: non-sparse
    * R32/RG32/RGBA32 views skip both 2D texture and sparse map lookup; sparse
    * views (RAW_NONE, sparse != 0) mask unbound pages to zero. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "single 32-bit sparse feature");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *handle = nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      nir_def *val = &buffer_fetch(&b, handle, vid, nir_imm_int(&b, 0),
                                   nir_type_uint32)->def;
      nir_store_global(&b, nir_channel(&b, val, 0), nir_imm_int64(&b, 0x200000));
      lower_buffer_shader(b.shader, true, true);

      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32}) {
         const unsigned stride =
            mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32    ? 1u
            : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ? 2u
                                                       : 4u;
         BufferGraphEvaluator plain;
         plain.index = 5;
         plain.elements = 32;
         plain.tail = 2;
         plain.rgb32 = mode;
         plain.sparse = 0;
         plain.list(&nir_shader_get_entrypoint(b.shader)->body);
         ASSERT_EQ(plain.outputs.size(), 1u);
         EXPECT_EQ(plain.map_reads, 0u);
         EXPECT_EQ(plain.texture_reads, 0u);
         EXPECT_EQ(plain.raw_reads + plain.rgba_reads, 1u);
         EXPECT_EQ(plain.outputs[0][0],
                   BufferGraphEvaluator::raw_word(5u * stride));
      }

      const unsigned elsize_log2 = 2;
      const uint32_t texels_per_page = AIL_PAGESIZE >> elsize_log2;
      const uint32_t map =
         uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
            << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT |
         elsize_log2;
      BufferGraphEvaluator sparse;
      sparse.index = texels_per_page + 1;
      sparse.elements = 4 * texels_per_page;
      sparse.tail = 0;
      sparse.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
      sparse.sparse = map;
      sparse.bound_pages = 0x5; /* page 1 unbound */
      sparse.list(&nir_shader_get_entrypoint(b.shader)->body);
      ASSERT_EQ(sparse.outputs.size(), 1u);
      EXPECT_EQ(sparse.map_reads, 1u);
      EXPECT_EQ(sparse.texture_reads, 1u);
      EXPECT_EQ(sparse.outputs[0][0], 0u);

      ralloc_free(b.shader);
   }
}

TEST(BufferFormatGroups, GroupedIndependentR32AndRg32RawPaths)
{
   for (nir_alu_type type : {nir_type_uint32, nir_type_float32}) {
      SCOPED_TRACE(type);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "compute r32/rg32 raw path");
      nir_def *input = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle = nir_imm_int(&b, 7);
      nir_def *lod = nir_imm_int(&b, 0);
      std::vector<nir_def *> reads;
      for (unsigned i = 0; i < 4; ++i)
         reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i),
                                      lod, type)->def);
      for (unsigned i = 0; i < 4; ++i)
         nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));

      lower_buffer_shader(b.shader);
      ASSERT_EQ(format_choices(b.shader).size(), 1u);

      const uint32_t one_bits = type == nir_type_float32 ? 0x3f800000u : 1u;
      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
         const unsigned comps =
            mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ? 1u : 2u;
         for (uint32_t elements : {0u, 2u, 37u}) {
            for (uint32_t idx : {0u, 1u, 35u, 37u, UINT32_MAX}) {
               BufferGraphEvaluator eval;
               eval.index = idx;
               eval.elements = elements;
               eval.tail = 3;
               eval.rgb32 = mode;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);
               ASSERT_EQ(eval.outputs.size(), 4u);
               unsigned in_bounds = 0;
               for (unsigned i = 0; i < 4; ++i)
                  in_bounds += unsigned(uint32_t(idx + i) < elements);
               if (type == nir_type_float32) {
                  EXPECT_EQ(eval.texture_reads, 0u);
                  if (in_bounds == 4u)
                     EXPECT_EQ(eval.raw_reads, 4u);
                  else if (elements == 0u)
                     EXPECT_EQ(eval.raw_reads, 0u);
                  else
                     EXPECT_EQ(eval.raw_reads, 12u);
               } else {
                  EXPECT_EQ(eval.raw_reads, in_bounds);
                  EXPECT_EQ(eval.texture_reads, 4u - in_bounds);
               }
               for (unsigned i = 0; i < 4; ++i) {
                  uint32_t coord = idx + i;
                  for (unsigned c = 0; c < 4; ++c) {
                     uint32_t expected;
                     if (coord < elements) {
                        expected =
                           c < comps
                              ? BufferGraphEvaluator::raw_word(uint64_t(coord) * comps + c)
                              : (c == 3 ? one_bits : 0u);
                     } else if (type == nir_type_float32) {
                        expected = c == 3 ? one_bits : 0u;
                     } else {
                        expected =
                           BufferGraphEvaluator::texture_word(UINT32_MAX, c);
                     }
                     EXPECT_EQ(eval.outputs[i][c], expected);
                  }
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(StorageTexelBufferRaw, DeclaredFormatsLoadAndStore)
{
   struct FormatCase {
      enum pipe_format format;
      nir_alu_type type;
      uint32_t raw_mode;
      unsigned comps;
   };
   const FormatCase cases[] = {
      {PIPE_FORMAT_R32_UINT, nir_type_uint32, AGX_G17P_BUFFER_TEXTURE_RAW_R32, 1},
      {PIPE_FORMAT_R32_FLOAT, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_R32, 1},
      {PIPE_FORMAT_R32G32_UINT, nir_type_uint32, AGX_G17P_BUFFER_TEXTURE_RAW_RG32, 2},
      {PIPE_FORMAT_R32G32_FLOAT, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_RG32, 2},
      {PIPE_FORMAT_R32G32B32A32_UINT, nir_type_uint32,
       AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32, 4},
      {PIPE_FORMAT_R32G32B32A32_FLOAT, nir_type_float32,
       AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32, 4},
   };

   for (const FormatCase &fc : cases) {
      SCOPED_TRACE(fc.format);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "storage buf declared rw");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *tex_handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
      nir_def *pbe_handle = nir_bindless_image_agx(
         &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
         .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *val = nir_vec4(&b, nir_iadd_imm(&b, idx, 0x101),
                              nir_iadd_imm(&b, idx, 0x202),
                              nir_iadd_imm(&b, idx, 0x303),
                              nir_iadd_imm(&b, idx, 0x404));
      const enum gl_access_qualifier rw_access =
         (enum gl_access_qualifier)(ACCESS_COHERENT | ACCESS_BUFFER_AGX);

      nir_bindless_image_store(&b, pbe_handle, coord, zero, val, zero,
                               .image_dim = GLSL_SAMPLER_DIM_BUF,
                               .format = fc.format, .access = rw_access,
                               .src_type = fc.type);
      nir_def *loaded = nir_bindless_image_load(
         &b, 4, 32, tex_handle, coord, zero, zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = fc.format,
         .access = rw_access, .dest_type = fc.type);
      nir_store_global(&b, loaded, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, true);

      /* Storage texel buffers are VkBuffer-backed; they must NOT set
       * use_lowered_image_to_global (which signals VkImage sync hazards). */
      EXPECT_FALSE(b.shader->info.use_lowered_image_to_global);

      /* Verify coherent device-memory load_global/store_global were emitted
       * with ACCESS_COHERENT preserved and ACCESS_BUFFER_AGX stripped. */
      unsigned raw_gloads = 0, raw_gstores = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_load_global) {
               EXPECT_TRUE(nir_intrinsic_access(intr) & ACCESS_COHERENT);
               EXPECT_FALSE(nir_intrinsic_access(intr) & ACCESS_BUFFER_AGX);
               raw_gloads++;
            } else if (intr->intrinsic == nir_intrinsic_store_global &&
                       !nir_src_is_const(intr->src[1])) {
               EXPECT_TRUE(nir_intrinsic_access(intr) & ACCESS_COHERENT);
               EXPECT_FALSE(nir_intrinsic_access(intr) & ACCESS_BUFFER_AGX);
               EXPECT_EQ(nir_intrinsic_write_mask(intr),
                         BITFIELD_MASK(fc.comps));
               raw_gstores++;
            }
         }
      }
      EXPECT_EQ(raw_gloads, 1u);
      EXPECT_EQ(raw_gstores, 1u);

      const uint32_t one_bits =
         fc.type == nir_type_float32 ? 0x3f800000u : 1u;
      for (uint32_t mode :
           {fc.raw_mode, (uint32_t)AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
            (uint32_t)AGX_G17P_BUFFER_TEXTURE_RAW_RGB32}) {
         for (uint32_t elements : {0u, 1u, 17u}) {
            for (uint32_t index : {0u, 5u, 16u, 17u, UINT32_MAX}) {
               BufferGraphEvaluator eval;
               eval.use_handle_offset = true;
               eval.index = index;
               eval.elements = elements;
               eval.tail = 3;
               eval.rgb32 = mode;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);

               ASSERT_EQ(eval.outputs.size(), 1u);
               if (mode == fc.raw_mode) {
                  EXPECT_EQ(eval.texture_reads, 0u);
                  EXPECT_EQ(eval.pbe_stores, 0u);
                  EXPECT_EQ(eval.tail_reads, 0u);
                  EXPECT_EQ(eval.pbe_fences, 0u);
                  /* Only the shader-exit mem fence (for later dispatches), zero
                   * fences between the raw store and raw load. */
                  EXPECT_EQ(eval.mem_fences, 1u);
                  if (index < elements) {
                     EXPECT_EQ(eval.storage_raw_writes, 1u);
                     EXPECT_EQ(eval.storage_raw_reads, 1u);
                     const uint32_t expected_vals[4] = {
                        index + 0x101u, index + 0x202u, index + 0x303u,
                        index + 0x404u};
                     for (unsigned c = 0; c < 4; ++c) {
                        uint32_t exp = c < fc.comps ? expected_vals[c]
                                                    : (c == 3 ? one_bits : 0u);
                        EXPECT_EQ(eval.outputs[0][c], exp);
                     }
                     /* Check exact raw buffer address write */
                     for (unsigned c = 0; c < fc.comps; ++c) {
                        uint64_t word = uint64_t(index) * fc.comps + c;
                        EXPECT_EQ(eval.raw_mem[word], expected_vals[c]);
                     }
                  } else {
                     EXPECT_EQ(eval.storage_raw_writes, 0u);
                     EXPECT_EQ(eval.storage_raw_reads, 0u);
                     const uint32_t oob_a = fc.comps == 4 ? 0u : one_bits;
                     EXPECT_EQ(eval.outputs[0][0], 0u);
                     EXPECT_EQ(eval.outputs[0][1], 0u);
                     EXPECT_EQ(eval.outputs[0][2], 0u);
                     EXPECT_EQ(eval.outputs[0][3], oob_a);
                  }
               } else {
                  /* Non-matching / RAW_NONE / RAW_RGB32 falls back to 2D. */
                  EXPECT_EQ(eval.storage_raw_writes, 0u);
                  EXPECT_EQ(eval.storage_raw_reads, 0u);
                  EXPECT_EQ(eval.pbe_stores, 1u);
                  EXPECT_EQ(eval.texture_reads, 1u);
                  EXPECT_EQ(eval.pbe_fences, 1u);
               }
            }
         }
      }
      ralloc_free(b.shader);
   }
}

TEST(StorageTexelBufferRaw, FormatlessScalarAndMultiComponent)
{
   for (nir_alu_type type : {nir_type_uint32, nir_type_float32}) {
      for (unsigned mask : {0x1u, 0x3u, 0xau, 0xfu}) {
         SCOPED_TRACE(::testing::Message() << "type=" << type << " mask=" << mask);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "storage buf formatless");
         nir_def *idx =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *tex_handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
         nir_def *pbe_handle = nir_bindless_image_agx(
            &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
            .desc_set = 0);
         nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
         nir_def *val = nir_vec4(&b, nir_iadd_imm(&b, idx, 0x11),
                                 nir_iadd_imm(&b, idx, 0x22),
                                 nir_iadd_imm(&b, idx, 0x33),
                                 nir_iadd_imm(&b, idx, 0x44));
         nir_bindless_image_store(&b, pbe_handle, coord, zero, val, zero,
                                  .image_dim = GLSL_SAMPLER_DIM_BUF,
                                  .format = PIPE_FORMAT_NONE, .src_type = type);
         nir_def *loaded = nir_bindless_image_load(
            &b, 4, 32, tex_handle, coord, zero, zero,
            .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_NONE,
            .dest_type = type);
         nir_store_global(&b, nir_channels(&b, loaded, mask),
                          nir_imm_int64(&b, 0x200000));

         lower_buffer_shader(b.shader, false, true);

         const uint32_t one_bits = type == nir_type_float32 ? 0x3f800000u : 1u;
         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_NONE}) {
            const unsigned comps =
               mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32      ? 1u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32   ? 2u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u
                                                            : 0u;
            for (uint32_t idx_val : {0u, 6u, 16u, UINT32_MAX}) {
               BufferGraphEvaluator eval;
               eval.use_handle_offset = true;
               eval.index = idx_val;
               eval.elements = 16;
               eval.tail = 5;
               eval.rgb32 = mode;
               eval.list(&nir_shader_get_entrypoint(b.shader)->body);

               ASSERT_EQ(eval.outputs.size(), 1u);
               if (comps > 0) {
                  EXPECT_EQ(eval.texture_reads, 0u);
                  EXPECT_EQ(eval.pbe_stores, 0u);
                  EXPECT_EQ(eval.pbe_fences, 0u);
                  const uint32_t written[4] = {
                     idx_val + 0x11u, idx_val + 0x22u, idx_val + 0x33u,
                     idx_val + 0x44u};
                  unsigned out_c = 0;
                  for (unsigned c = 0; c < 4; ++c) {
                     if (!(mask & (1u << c)))
                        continue;
                     uint32_t exp;
                     if (idx_val < 16u) {
                        exp = c < comps ? written[c] : (c == 3 ? one_bits : 0u);
                     } else {
                        exp = (c == 3 && comps < 4) ? one_bits : 0u;
                     }
                     EXPECT_EQ(eval.outputs[0][out_c++], exp);
                  }
               } else {
                  EXPECT_EQ(eval.storage_raw_writes, 0u);
                  EXPECT_EQ(eval.storage_raw_reads, 0u);
                  EXPECT_EQ(eval.pbe_stores, 1u);
                  EXPECT_EQ(eval.texture_reads, 1u);
               }
            }
         }
         ralloc_free(b.shader);
      }
   }
}

TEST(StorageTexelBufferRaw, AtomicAndCrossPathFencing)
{
   /* 1. Image atomic followed by raw storage texel buffer store:
    *    ZERO fence_mem_to_tex_agx between atomic and raw store, and ZERO
    *    fence_pbe_to_tex_agx on the fast path. On RAW_NONE fallback, both
    *    fence_mem_to_tex_agx (before 2D store) and fence_pbe_to_tex_agx
    *    (after 2D store) execute. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "atomic then buf store");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *pbe_handle = nir_bindless_image_agx(
         &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
         .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *prev = nir_bindless_image_atomic(
         &b, 32, pbe_handle, coord, zero, nir_imm_int(&b, 1),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
         .atomic_op = nir_atomic_op_iadd);
      nir_bindless_image_store(
         &b, pbe_handle, coord, zero, nir_vec4(&b, prev, zero, zero, zero),
         zero, .image_dim = GLSL_SAMPLER_DIM_BUF,
         .format = PIPE_FORMAT_R32_UINT, .src_type = nir_type_uint32);

      /* Use generation 0 + buffer_metadata? No, gen9 adds
       * libagx_pbe_atomic_valid_gen9 call for image atomic; test directly with
       * gen9 and inspect the NIR blocks for fence placement! */
      lower_buffer_shader(b.shader, false, true);

      /* On the fast path (RAW_R32), store_global must NOT be preceded by
       * fence_mem_to_tex_agx or followed by fence_pbe_to_tex_agx. On the
       * fallback path, bindless_image_store MUST be preceded by
       * fence_mem_to_tex_agx and followed by fence_pbe_to_tex_agx. */
      unsigned store_global_blocks = 0, fallback_store_blocks = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         bool saw_mem_fence = false;
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_fence_mem_to_tex_agx) {
               saw_mem_fence = true;
            } else if (intr->intrinsic == nir_intrinsic_store_global) {
               /* Raw store block must NOT have a preceding mem fence in the
                * block or ahead of its enclosing raw_if. */
               EXPECT_FALSE(saw_mem_fence);
               nir_instr *next = nir_instr_next(instr);
               EXPECT_FALSE(next && next->type == nir_instr_type_intrinsic &&
                            nir_instr_as_intrinsic(next)->intrinsic ==
                               nir_intrinsic_fence_pbe_to_tex_agx);
               store_global_blocks++;
            } else if (intr->intrinsic == nir_intrinsic_bindless_image_store) {
               EXPECT_TRUE(saw_mem_fence);
               nir_instr *next = nir_instr_next(instr);
               ASSERT_TRUE(next && next->type == nir_instr_type_intrinsic);
               EXPECT_EQ(nir_instr_as_intrinsic(next)->intrinsic,
                         nir_intrinsic_fence_pbe_to_tex_agx);
               fallback_store_blocks++;
            }
         }
      }
      EXPECT_EQ(store_global_blocks, 1u);
      EXPECT_EQ(fallback_store_blocks, 1u);

      /* Also verify NO fence_mem_to_tex_agx was hoisted into the block
       * immediately preceding the raw_if. */
      unsigned hoisted_fences = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_if *nif = nir_block_get_following_if(block);
         if (!nif)
            continue;
         nir_instr *last = nir_block_last_instr(block);
         if (last && last->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(last)->intrinsic ==
                nir_intrinsic_fence_mem_to_tex_agx) {
            /* Check if nif is the raw_if (whose then_list has store_global) */
            nir_foreach_block_in_cf_node(tb, &nif->cf_node) {
               nir_foreach_instr(ti, tb) {
                  if (ti->type == nir_instr_type_intrinsic &&
                      nir_instr_as_intrinsic(ti)->intrinsic ==
                         nir_intrinsic_store_global)
                     hoisted_fences++;
               }
            }
         }
      }
      EXPECT_EQ(hoisted_fences, 0u);
      ralloc_free(b.shader);
   }

   /* 2. Raw storage texel buffer store followed by a 2D txf texture read:
    *    fence_mem_to_tex_agx MUST be emitted between the raw device-memory
    *    store and the texture-cache read. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "raw store then 2d txf");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *pbe_handle = nir_bindless_image_agx(
         &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
         .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_bindless_image_store(
         &b, pbe_handle, coord, zero, nir_imm_ivec4(&b, 7, 8, 9, 10), zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF,
         .format = PIPE_FORMAT_R32G32B32A32_UINT, .src_type = nir_type_uint32);

      nir_tex_instr *tex = nir_tex_instr_create(b.shader, 3);
      tex->op = nir_texop_txf;
      tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
      tex->dest_type = nir_type_uint32;
      tex->coord_components = 2;
      tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord,
                                        nir_vec2(&b, idx, zero));
      tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_lod, zero);
      tex->src[2] = nir_tex_src_for_ssa(
         nir_tex_src_texture_handle,
         nir_bindless_image_agx(&b, zero, .desc_set = 1));
      nir_def_init(&tex->instr, &tex->def, 4, 32);
      nir_builder_instr_insert(&b, &tex->instr);
      nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, true);

      BufferGraphEvaluator eval;
      eval.use_handle_offset = true;
      eval.index = 3;
      eval.elements = 16;
      eval.tail = 0;
      eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
      eval.list(&nir_shader_get_entrypoint(b.shader)->body);

      EXPECT_EQ(eval.storage_raw_writes, 1u);
      EXPECT_EQ(eval.pbe_stores, 0u);
      EXPECT_EQ(eval.texture_reads, 1u);
      /* Must see raw_store -> fence_mem -> txf in order! */
      auto it_store = std::find(eval.events.begin(), eval.events.end(), "raw_store");
      auto it_fence = std::find(eval.events.begin(), eval.events.end(), "fence_mem");
      auto it_txf = std::find(eval.events.begin(), eval.events.end(), "txf");
      ASSERT_NE(it_store, eval.events.end());
      ASSERT_NE(it_fence, eval.events.end());
      ASSERT_NE(it_txf, eval.events.end());
      EXPECT_LT(it_store, it_fence);
      EXPECT_LT(it_fence, it_txf);
      ralloc_free(b.shader);
   }

   /* 3. Non-32-bit (16-bit) and 64-bit storage texel buffers do NOT take the
    *    32-bit fast raw path. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "storage buf 16bit ignore");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *tex_handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *loaded = nir_bindless_image_load(
         &b, 4, 16, tex_handle, coord, zero, zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_NONE,
         .access = ACCESS_NON_WRITEABLE, .dest_type = nir_type_uint16);
      nir_store_global(&b, nir_u2u32(&b, loaded), nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, true);

      BufferGraphEvaluator eval;
      eval.use_handle_offset = true;
      eval.index = 2;
      eval.elements = 16;
      eval.tail = 3;
      eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_R32;
      eval.list(&nir_shader_get_entrypoint(b.shader)->body);
      EXPECT_EQ(eval.storage_raw_reads, 0u);
      EXPECT_EQ(eval.texture_reads, 1u);
      ralloc_free(b.shader);
   }
}

/* Buffer format grouping stays active with sparse_buffer_residency enabled:
 * non-sparse RAW_RGBA32 batches skip residency checks completely, while
 * RAW_NONE and RAW_LONG_* still mask unbound pages on sparse views. */
TEST(BufferFormatGroups, GroupsWithSparseResidencyAndPreservesSparseMasking)
{
   const uint32_t elsize_log2 = 4, texels_per_page = AIL_PAGESIZE / 16;
   const uint32_t map =
      (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
       << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
      elsize_log2;

   for (bool is_vertex : {false, true}) {
      for (nir_alu_type type : {nir_type_uint32, nir_type_float32}) {
         SCOPED_TRACE(::testing::Message()
                      << (is_vertex ? "VS" : "CS") << " type " << type);
         nir_builder b = nir_builder_init_simple_shader(
            is_vertex ? MESA_SHADER_VERTEX : MESA_SHADER_COMPUTE,
            &agx_nir_options, "sparse buffer format group");
         nir_def *input = is_vertex
            ? nir_load_vertex_id(&b)
            : nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *handle = nir_imm_int(&b, 7);
         nir_def *lod = nir_imm_int(&b, 0);
         const unsigned count = is_vertex ? 2 : 4;
         std::vector<nir_def *> reads;
         for (unsigned i = 0; i < count; ++i)
            reads.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, input, i),
                                         lod, type)->def);
         for (unsigned i = 0; i < count; ++i)
            nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));

         lower_buffer_shader(b.shader, true, false);
         auto choices = format_choices(b.shader);
         ASSERT_EQ(choices.size(), 1u);
         if (type == nir_type_float32) {
            EXPECT_EQ(count_long_reads(&choices[0]->then_list), 0u);
            EXPECT_EQ(count_long_reads(&choices[0]->else_list), 0u);
         }

         /* 1. Plain RAW_RGBA32: batched, zero residency map reads. */
         {
            BufferGraphEvaluator eval;
            eval.index = 4;
            eval.elements = 4 * texels_per_page;
            eval.tail = 0;
            eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
            eval.sparse = 0;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            EXPECT_EQ(eval.map_reads, 0u);
            EXPECT_EQ(eval.rgba_reads, count);
            ASSERT_EQ(eval.outputs.size(), count);
            for (unsigned i = 0; i < count; ++i) {
               for (unsigned c = 0; c < 4; ++c)
                  EXPECT_EQ(eval.outputs[i][c],
                            BufferGraphEvaluator::raw_word(uint64_t(4 + i) * 4 + c));
            }
         }

         /* 2. Sparse RAW_NONE: bound page 0 returns texture, unbound page 1 returns 0. */
         for (uint32_t page : {0u, 1u}) {
            BufferGraphEvaluator eval;
            eval.index = page * texels_per_page;
            eval.elements = 4 * texels_per_page;
            eval.tail = 0;
            eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
            eval.sparse = map;
            eval.bound_pages = 0x5; /* pages 0 and 2 bound, page 1 unbound */
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            EXPECT_EQ(eval.map_reads, count);
            ASSERT_EQ(eval.outputs.size(), count);
            for (unsigned i = 0; i < count; ++i) {
               for (unsigned c = 0; c < 4; ++c) {
                  uint32_t expected = page == 0
                     ? BufferGraphEvaluator::texture_word(eval.index + i, c)
                     : 0u;
                  EXPECT_EQ(eval.outputs[i][c], expected);
               }
            }
         }

         /* 3. Sparse RAW_LONG_RGBA32: goes through residency masking (never
          *    the unmasked RAW_RGBA32 batch when sparse_buffer_residency is on). */
         for (uint32_t page : {0u, 1u}) {
            BufferGraphEvaluator eval;
            eval.index = page * texels_per_page;
            eval.elements = 4 * texels_per_page;
            eval.tail = 0;
            eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32;
            eval.sparse = map;
            eval.bound_pages = 0x5;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            EXPECT_EQ(eval.map_reads, count);
            ASSERT_EQ(eval.outputs.size(), count);
            for (unsigned i = 0; i < count; ++i) {
               for (unsigned c = 0; c < 4; ++c) {
                  uint32_t expected = page == 0
                     ? BufferGraphEvaluator::raw_word(uint64_t(eval.index + i) * 4 + c)
                     : 0u;
                  EXPECT_EQ(eval.outputs[i][c], expected);
               }
            }
         }

         ralloc_free(b.shader);
      }
   }
}

/* Standalone float32 uniform texel buffer reads (scalar .x and vec4) avoid
 * libagx_buffer_raw_load and compute exact 64-bit addresses past 2^30 elements. */
TEST(BufferFormatGroups, FastLongFloat32UniformReadsAvoidSwitchAndHandle64BitCoords)
{
   for (unsigned comps : {1u, 4u}) {
      SCOPED_TRACE(comps);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "float32 long uniform fetch");
      nir_def *idx = nir_load_vertex_id(&b);
      nir_tex_instr *tex =
         buffer_fetch(&b, nir_imm_int(&b, 7), idx, nir_imm_int(&b, 0),
                      nir_type_float32);
      nir_def *out = comps == 1 ? nir_channel(&b, &tex->def, 0) : &tex->def;
      nir_store_global(&b, out, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, false);
      EXPECT_EQ(count_long_reads(&nir_shader_get_entrypoint(b.shader)->body), 0u);

      for (const auto &cfg : std::array<std::pair<uint32_t, unsigned>, 3>{{
              {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 1},
              {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, 2},
              {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4},
           }}) {
         for (uint32_t coord : {3u, (1u << 30) + 5u, (1u << 31) + 9u}) {
            BufferGraphEvaluator eval;
            eval.index = coord;
            eval.elements = coord + 1u;
            eval.tail = 0;
            eval.rgb32 = cfg.first;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            ASSERT_EQ(eval.outputs.size(), 1u);
            const uint64_t word = uint64_t(coord) * cfg.second;
            for (unsigned c = 0; c < comps; ++c) {
               uint32_t expected = c < cfg.second
                  ? BufferGraphEvaluator::raw_word(word + c)
                  : (c == 3 ? 0x3f800000u : 0u);
               EXPECT_EQ(eval.outputs[0][c], expected);
            }
         }
      }
      ralloc_free(b.shader);
   }
}

/* Formatless float32 and typed R32/RG32/RGBA32_UINT storage texel buffer loads
 * and stores fold RAW_LONG_{R32,RG32,RGBA32} directly into the fast raw path
 * with 64-bit offset math and zero libagx_buffer_raw_{load,store} switch. */
TEST(BufferFormatGroups, FastLongStorageTexelBuffersAvoidSwitchAndHandle64BitCoords)
{
   const struct {
      enum pipe_format fmt;
      nir_alu_type type;
      uint32_t long_kind;
      unsigned stride;
      unsigned read_comps;
   } cases[] = {
      {PIPE_FORMAT_NONE, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 1, 1},
      {PIPE_FORMAT_NONE, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, 2, 1},
      {PIPE_FORMAT_NONE, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4, 1},
      {PIPE_FORMAT_NONE, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 1, 4},
      {PIPE_FORMAT_NONE, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, 2, 4},
      {PIPE_FORMAT_NONE, nir_type_float32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4, 4},
      {PIPE_FORMAT_R32_UINT, nir_type_uint32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 1, 4},
      {PIPE_FORMAT_R32G32_UINT, nir_type_uint32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, 2, 4},
      {PIPE_FORMAT_R32G32B32A32_UINT, nir_type_uint32, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4, 4},
   };

   for (const auto &tc : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "kind=" << tc.long_kind << " comps=" << tc.read_comps);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "fast long storage buf");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *tex_h = nir_bindless_image_agx(&b, zero, .desc_set = 0);
      nir_def *pbe_h = nir_bindless_image_agx(
         &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
         .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);

      nir_def *wval = nir_imm_ivec4(&b, 0x11111111, 0x22222222, 0x33333333, 0x44444444);
      nir_bindless_image_store(
         &b, pbe_h, coord, zero, wval, zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = tc.fmt,
         .src_type = tc.type);
      nir_def *loaded = nir_bindless_image_load(
         &b, 4, 32, tex_h, coord, zero, zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = tc.fmt,
         .dest_type = tc.type);
      nir_def *out = tc.read_comps == 1 ? nir_channel(&b, loaded, 0) : loaded;
      nir_store_global(&b, out, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, false);
      EXPECT_EQ(count_long_reads(&nir_shader_get_entrypoint(b.shader)->body), 0u);

      const uint32_t coord_hi = (1u << 30) + 13u;
      /* In-bounds at high 64-bit offset */
      {
         BufferGraphEvaluator eval;
         eval.use_handle_offset = true;
         eval.index = coord_hi;
         eval.elements = coord_hi + 1u;
         eval.tail = 0;
         eval.rgb32 = tc.long_kind;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.storage_raw_writes, 1u);
         EXPECT_EQ(eval.storage_raw_reads, 1u);
         EXPECT_EQ(eval.pbe_stores, 0u);
         EXPECT_EQ(eval.texture_reads, 0u);
         ASSERT_EQ(eval.outputs.size(), 1u);
         const uint32_t expected_words[4] = {
            0x11111111u, 0x22222222u, 0x33333333u, 0x44444444u};
         const uint32_t one = tc.type == nir_type_float32 ? 0x3f800000u : 1u;
         for (unsigned c = 0; c < tc.read_comps; ++c) {
            uint32_t exp = c < tc.stride ? expected_words[c] : (c == 3 ? one : 0u);
            EXPECT_EQ(eval.outputs[0][c], exp);
         }
      }
      /* Out-of-bounds: zero writes, OOB load returns (0, 0, 0, RGBA32 ? 0 : one) */
      {
         BufferGraphEvaluator eval;
         eval.use_handle_offset = true;
         eval.index = coord_hi;
         eval.elements = coord_hi;
         eval.tail = 0;
         eval.rgb32 = tc.long_kind;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.storage_raw_writes, 0u);
         EXPECT_EQ(eval.storage_raw_reads, 0u);
         ASSERT_EQ(eval.outputs.size(), 1u);
         const uint32_t one = tc.type == nir_type_float32 ? 0x3f800000u : 1u;
         for (unsigned c = 0; c < tc.read_comps; ++c) {
            uint32_t exp = (c == 3 && tc.stride < 4) ? one : 0u;
            EXPECT_EQ(eval.outputs[0][c], exp);
         }
      }
      ralloc_free(b.shader);
   }
}

/* Verify buffer_texel_resident() exact 64-bit byte-offset shift and 32-bit
 * bitmap word indexing across all element sizes (1..16 B) including high
 * indices where (uint64_t)element << elsize_log2 carries past bit 32 and
 * bitmap words beyond page 32. */
TEST(BufferResidency, HighElementCarryAcrossAllElementSizes)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "sparse high index carry");
   nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_tex_instr *tex =
      buffer_fetch(&b, nir_imm_int(&b, 7), idx, nir_imm_int(&b, 0),
                   nir_type_float32);
   nir_store_global(&b, &tex->def, nir_imm_int64(&b, 0x200000));
   lower_buffer_shader(b.shader, true, false);

   for (uint32_t elsize_log2 = 0; elsize_log2 <= 4; ++elsize_log2) {
      SCOPED_TRACE(elsize_log2);
      const uint32_t map =
         (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
          << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
         elsize_log2;
      /* Pick an element index whose shifted offset exceeds 4 GiB whenever
       * elsize_log2 > 0, and stays non-zero for elsize_log2 == 0. */
      const uint32_t elem = UINT32_C(0xc0012345);
      const uint64_t byte_off = uint64_t(elem) << elsize_log2;
      const uint64_t access = UINT64_C(0x100000) + byte_off;
      /* Put access on page 37 (bitmap word 1, bit 5) relative to resource_base. */
      const uint32_t target_page = 37u;
      const uint64_t res_base =
         (access & ~uint64_t(AIL_PAGESIZE - 1)) - uint64_t(target_page) * AIL_PAGESIZE;

      for (bool bound : {false, true}) {
         BufferGraphEvaluator eval;
         eval.index = elem;
         eval.elements = elem + 1u;
         eval.tail = 0;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
         eval.sparse = map;
         eval.map_resource_base = res_base;
         eval.map_page_count = 64u;
         eval.bound_pages = 0u;
         eval.extra_bitmap_words[1] = bound ? (1u << (target_page - 32u)) : 0u;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.map_reads, 1u);
         ASSERT_EQ(eval.outputs.size(), 1u);
         for (unsigned c = 0; c < 4; ++c) {
            uint32_t exp = bound ? BufferGraphEvaluator::texture_word(elem, c) : 0u;
            EXPECT_EQ(eval.outputs[0][c], exp);
         }
      }
   }
   ralloc_free(b.shader);
}

/* Verify that 2- and 3-fetch compute scalar .x groups lower to a single
 * uniform outer if (is_raw && size != 0) with back-to-back clamped constant
 * loads and zero 2D texture fallback on non-empty raw views, while preserving
 * empty-view safety (zero raw reads) and sparse residency on RAW_NONE. */
TEST(BufferFormatGroups, ComputeScalarXPairGroupsIntoSingleUniformBranch)
{
   for (unsigned count : {2u, 3u}) {
      for (bool sparse_feature : {false, true}) {
         for (nir_alu_type type : {nir_type_uint32, nir_type_float32}) {
            SCOPED_TRACE(::testing::Message()
                         << "count=" << count << " sparse=" << sparse_feature
                         << " type=" << type);
            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "compute scalar x pair");
            nir_def *idx =
               nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *handle =
               nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
            nir_def *lod = nir_imm_int(&b, 0);
            std::vector<nir_def *> vals;
            for (unsigned i = 0; i < count; ++i) {
               nir_def *c = i == 0 ? idx : nir_ior_imm(&b, idx, i);
               nir_def *v = &buffer_fetch(&b, handle, c, lod, type)->def;
               vals.push_back(nir_channel(&b, v, 0));
            }
            for (unsigned i = 0; i < count; ++i)
               nir_store_global(&b, vals[i], nir_imm_int64(&b, 0x200000 + 4 * i));

            lower_buffer_shader(b.shader, sparse_feature, true);
            nir_divergence_analysis(b.shader);

            unsigned if_count = 0;
            nir_if *outer_if = NULL;
            nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
               nir_if *nif = nir_block_get_following_if(block);
               if (nif) {
                  ++if_count;
                  if (!outer_if)
                     outer_if = nif;
               }
            }
            ASSERT_NE(outer_if, nullptr);
            /* The outer branch must be dispatch-uniform (no divergent OOB). */
            EXPECT_FALSE(outer_if->condition.ssa->divergent);
            if (!sparse_feature) {
               EXPECT_EQ(if_count, 1u);
            }

            for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                                  AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                                  AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                                  AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                                  AGX_G17P_BUFFER_TEXTURE_RAW_RG32}) {
               const unsigned stride =
                  mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32      ? 1u
                  : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32   ? 2u
                  : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32  ? 3u
                  : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u
                                                               : 0u;
               for (uint32_t elements : {0u, 1u, 2u, 37u}) {
                  for (uint32_t index : {0u, 1u, 35u, 36u, 37u, UINT32_MAX}) {
                     BufferGraphEvaluator eval;
                     eval.index = index;
                     eval.elements = elements;
                     eval.tail = 3;
                     eval.rgb32 = mode;
                     eval.list(&nir_shader_get_entrypoint(b.shader)->body);
                     ASSERT_EQ(eval.outputs.size(), count);
                     if (mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
                         elements > 0) {
                        EXPECT_EQ(eval.raw_reads + eval.rgba_reads, count);
                        EXPECT_EQ(eval.texture_reads, 0u);
                        EXPECT_EQ(eval.tail_reads, 0u);
                        EXPECT_EQ(eval.map_reads, 0u);
                        for (unsigned i = 0; i < count; ++i) {
                           uint32_t c = i == 0 ? index : (index | i);
                           uint32_t exp =
                              c < elements
                                 ? BufferGraphEvaluator::raw_word(uint64_t(c) *
                                                                  stride)
                                 : 0u;
                           EXPECT_EQ(eval.outputs[i][0], exp);
                        }
                     } else {
                        EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 0u);
                        EXPECT_EQ(eval.texture_reads, count);
                        for (unsigned i = 0; i < count; ++i) {
                           uint32_t c = i == 0 ? index : (index | i);
                           uint32_t eff = c >= elements ? UINT32_MAX : c + 3u;
                           EXPECT_EQ(eval.outputs[i][0],
                                     BufferGraphEvaluator::texture_word(eff, 0));
                        }
                     }
                  }
               }
            }
            ralloc_free(b.shader);
         }
      }
   }
}

/* Verify that a 5-fetch multi-component fast-raw group lowers the non-RGBA32
 * path to ONE single 3-way uniform format switch (preventing uniform-mode
 * unswitch blowup) and a single branchless-format clamped OOB fallback with
 * zero 2D texture reads inside the raw branch. */
TEST(BufferFormatGroups, NonRgba32BatchSingleSwitchAndBranchlessOob)
{
   for (bool shared_base : {true, false}) {
      for (nir_alu_type type : {nir_type_uint32, nir_type_float32}) {
         SCOPED_TRACE(::testing::Message()
                      << "shared_base=" << shared_base << " type=" << type);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "5-fetch non-rgba32 batch");
         nir_def *idx =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *handle =
            nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
         nir_def *lod = nir_imm_int(&b, 0);
         const uint32_t deltas[5] = {0u, 1u, 2u, 4u, 5u};
         std::vector<nir_def *> reads;
         for (unsigned i = 0; i < 5; ++i) {
            nir_def *c = shared_base
                            ? nir_iadd_imm(&b, idx, deltas[i])
                            : nir_ixor(&b, idx, nir_imm_int(&b, deltas[i]));
            reads.push_back(&buffer_fetch(&b, handle, c, lod, type)->def);
         }
         for (unsigned i = 0; i < 5; ++i)
            nir_store_global(&b, reads[i], nir_imm_int64(&b, 0x200000 + 16 * i));

         lower_buffer_shader(b.shader, false, true);
         auto choices = format_choices(b.shader);
         ASSERT_EQ(choices.size(), 1u);
         EXPECT_EQ(count_path(&choices[0]->then_list, false), 0u);
         EXPECT_EQ(count_path(&choices[0]->then_list, true), 5u);

         /* Count RAW_R32 and RAW_RG32 format comparisons across the shader:
          * must be <= 1 each (never duplicated per element). */
         unsigned r32_cmps = 0, rg32_cmps = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_if *nif = nir_block_get_following_if(block);
            if (!nif)
               continue;
            nir_alu_instr *cond = nir_src_as_alu(nif->condition);
            if (!cond || cond->op != nir_op_ieq)
               continue;
            for (unsigned s = 0; s < 2; ++s) {
               if (is_metadata(cond->src[s].src.ssa,
                               AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET)) {
                  nir_scalar imm =
                     nir_scalar_resolved(cond->src[1 - s].src.ssa, 0);
                  if (nir_scalar_is_const(imm)) {
                     uint64_t v = nir_scalar_as_uint(imm);
                     if (v == AGX_G17P_BUFFER_TEXTURE_RAW_R32)
                        ++r32_cmps;
                     else if (v == AGX_G17P_BUFFER_TEXTURE_RAW_RG32)
                        ++rg32_cmps;
                  }
               }
            }
         }
         EXPECT_EQ(r32_cmps, 1u);
         EXPECT_EQ(rg32_cmps, 1u);

         const uint32_t one_bits = type == nir_type_float32 ? 0x3f800000u : 1u;
         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_NONE}) {
            const unsigned comps =
               mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32      ? 1u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32   ? 2u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32  ? 3u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u
                                                            : 0u;
            for (uint32_t elements : {0u, 1u, 2u, 37u}) {
               for (uint32_t index : {0u, 1u, 33u, 36u, 37u, UINT32_MAX}) {
                  BufferGraphEvaluator eval;
                  eval.index = index;
                  eval.elements = elements;
                  eval.tail = 3;
                  eval.rgb32 = mode;
                  eval.list(&nir_shader_get_entrypoint(b.shader)->body);
                  ASSERT_EQ(eval.outputs.size(), 5u);
                  if (mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
                     EXPECT_EQ(eval.texture_reads, 0u);
                     if (elements == 0u) {
                        EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 0u);
                     }
                  } else {
                     EXPECT_EQ(eval.raw_reads + eval.rgba_reads, 0u);
                     EXPECT_EQ(eval.texture_reads, 5u);
                  }
                  for (unsigned i = 0; i < 5; ++i) {
                     uint32_t c =
                        shared_base ? (index + deltas[i]) : (index ^ deltas[i]);
                     for (unsigned ch = 0; ch < 4; ++ch) {
                        uint32_t exp;
                        if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
                           uint32_t eff = c >= elements ? UINT32_MAX : c + 3u;
                           exp = BufferGraphEvaluator::texture_word(eff, ch);
                        } else if (c < elements) {
                           exp = ch < comps
                                    ? BufferGraphEvaluator::raw_word(
                                         uint64_t(c) * comps + ch)
                                    : (ch == 3 ? one_bits : 0u);
                        } else {
                           exp = (ch == 3 && comps < 4) ? one_bits : 0u;
                        }
                        EXPECT_EQ(eval.outputs[i][ch], exp);
                     }
                  }
               }
            }
         }
         ralloc_free(b.shader);
      }
   }
}

/* Adversarial contrasting-workload & exclusion tests:
 * 1. No-preamble generation skips single/pair clamped raw lowering so main
 *    shader does not hold size/last/coord in extra GPRs, while still batching
 *    multi-component non-RGBA32 groups.
 * 2. Integer scalar .x pairs with long views enabled (RAW_LONG_R8/R16/...)
 *    must not be collapsed into 32-bit-only fast-raw scalar batching.
 * 3. Float32 scalar .x pairs with both long views and sparse residency enabled
 *    must keep per-texel sparse residency masking. */
TEST(BufferFormatGroups, AdversarialContrastingWorkloadsAndExclusions)
{
   /* 1. No-preamble mode: single scalar .x keeps divergent in-bounds branch
    * (no umin clamping in main shader). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "no-preamble single scalar x");
      nir_def *idx =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      nir_def *v =
         &buffer_fetch(&b, handle, idx, nir_imm_int(&b, 0), nir_type_float32)
             ->def;
      nir_store_global(&b, nir_channel(&b, v, 0), nir_imm_int64(&b, 0x200000));

      unsigned gen = 10 | AGX_NIR_TEXTURE_GENERATION_G18G |
                     AGX_NIR_TEXTURE_NO_LONG_BUFFER;
      EXPECT_TRUE(agx_nir_lower_texture_with_buffer_metadata(b.shader, gen,
                                                             false, 0, false));
      nir_validate_shader(b.shader, "no-preamble single scalar x");

      unsigned umin_count = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type == nir_instr_type_alu &&
                nir_instr_as_alu(instr)->op == nir_op_umin)
               ++umin_count;
         }
      }
      EXPECT_EQ(umin_count, 0u);
      ralloc_free(b.shader);
   }

   /* 2. Integer scalar .x pair with long views enabled: must not enter
    * fast-raw-only scalar batch (needs libagx_buffer_raw_load for RAW_LONG_R8). */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "int scalar pair long views");
      nir_def *idx =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      nir_def *v0 =
         &buffer_fetch(&b, handle, idx, nir_imm_int(&b, 0), nir_type_uint32)
             ->def;
      nir_def *v1 =
         &buffer_fetch(&b, handle, nir_iadd_imm(&b, idx, 1), nir_imm_int(&b, 0),
                       nir_type_uint32)
             ->def;
      nir_store_global(&b, nir_channel(&b, v0, 0), nir_imm_int64(&b, 0x200000));
      nir_store_global(&b, nir_channel(&b, v1, 0), nir_imm_int64(&b, 0x200004));

      lower_buffer_shader(b.shader, false, false);
      EXPECT_TRUE(format_choices(b.shader).empty());
      EXPECT_EQ(count_long_reads(&nir_shader_get_entrypoint(b.shader)->body),
                2u);
      ralloc_free(b.shader);
   }

   /* 3. Float32 scalar .x pair with long views + sparse residency enabled:
    * must preserve residency map checks for sparse RAW_LONG_R32 views. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "float scalar pair long sparse");
      nir_def *idx =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      nir_def *v0 =
         &buffer_fetch(&b, handle, idx, nir_imm_int(&b, 0), nir_type_float32)
             ->def;
      nir_def *v1 =
         &buffer_fetch(&b, handle, nir_iadd_imm(&b, idx, 1), nir_imm_int(&b, 0),
                       nir_type_float32)
             ->def;
      nir_store_global(&b, nir_channel(&b, v0, 0), nir_imm_int64(&b, 0x200000));
      nir_store_global(&b, nir_channel(&b, v1, 0), nir_imm_int64(&b, 0x200004));

      lower_buffer_shader(b.shader, true, false);
      const uint32_t map =
         (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
          << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
         2u;
      BufferGraphEvaluator eval;
      eval.index = (AIL_PAGESIZE >> 2) + 1u;
      eval.elements = 4u * (AIL_PAGESIZE >> 2);
      eval.tail = 0;
      eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32;
      eval.sparse = map;
      eval.bound_pages = 0x5; /* page 1 unbound */
      eval.list(&nir_shader_get_entrypoint(b.shader)->body);
      ASSERT_EQ(eval.outputs.size(), 2u);
      EXPECT_EQ(eval.map_reads, 2u);
      EXPECT_EQ(eval.outputs[0][0], 0u);
      EXPECT_EQ(eval.outputs[1][0], 0u);
      ralloc_free(b.shader);
   }
}

/* Verify that compute grouping across interleaved post-only consumers caps
 * live result components at MAX_INTERLEAVED_COMPS (16), splitting wide
 * interleaved accumulation chains (e.g. 5 or 12 vec4 fetches) into bounded
 * 4-fetch groups while leaving contiguous fetch runs uncapped up to MAX_TEX. */
TEST(BufferFormatGroups, InterleavedComputeGroupingCappedByLiveComponents)
{
   for (unsigned count : {4u, 5u, 12u}) {
      SCOPED_TRACE(count);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "interleaved vec4 acc");
      nir_def *idx =
         nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
      nir_def *lod = nir_imm_int(&b, 0);
      nir_def *acc = nir_imm_zero(&b, 4, 32);
      for (unsigned i = 0; i < count; ++i) {
         nir_def *v =
            &buffer_fetch(&b, handle, nir_iadd_imm(&b, idx, i), lod,
                          nir_type_uint32)
                ->def;
         /* Interleaved consumer after each fetch. */
         acc = nir_iadd(&b, acc, nir_imul_imm(&b, v, i + 1u));
      }
      nir_store_global(&b, acc, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, true);
      auto choices = format_choices(b.shader);
      EXPECT_EQ(choices.size(), count / 4u);

      /* Verify bit-exact accumulation for RGBA32 and R32 across OOB/in-bounds. */
      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_R32}) {
         const unsigned comps =
            mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u : 1u;
         for (uint32_t elements : {0u, 3u, 37u}) {
            BufferGraphEvaluator eval;
            eval.index = 1;
            eval.elements = elements;
            eval.tail = 0;
            eval.rgb32 = mode;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            ASSERT_EQ(eval.outputs.size(), 1u);
            uint32_t exp[4] = {0, 0, 0, 0};
            for (unsigned i = 0; i < count; ++i) {
               uint32_t c = 1u + i;
               for (unsigned ch = 0; ch < 4; ++ch) {
                  uint32_t w;
                  if (c < elements) {
                     w = ch < comps
                            ? BufferGraphEvaluator::raw_word(uint64_t(c) *
                                                                comps +
                                                             ch)
                            : (ch == 3 ? 1u : 0u);
                  } else if (elements > 0 || (i / 4u) < (count / 4u)) {
                     w = (ch == 3 && comps < 4) ? 1u : 0u;
                  } else {
                     w = BufferGraphEvaluator::texture_word(UINT32_MAX, ch);
                  }
                  exp[ch] += w * (i + 1u);
               }
            }
            for (unsigned ch = 0; ch < 4; ++ch)
               EXPECT_EQ(eval.outputs[0][ch], exp[ch]);
         }
      }
      ralloc_free(b.shader);
   }
}

/* Verify that when a compute group crosses interleaved consumers, independent
 * per-fetch two-input weights (not needed by any fetch) are sunk AFTER the
 * lowered group instead of hoisted across the format/phi diamond. */
TEST(BufferFormatGroups, InterleavedComputeSinksIndependentWeightsAfterGroup)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "interleaved independent weights");
   nir_def *gid = nir_load_global_invocation_id(&b, 32);
   nir_def *idx = nir_channel(&b, gid, 0);
   nir_def *in_a = nir_iadd_imm(&b, idx, 3);
   nir_def *in_b = nir_ixor(&b, idx, nir_imm_int(&b, 0x55));
   nir_def *handle =
      nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
   nir_def *lod = nir_imm_int(&b, 0);

   nir_def *acc = nir_imm_int(&b, 0);
   for (unsigned i = 0; i < 3; ++i) {
      nir_def *f = nir_channel(
         &b,
         &buffer_fetch(&b, handle, nir_iadd_imm(&b, idx, i), lod,
                       nir_type_uint32)
             ->def,
         0);
      /* Two-input weight independent of the fetch, used only by the consumer. */
      nir_def *wa = nir_iadd_imm(&b, in_a, i * 7u + 1u);
      nir_def *wb = nir_ixor(&b, in_b, nir_imm_int(&b, i * 13u + 5u));
      nir_def *w = nir_imul(&b, wa, wb);
      acc = nir_iadd(&b, acc, nir_imul(&b, w, f));
   }
   nir_store_global(&b, acc, nir_imm_int64(&b, 0x200000));

   lower_buffer_shader(b.shader, false, true);

   /* Find the single outer if and verify all weight imuls (from i = 1, 2;
    * i = 0 precedes no later hoisted fetch, and all 3 weights are after
    * the outer if once i >= 1 is sunk; i = 0 was also inside span[k>=1]). */
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_metadata_require(impl, nir_metadata_block_index);
   nir_block *if_header = NULL;
   nir_block *after_if = NULL;
   foreach_list_typed(nir_cf_node, node, node, &impl->body) {
      if (node->type == nir_cf_node_if) {
         if_header = nir_cf_node_as_block(nir_cf_node_prev(node));
         after_if = nir_cf_node_as_block(nir_cf_node_next(node));
         break;
      }
   }
   ASSERT_NE(if_header, nullptr);
   ASSERT_NE(after_if, nullptr);

   /* Zero imul instructions should be hoisted into blocks before the if;
    * all weight * fetch and wa * wb imuls must live after the if. */
   unsigned imul_before_if = 0;
   unsigned imul_after_if = 0;
   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_alu ||
             nir_instr_as_alu(instr)->op != nir_op_imul)
            continue;
         if (block->index <= if_header->index)
            ++imul_before_if;
         else if (block->index >= after_if->index)
            ++imul_after_if;
      }
   }
   EXPECT_EQ(imul_before_if, 0u);
   EXPECT_EQ(imul_after_if, 6u);

   /* Verify bit-exact evaluation. */
   for (uint32_t elements : {0u, 2u, 37u}) {
      BufferGraphEvaluator eval;
      eval.index = 1;
      eval.elements = elements;
      eval.tail = 0;
      eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_R32;
      eval.list(&impl->body);
      ASSERT_EQ(eval.outputs.size(), 1u);
      uint32_t exp = 0;
      uint32_t a = 1u + 3u;
      uint32_t b_val = 1u ^ 0x55u;
      for (unsigned i = 0; i < 3; ++i) {
         uint32_t c = 1u + i;
         uint32_t f =
            c < elements ? BufferGraphEvaluator::raw_word(c) : 0u;
         uint32_t w = (a + i * 7u + 1u) * (b_val ^ (i * 13u + 5u));
         exp += w * f;
      }
      EXPECT_EQ(eval.outputs[0][0], exp);
   }
   ralloc_free(b.shader);
}

/* Verify that larger (>= 4) contiguous scalar .x groups retain the batched
 * RGBA32/non-RGBA32 shared-offset fast path (immediate byte offsets, single
 * bounds check) instead of falling into per-fetch stride-multiply scalar
 * batching. */
TEST(BufferFormatGroups, LargeScalarXGroupPreservesSharedOffsetFastPath)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "8-fetch scalar x shared offset");
   nir_def *idx =
      nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
   nir_def *handle =
      nir_bindless_image_agx(&b, nir_imm_int(&b, 0), .desc_set = 1);
   nir_def *lod = nir_imm_int(&b, 0);
   std::vector<nir_def *> vals;
   for (unsigned i = 0; i < 8; ++i) {
      nir_def *v =
         &buffer_fetch(&b, handle, nir_iadd_imm(&b, idx, i), lod,
                       nir_type_float32)
             ->def;
      vals.push_back(nir_channel(&b, v, 0));
   }
   for (unsigned i = 0; i < 8; ++i)
      nir_store_global(&b, vals[i], nir_imm_int64(&b, 0x200000 + 4 * i));

   lower_buffer_shader(b.shader, false, true);
   auto choices = format_choices(b.shader);
   ASSERT_EQ(choices.size(), 1u);
   EXPECT_EQ(count_path(&choices[0]->then_list, false), 0u);

   for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                         AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                         AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                         AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                         AGX_G17P_BUFFER_TEXTURE_RAW_NONE}) {
      const unsigned comps =
         mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32      ? 1u
         : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32   ? 2u
         : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32  ? 3u
         : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 4u
                                                      : 0u;
      for (uint32_t elements : {0u, 3u, 37u}) {
         BufferGraphEvaluator eval;
         eval.index = 2;
         eval.elements = elements;
         eval.tail = 3;
         eval.rgb32 = mode;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         ASSERT_EQ(eval.outputs.size(), 8u);
         for (unsigned i = 0; i < 8; ++i) {
            uint32_t c = 2u + i;
            uint32_t exp;
            if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
               uint32_t eff = c >= elements ? UINT32_MAX : c + 3u;
               exp = BufferGraphEvaluator::texture_word(eff, 0);
            } else if (c < elements) {
               exp = BufferGraphEvaluator::raw_word(uint64_t(c) * comps);
            } else {
               exp = 0u;
            }
            EXPECT_EQ(eval.outputs[i][0], exp);
         }
      }
   }
   ralloc_free(b.shader);
}
