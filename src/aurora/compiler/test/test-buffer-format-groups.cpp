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
is_metadata_or_masked(nir_def *def, unsigned offset)
{
   if (is_metadata(def, offset))
      return true;
   nir_alu_instr *alu = nir_src_as_alu(nir_src_for_ssa(def));
   if (!alu || alu->op != nir_op_iand)
      return false;
   return is_metadata(alu->src[0].src.ssa, offset) ||
          is_metadata(alu->src[1].src.ssa, offset);
}

static bool
is_format_choice(nir_if *nif)
{
   nir_alu_instr *cond = nir_src_as_alu(nif->condition);
   if (!cond || (cond->op != nir_op_ine && cond->op != nir_op_ieq))
      return false;
   int meta_src = -1;
   if (is_metadata_or_masked(cond->src[0].src.ssa,
                             AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET))
      meta_src = 0;
   else if (is_metadata_or_masked(cond->src[1].src.ssa,
                                  AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET))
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
                    bool no_long_buffer = false, bool sparse_stores = false)
{
   nir_validate_shader(shader, "before buffer format groups");
   unsigned gen = 9 | (no_long_buffer ? AGX_NIR_TEXTURE_NO_LONG_BUFFER : 0u) |
                  (sparse_stores ? AGX_NIR_TEXTURE_SPARSE_BUFFER_STORES : 0u);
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
   static constexpr uint64_t root_address = UINT64_C(0x80000);
   uint32_t push_word0 = 0;
   uint32_t push_word1 = 0;
   std::unordered_map<uint32_t, uint32_t> extra_bitmap_words;
   bool use_handle_offset = false;
   unsigned map_reads = 0;
   unsigned tail_reads = 0;
   unsigned mode_reads = 0;
   unsigned size_reads = 0;
   unsigned base_reads = 0;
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
         case nir_intrinsic_load_local_invocation_index:
            result[0] = index;
            break;
         case nir_intrinsic_load_from_texture_handle_agx:
            result[0] =
               0x10000 + (use_handle_offset ? scalar(intr->src[0].ssa) : 0);
            break;
         case nir_intrinsic_load_sysval_agx:
            result[0] = 0x10000;
            break;
         case nir_intrinsic_load_root_agx:
            result[0] = root_address;
            break;
         case nir_intrinsic_load_push_constant: {
            const uint32_t off =
               nir_intrinsic_base(intr) + uint32_t(scalar(intr->src[0].ssa));
            result[0] = off == 0 ? push_word0 : push_word1;
            break;
         }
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
         case nir_intrinsic_load_global_constant_offset:
         case nir_intrinsic_load_global_constant_bounded: {
            const uint64_t base = scalar(intr->src[0].ssa);
            const uint32_t off = uint32_t(scalar(intr->src[1].ssa));
            if (intr->intrinsic == nir_intrinsic_load_global_constant_bounded) {
               const uint32_t bound = uint32_t(scalar(intr->src[2].ssa));
               if (off >= bound) {
                  for (unsigned c = 0; c < intr->def.num_components; ++c)
                     result[c] = 0;
                  break;
               }
            }
            const uint64_t addr = base + off;
            EXPECT_GE(addr, root_address);
            EXPECT_LT(addr, root_address + 256);
            const uint64_t rel = addr - root_address;
            result[0] = rel == 0 ? push_word0 : push_word1;
            break;
         }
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
            } else if (addr >= root_address && addr < root_address + 256) {
               const uint64_t off = addr - root_address;
               result[0] = off == 0 ? push_word0 : push_word1;
            } else {
               switch (addr - 0x10000) {
               case AGX_G17P_BUFFER_TEXTURE_SIZE_OFFSET:
                  result[0] = elements;
                  ++size_reads;
                  break;
               case AGX_G17P_BUFFER_TEXTURE_TAIL_OFFSET:
                  result[0] = tail;
                  ++tail_reads;
                  break;
               case AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET:
                  result[0] = view_base;
                  ++base_reads;
                  break;
               case AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET:
                  result[0] = rgb32;
                  ++mode_reads;
                  break;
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

   enum Flow { FLOW_NORMAL, FLOW_BREAK, FLOW_CONTINUE };

   Flow list(struct exec_list *nodes)
   {
      foreach_list_typed(nir_cf_node, node, node, nodes) {
         if (node->type == nir_cf_node_block) {
            nir_block *block = nir_cf_node_as_block(node);
            nir_foreach_instr(instr, block) {
               if (instr->type == nir_instr_type_jump) {
                  previous = block;
                  nir_jump_type jt = nir_instr_as_jump(instr)->type;
                  if (jt == nir_jump_break)
                     return FLOW_BREAK;
                  if (jt == nir_jump_continue)
                     return FLOW_CONTINUE;
                  ADD_FAILURE() << "Unexpected jump type " << jt;
                  return FLOW_BREAK;
               }
               instruction(instr);
            }
            previous = block;
         } else if (node->type == nir_cf_node_if) {
            nir_if *nif = nir_cf_node_as_if(node);
            Flow f = list(scalar(nif->condition.ssa) ? &nif->then_list
                                                     : &nif->else_list);
            if (f != FLOW_NORMAL)
               return f;
         } else if (node->type == nir_cf_node_loop) {
            nir_loop *loop = nir_cf_node_as_loop(node);
            unsigned iters = 0;
            while (iters++ < 1024) {
               Flow f = list(&loop->body);
               if (f == FLOW_BREAK)
                  break;
            }
            EXPECT_LT(iters, 1024u) << "Loop did not terminate";
         } else {
            ADD_FAILURE() << "Unexpected control flow";
         }
      }
      return FLOW_NORMAL;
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
   unsigned header_and_bitmap_loads = 0;
   unsigned speculative_map_loads = 0;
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
               /* Map header and bitmap loads inside `if (has_map)` must remain
                * reorderable without ACCESS_CAN_SPECULATE so conditional
                * simplification + preamble/LICM never hoists VA 0x0 reads out
                * of the guard. */
               if (acc & ACCESS_CAN_SPECULATE) {
                  ++speculative_map_loads;
               } else if (acc & ACCESS_CAN_REORDER) {
                  ++header_and_bitmap_loads;
               }
            }
         }
      }
   };
   inspect(inspect, &impl->body, false);

   EXPECT_EQ(dont_flatten_ifs, 4u);
   EXPECT_EQ(speculative_map_loads, 0u);
   EXPECT_EQ(header_and_bitmap_loads, 12u);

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
                        : (c == 3 ? 1u : 0u);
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
         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT}) {
            const bool rgb = mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
            const uint32_t one_bits =
               mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT ? 0x3f800000u
                                                               : 1u;
            for (uint32_t elements : {0u, 1u, 16u, 0xfffffff0u}) {
               for (uint32_t tail : {0u, 1u, 17u, 0xfffffffcu}) {
                  for (uint32_t index : {0u, 1u, 15u, 16u, 0xfffffff0u, UINT32_MAX}) {
                     SCOPED_TRACE(::testing::Message() << mode << "," << elements <<
                                   "," << tail << "," << index);
                     BufferGraphEvaluator eval;
                     eval.index = index; eval.elements = elements;
                     eval.tail = tail; eval.rgb32 = mode;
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
                                 one_bits;
                           } else if (stays_raw_oob) {
                              expected = c == 3 ? one_bits : 0u;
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

         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT}) {
            const uint32_t one_bits =
               mode >= AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT ? 0x3f800000u
                                                               : 1u;
            const unsigned comps =
               (mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ||
                mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT)
                  ? 1u
               : (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ||
                  mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT)
                  ? 2u
               : (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 ||
                  mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT)
                  ? 3u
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

      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT}) {
         const uint32_t one_bits =
            mode >= AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT ? 0x3f800000u : 1u;
         const unsigned comps =
            (mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ||
             mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT)
               ? 1u
               : 2u;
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
      {PIPE_FORMAT_R32_FLOAT, nir_type_float32,
       AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT, 1},
      {PIPE_FORMAT_R32G32_UINT, nir_type_uint32, AGX_G17P_BUFFER_TEXTURE_RAW_RG32, 2},
      {PIPE_FORMAT_R32G32_FLOAT, nir_type_float32,
       AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT, 2},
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

         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_NONE}) {
            const uint32_t one_bits =
               mode >= AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT ? 0x3f800000u
                                                               : 1u;
            const unsigned comps =
               (mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ||
                mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT)
                  ? 1u
               : (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ||
                  mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT)
                  ? 2u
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
                  : (c == 3 ? 1u : 0u);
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
         const uint32_t one = 1u;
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
         const uint32_t one = 1u;
         for (unsigned c = 0; c < tc.read_comps; ++c) {
            uint32_t exp = (c == 3 && tc.stride < 4) ? one : 0u;
            EXPECT_EQ(eval.outputs[0][c], exp);
         }
      }
      ralloc_free(b.shader);
   }
}

/* M21: Out-of-bounds loads on long storage texel buffers (RAW_LONG_*) must
 * return (0, 0, 0, 1) (or 1.0f for float32) for formats without an alpha
 * channel and (0, 0, 0, 0) for RGBA/RGB10A2 formats across both
 * lower_buffer_image_raw() and lower_buffer_image() (sparse) paths. */
TEST(BufferFormatGroups, LongStorageTexelBufferOobAlpha)
{
   const struct {
      enum pipe_format fmt;
      uint32_t long_kind;
      bool has_alpha;
   } kinds[] = {
      {PIPE_FORMAT_R8_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8, false},
      {PIPE_FORMAT_R8G8_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG8, false},
      {PIPE_FORMAT_R8G8B8A8_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA8, true},
      {PIPE_FORMAT_R16_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R16, false},
      {PIPE_FORMAT_R16G16_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG16, false},
      {PIPE_FORMAT_R16G16B16A16_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA16, true},
      {PIPE_FORMAT_R32_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, false},
      {PIPE_FORMAT_R32G32_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32, false},
      {PIPE_FORMAT_R32G32B32A32_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, true},
      {PIPE_FORMAT_R10G10B10A2_UINT, AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGB10A2, true},
   };

   /* 1. Typed and formatless ordinary storage loads (lower_buffer_image_raw). */
   for (bool formatless : {false, true}) {
      for (unsigned bit_size : {32u, 16u}) {
         for (const auto &tc : kinds) {
            if (bit_size == 16 &&
                (tc.long_kind == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32 ||
                 tc.long_kind == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32 ||
                 tc.long_kind == AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32))
               continue;
            SCOPED_TRACE(::testing::Message()
                         << "formatless=" << formatless << " bits=" << bit_size
                         << " kind=" << tc.long_kind);

            nir_builder b = nir_builder_init_simple_shader(
               MESA_SHADER_COMPUTE, &agx_nir_options, "long storage oob");
            nir_def *idx =
               nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
            nir_def *zero = nir_imm_int(&b, 0);
            nir_def *tex_h = nir_bindless_image_agx(&b, zero, .desc_set = 0);
            nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
            nir_alu_type dtype =
               bit_size == 16 ? nir_type_uint16 : nir_type_uint32;
            nir_def *loaded = nir_bindless_image_load(
               &b, 4, bit_size, tex_h, coord, zero, zero,
               .image_dim = GLSL_SAMPLER_DIM_BUF,
               .format = formatless ? PIPE_FORMAT_NONE : tc.fmt,
               .dest_type = dtype);
            nir_store_global(&b, nir_u2u32(&b, loaded),
                             nir_imm_int64(&b, 0x200000));

            lower_buffer_shader(b.shader, false, false);

            BufferGraphEvaluator eval;
            eval.use_handle_offset = true;
            eval.index = (1u << 29) + 5u;
            eval.elements = (1u << 29) + 5u;
            eval.tail = 0;
            eval.rgb32 = tc.long_kind;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            ASSERT_EQ(eval.outputs.size(), 1u);
            EXPECT_EQ(eval.outputs[0][0], 0u);
            EXPECT_EQ(eval.outputs[0][1], 0u);
            EXPECT_EQ(eval.outputs[0][2], 0u);
            EXPECT_EQ(eval.outputs[0][3], tc.has_alpha ? 0u : 1u);
            ralloc_free(b.shader);
         }
      }
   }

   /* 2. Sparse storage loads (lower_buffer_image) for integer and float32. */
   for (nir_alu_type dtype : {nir_type_uint32, nir_type_float32}) {
      for (const auto &tc : kinds) {
         if (dtype == nir_type_float32 &&
             tc.long_kind != AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32 &&
             tc.long_kind != AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RG32 &&
             tc.long_kind != AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32)
            continue;
         SCOPED_TRACE(::testing::Message()
                      << "sparse dtype=" << dtype << " kind=" << tc.long_kind);

         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "long sparse storage oob");
         nir_def *idx =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *tex_h = nir_bindless_image_agx(&b, zero, .desc_set = 0);
         nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
         nir_def *res = nir_bindless_image_sparse_load(
            &b, 5, 32, tex_h, coord, zero, zero,
            .image_dim = GLSL_SAMPLER_DIM_BUF,
            .format = PIPE_FORMAT_NONE,
            .dest_type = dtype);
         nir_store_global(&b, nir_trim_vector(&b, res, 4),
                          nir_imm_int64(&b, 0x200000));
         nir_store_global(&b, nir_channel(&b, res, 4),
                          nir_imm_int64(&b, 0x200010));

         lower_buffer_shader(b.shader, true, false);

         BufferGraphEvaluator eval;
         eval.use_handle_offset = true;
         eval.index = (1u << 29) + 5u;
         eval.elements = (1u << 29) + 5u;
         eval.tail = 0;
         eval.rgb32 = tc.long_kind;
         eval.sparse = 0;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         ASSERT_EQ(eval.outputs.size(), 2u);
         /* RAW_LONG_* views are unsigned-integer only, so missing .w is
          * integer 1 regardless of shader access type. */
         const uint32_t one = 1u;
         EXPECT_EQ(eval.outputs[0][0], 0u);
         EXPECT_EQ(eval.outputs[0][1], 0u);
         EXPECT_EQ(eval.outputs[0][2], 0u);
         EXPECT_EQ(eval.outputs[0][3], tc.has_alpha ? 0u : one);
         /* OOB sparse load counts as resident (AGX_RESIDENT == 0). */
         EXPECT_EQ(eval.outputs[1][0], 0u);
         ralloc_free(b.shader);
      }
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
               nir_def *lhs = cond->src[s].src.ssa;
               bool is_mod4 = false;
               nir_alu_instr *and_alu = nir_def_as_alu_or_null(lhs);
               if (and_alu && and_alu->op == nir_op_iand) {
                  for (unsigned a = 0; a < 2; ++a) {
                     nir_scalar mask =
                        nir_scalar_resolved(and_alu->src[1 - a].src.ssa, 0);
                     if (nir_scalar_is_const(mask) &&
                         nir_scalar_as_uint(mask) == 3u &&
                         is_metadata(and_alu->src[a].src.ssa,
                                     AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET)) {
                        is_mod4 = true;
                        break;
                     }
                  }
               }
               if (is_mod4 ||
                   is_metadata(lhs, AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET)) {
                  nir_scalar imm =
                     nir_scalar_resolved(cond->src[1 - s].src.ssa, 0);
                  if (nir_scalar_is_const(imm)) {
                     uint64_t v = nir_scalar_as_uint(imm);
                     if (v == (is_mod4 ? (AGX_G17P_BUFFER_TEXTURE_RAW_R32 & 3u)
                                       : AGX_G17P_BUFFER_TEXTURE_RAW_R32))
                        ++r32_cmps;
                     else if (v ==
                              (is_mod4 ? (AGX_G17P_BUFFER_TEXTURE_RAW_RG32 & 3u)
                                       : AGX_G17P_BUFFER_TEXTURE_RAW_RG32))
                        ++rg32_cmps;
                  }
               }
            }
         }
         EXPECT_EQ(r32_cmps, 1u);
         EXPECT_EQ(rg32_cmps, 1u);

         for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT,
                               AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                               AGX_G17P_BUFFER_TEXTURE_RAW_NONE}) {
            const uint32_t one_bits =
               (mode >= AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT &&
                mode < AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8)
                  ? 0x3f800000u
                  : 1u;
            const unsigned comps =
               (mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ||
                mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT)      ? 1u
               : (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ||
                  mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT)   ? 2u
               : (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 ||
                  mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT)  ? 3u
               : mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32         ? 4u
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

/* Under hardware soft faults (sparse_buffer_residency = false,
 * AGX_NIR_TEXTURE_SPARSE_BUFFER_STORES set):
 *  - Ordinary texel-buffer reads (txf / bindless_image_load) never read the
 *    residency map (unbound pages soft-fault to zero in hardware) and keep
 *    batched/fast raw lowering.
 *  - Explicit sparse opcodes (tex->is_sparse and bindless_image_sparse_load,
 *    including RAW_LONG_*) still query the residency bitmap and report exact
 *    residency + zeroed data on unbound pages.
 *  - Storage texel buffer stores skip residency checks on guaranteed non-sparse
 *    RAW_{R32,RG32,RGBA32} views, and guard RAW_NONE + RAW_LONG_* stores and
 *    storage texel atomics so dropped writes cannot allocate dirty cache lines. */
TEST(BufferResidency, SoftFaultUnmappedSkipsReadMaskingAndGuardsStorageWrites)
{
   const uint32_t elsize_log2 = 4, texels_per_page = AIL_PAGESIZE / 16;
   const uint32_t map =
      (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
       << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
      elsize_log2;

   /* 1. Ordinary uniform texelFetch batch: zero map reads across all modes. */
   for (bool is_vertex : {false, true}) {
      const unsigned count = is_vertex ? 2 : 4;
      nir_builder b = nir_builder_init_simple_shader(
         is_vertex ? MESA_SHADER_VERTEX : MESA_SHADER_COMPUTE, &agx_nir_options,
         "soft-fault ordinary txf");
      nir_def *idx = is_vertex
         ? nir_load_vertex_id(&b)
         : nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *handle = nir_imm_int(&b, 7);
      nir_def *lod = nir_imm_int(&b, 0);
      std::vector<nir_def *> vals;
      for (unsigned i = 0; i < count; ++i) {
         vals.push_back(&buffer_fetch(&b, handle, nir_iadd_imm(&b, idx, i), lod,
                                      nir_type_float32)
                            ->def);
      }
      for (unsigned i = 0; i < count; ++i)
         nir_store_global(&b, vals[i], nir_imm_int64(&b, 0x200000 + 16 * i));
      lower_buffer_shader(b.shader, false, false, true);
      EXPECT_EQ(format_choices(b.shader).size(), 1u);

      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_R32,
                            AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                            AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32}) {
         BufferGraphEvaluator eval;
         eval.index = texels_per_page;
         eval.elements = 4 * texels_per_page;
         eval.tail = 0;
         eval.rgb32 = mode;
         eval.sparse = mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ||
                       mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32
                          ? 0u
                          : map;
         eval.bound_pages = 0x5;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.map_reads, 0u);
         ASSERT_EQ(eval.outputs.size(), count);
      }
      ralloc_free(b.shader);
   }

   /* 2. Explicit sparseTexelFetch (tex->is_sparse) still queries the bitmap. */
   {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "soft-fault sparse txf");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *res = &buffer_fetch(&b, nir_imm_int(&b, 7), idx,
                                   nir_imm_int(&b, 0), nir_type_uint32, true)
                         ->def;
      nir_store_global(&b, nir_trim_vector(&b, res, 4),
                       nir_imm_int64(&b, 0x200000));
      nir_store_global(&b, nir_channel(&b, res, 4),
                       nir_imm_int64(&b, 0x200010));
      lower_buffer_shader(b.shader, false, false, true);

      for (uint32_t page : {0u, 1u, 4u}) {
         const bool oob = page == 4;
         const bool bound = page == 0;
         BufferGraphEvaluator eval;
         eval.index = page * texels_per_page;
         eval.elements = 4 * texels_per_page;
         eval.tail = 0;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
         eval.sparse = map;
         eval.bound_pages = 0x5;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.map_reads, 1u);
         ASSERT_EQ(eval.outputs.size(), 2u);
         EXPECT_EQ(eval.outputs[1][0], bound || oob ? 0u : 1u);
         for (unsigned c = 0; c < 4; ++c) {
            uint32_t exp = bound
               ? BufferGraphEvaluator::texture_word(eval.index, c)
               : 0u;
            EXPECT_EQ(eval.outputs[0][c], exp);
         }
      }
      ralloc_free(b.shader);
   }

   /* 3. Explicit bindless_image_sparse_load queries the bitmap for both
    *    RAW_NONE and RAW_LONG_RGBA32 (never hardcoding AGX_RESIDENT on long
    *    sparse views), while plain RAW_RGBA32 skips the map lookup. */
   for (enum pipe_format fmt :
        {PIPE_FORMAT_NONE, PIPE_FORMAT_R32G32B32A32_UINT}) {
      const nir_alu_type dtype =
         fmt == PIPE_FORMAT_NONE ? nir_type_float32 : nir_type_uint32;
      SCOPED_TRACE(fmt);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "soft-fault sparse imageLoad");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *res = nir_bindless_image_sparse_load(
         &b, 5, 32, handle, coord, zero, zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = fmt,
         .access = ACCESS_NON_WRITEABLE, .dest_type = dtype);
      nir_store_global(&b, nir_trim_vector(&b, res, 4),
                       nir_imm_int64(&b, 0x200000));
      nir_store_global(&b, nir_channel(&b, res, 4),
                       nir_imm_int64(&b, 0x200010));
      lower_buffer_shader(b.shader, false, false, true);

      /* Plain RAW_RGBA32: zero map reads, AGX_RESIDENT. */
      {
         BufferGraphEvaluator plain;
         plain.index = 3;
         plain.elements = 4 * texels_per_page;
         plain.tail = 0;
         plain.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
         plain.sparse = 0;
         plain.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(plain.map_reads, 0u);
         ASSERT_EQ(plain.outputs.size(), 2u);
         EXPECT_EQ(plain.outputs[1][0], 0u);
         for (unsigned c = 0; c < 4; ++c)
            EXPECT_EQ(plain.outputs[0][c],
                      BufferGraphEvaluator::raw_word(3u * 4u + c));
      }

      /* Sparse RAW_NONE and RAW_LONG_RGBA32: bound vs unbound page. */
      for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
                            AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32}) {
         for (uint32_t page : {0u, 1u}) {
            BufferGraphEvaluator eval;
            eval.index = page * texels_per_page + 2u;
            eval.elements = 4 * texels_per_page;
            eval.tail = 0;
            eval.rgb32 = mode;
            eval.sparse = map;
            eval.bound_pages = 0x5;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            EXPECT_EQ(eval.map_reads, 1u);
            ASSERT_EQ(eval.outputs.size(), 2u);
            EXPECT_EQ(eval.outputs[1][0], page == 0 ? 0u : 1u);
            for (unsigned c = 0; c < 4; ++c) {
               uint32_t exp = 0u;
               if (page == 0) {
                  exp = mode == AGX_G17P_BUFFER_TEXTURE_RAW_NONE
                           ? BufferGraphEvaluator::texture_word(eval.index, c)
                           : BufferGraphEvaluator::raw_word(
                                uint64_t(eval.index) * 4u + c);
               }
               EXPECT_EQ(eval.outputs[0][c], exp);
            }
         }
      }
      ralloc_free(b.shader);
   }

   /* 4. Storage bindless_image_store: plain non-long RAW_RGBA32 has zero map
    *    reads; sparse RAW_NONE and RAW_LONG_RGBA32 guard writes on unbound
    *    pages while executing writes on bound pages. */
   for (enum pipe_format fmt :
        {PIPE_FORMAT_NONE, PIPE_FORMAT_R32G32B32A32_UINT}) {
      const nir_alu_type stype =
         fmt == PIPE_FORMAT_NONE ? nir_type_float32 : nir_type_uint32;
      SCOPED_TRACE(fmt);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "soft-fault imageStore");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *pbe_h = nir_bindless_image_agx(
         &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
         .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *wval =
         nir_imm_ivec4(&b, 0x11111111, 0x22222222, 0x33333333, 0x44444444);
      nir_bindless_image_store(&b, pbe_h, coord, zero, wval, zero,
                               .image_dim = GLSL_SAMPLER_DIM_BUF,
                               .format = fmt, .src_type = stype);
      lower_buffer_shader(b.shader, false, false, true);

      /* Plain RAW_RGBA32: zero map reads, direct raw store. */
      {
         BufferGraphEvaluator plain;
         plain.use_handle_offset = true;
         plain.index = 5;
         plain.elements = 4 * texels_per_page;
         plain.tail = 0;
         plain.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
         plain.sparse = 0;
         plain.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(plain.map_reads, 0u);
         EXPECT_EQ(plain.storage_raw_writes, 1u);
         EXPECT_EQ(plain.pbe_stores, 0u);
      }

      /* Plain RAW_NONE: zero map reads, direct PBE store. */
      {
         BufferGraphEvaluator plain_pbe;
         plain_pbe.use_handle_offset = true;
         plain_pbe.index = 5;
         plain_pbe.elements = 4 * texels_per_page;
         plain_pbe.tail = 0;
         plain_pbe.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
         plain_pbe.sparse = 0;
         plain_pbe.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(plain_pbe.map_reads, 0u);
         EXPECT_EQ(plain_pbe.pbe_stores, 1u);
      }

      /* Sparse RAW_NONE: bound writes PBE, unbound skips PBE store. */
      for (uint32_t page : {0u, 1u}) {
         BufferGraphEvaluator eval;
         eval.use_handle_offset = true;
         eval.index = page * texels_per_page + 1u;
         eval.elements = 4 * texels_per_page;
         eval.tail = 0;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
         eval.sparse = map;
         eval.bound_pages = 0x5;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.map_reads, 1u);
         EXPECT_EQ(eval.pbe_stores, page == 0 ? 1u : 0u);
      }

      /* Sparse RAW_LONG_RGBA32: bound writes raw, unbound skips raw store. */
      for (uint32_t page : {0u, 1u}) {
         BufferGraphEvaluator eval;
         eval.use_handle_offset = true;
         eval.index = page * texels_per_page + 1u;
         eval.elements = 4 * texels_per_page;
         eval.tail = 0;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32;
         eval.sparse = map;
         eval.bound_pages = 0x5;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.map_reads, 1u);
         EXPECT_EQ(eval.storage_raw_writes, page == 0 ? 1u : 0u);
      }
      ralloc_free(b.shader);
   }

   /* 5. Storage bindless_image_atomic on GLSL_SAMPLER_DIM_BUF: guarded by
    *    buffer_texel_write_resident() iff AGX_NIR_TEXTURE_SPARSE_BUFFER_STORES
    *    is set. */
   for (bool guard_stores : {false, true}) {
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "soft-fault imageAtomic");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *pbe_h = nir_bindless_image_agx(
         &b, nir_imm_int(&b, AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET),
         .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *old = nir_bindless_image_atomic(
         &b, 32, pbe_h, coord, zero, nir_imm_int(&b, 1),
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = PIPE_FORMAT_R32_UINT,
         .atomic_op = nir_atomic_op_iadd);
      nir_store_global(&b, old, nir_imm_int64(&b, 0x200000));
      lower_buffer_shader(b.shader, false, false, guard_stores);

      unsigned sparse_word_loads = 0;
      unsigned atomics = 0;
      nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
         nir_foreach_instr(instr, block) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic == nir_intrinsic_global_atomic)
               ++atomics;
            else if (is_metadata(&intr->def,
                                 AGX_G17P_BUFFER_TEXTURE_SPARSE_OFFSET) ||
                     is_metadata(&intr->def,
                                 AGX_G17P_BUFFER_TEXTURE_SPARSE_OFFSET -
                                    AGX_G17P_BUFFER_TEXTURE_PBE_OFFSET))
               ++sparse_word_loads;
         }
      }
      EXPECT_EQ(atomics, 1u);
      EXPECT_EQ(sparse_word_loads, guard_stores ? 1u : 0u);
      ralloc_free(b.shader);
   }
}

/* Single 32-bit uniform texel fetch with sparse_buffer_residency enabled
 * (non-soft-fault path): uniform_clamped_raw preserves OOB (0,0,0,1)/(0,0,0,0)
 * while still masking unbound sparse pages on RAW_LONG_* views. */
TEST(BufferResidency, SingleFetchUniformClampedRawPreservesOobUnderSparseResidency)
{
   for (nir_alu_type type : {nir_type_float32, nir_type_uint32}) {
      /* RAW_LONG_* views are unsigned integer formats whose missing .w channel
       * is integer 1 regardless of shader access type. */
      const uint32_t one = 1u;
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "single clamped raw sparse");
      nir_def *vid = nir_load_vertex_id(&b);
      nir_def *val = &buffer_fetch(&b, nir_imm_int(&b, 7), vid,
                                   nir_imm_int(&b, 0), type)
                         ->def;
      nir_store_global(&b, val, nir_imm_int64(&b, 0x200000));
      lower_buffer_shader(b.shader, true, false, false);

      for (const auto &cfg : std::array<std::pair<uint32_t, unsigned>, 2>{{
              {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32, 1},
              {AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32, 4},
           }}) {
         const uint32_t mode = cfg.first;
         const unsigned comps = cfg.second;
         const uint32_t el_log2 = comps == 1 ? 2u : 4u;
         const uint32_t tpp = AIL_PAGESIZE >> el_log2;
         const uint32_t smap =
            (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
             << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
            el_log2;

         /* Bound page 0, unbound page 1, OOB past elements, and empty view. */
         const struct {
            uint32_t idx, elems;
            bool bound, oob;
         } cases[] = {
            {3u, 4 * tpp, true, false},
            {tpp + 3u, 4 * tpp, false, false},
            {4 * tpp, 4 * tpp, false, true},
            {0u, 0u, false, true},
         };
         for (const auto &tc : cases) {
            BufferGraphEvaluator eval;
            eval.index = tc.idx;
            eval.elements = tc.elems;
            eval.tail = 0;
            eval.rgb32 = mode;
            eval.sparse = smap;
            eval.bound_pages = 0x5;
            eval.list(&nir_shader_get_entrypoint(b.shader)->body);
            ASSERT_EQ(eval.outputs.size(), 1u);
            const bool takes_uniform_clamped_oob =
               tc.oob && tc.elems > 0 && type == nir_type_float32;
            const bool takes_hw_oob = tc.oob && !takes_uniform_clamped_oob;
            EXPECT_EQ(eval.texture_reads, takes_hw_oob ? 1u : 0u);
            for (unsigned c = 0; c < 4; ++c) {
               uint32_t exp = 0u;
               if (takes_uniform_clamped_oob) {
                  exp = (c == 3 && comps < 4) ? one : 0u;
               } else if (takes_hw_oob) {
                  exp = BufferGraphEvaluator::texture_word(UINT32_MAX, c);
               } else if (tc.bound) {
                  exp = c < comps
                           ? BufferGraphEvaluator::raw_word(
                                uint64_t(tc.idx) * comps + c)
                           : (c == 3 ? one : 0u);
               }
               EXPECT_EQ(eval.outputs[0][c], exp);
            }
         }
      }
      ralloc_free(b.shader);
   }
}

static bool
addr_has_page_shift(nir_scalar s, unsigned depth)
{
   s = nir_scalar_chase_movs(s);
   if (depth == 0 || !nir_scalar_is_alu(s))
      return false;

   nir_alu_instr *alu = nir_scalar_as_alu(s);
   switch (alu->op) {
   case nir_op_ishl: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh) && nir_scalar_as_uint(sh) == 14)
         return true;
      return addr_has_page_shift(nir_scalar_chase_alu_src(s, 0), depth - 1);
   }
   case nir_op_ushr: {
      nir_scalar sh = nir_scalar_chase_alu_src(s, 1);
      if (nir_scalar_is_const(sh) && nir_scalar_as_uint(sh) == 18)
         return true;
      return addr_has_page_shift(nir_scalar_chase_alu_src(s, 0), depth - 1);
   }
   case nir_op_pack_64_2x32:
      return addr_has_page_shift(
                nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[0]),
                depth - 1) ||
             addr_has_page_shift(
                nir_get_scalar(alu->src[0].src.ssa, alu->src[0].swizzle[1]),
                depth - 1);
   case nir_op_pack_64_2x32_split:
   case nir_op_iadd:
   case nir_op_u2u64:
   case nir_op_u2u32: {
      unsigned n = nir_op_infos[alu->op].num_inputs;
      for (unsigned i = 0; i < n; ++i) {
         if (addr_has_page_shift(nir_scalar_chase_alu_src(s, i), depth - 1))
            return true;
      }
      return false;
   }
   default:
      return false;
   }
}

static unsigned
count_page_shift_loads_in_list(struct exec_list *list, bool recurse_cf)
{
   unsigned count = 0;
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         nir_foreach_instr(instr, nir_cf_node_as_block(node)) {
            if (instr->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
            if (intr->intrinsic != nir_intrinsic_load_constant_agx &&
                intr->intrinsic != nir_intrinsic_load_global_constant)
               continue;
            if (intr->src[0].ssa->bit_size == 64 &&
                addr_has_page_shift(nir_get_scalar(intr->src[0].ssa, 0), 8))
               ++count;
         }
      } else if (recurse_cf && node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         count += count_page_shift_loads_in_list(&nif->then_list, true);
         count += count_page_shift_loads_in_list(&nif->else_list, true);
      } else if (recurse_cf && node->type == nir_cf_node_loop) {
         count += count_page_shift_loads_in_list(&nir_cf_node_as_loop(node)->body,
                                                 true);
      }
   }
   return count;
}

static unsigned
count_preamble_page_shift_loads(nir_shader *nir, bool top_level_only)
{
   nir_function_impl *entry = nir_shader_get_entrypoint(nir);
   if (!entry->preamble || !entry->preamble->impl)
      return 0;
   return count_page_shift_loads_in_list(&entry->preamble->impl->body,
                                         !top_level_only);
}

/* Verify across all AGX3 targets (non-soft-fault G15S/G16G and soft-fault
 * G17P/G17S/G18G) that guarded sparse-map header loads (`map_page << 14`)
 * never speculate out of `dont_flatten` non-zero guards into unconditional
 * `@preamble` top-level blocks (VA 0x0 on ordinary buffers), while:
 *  - top-level uniform guards still hoist inside a reconstructed `if` in
 *    `@preamble`,
 *  - divergent-guarded sparse checks emit zero map loads in `@preamble`, and
 *  - unrelated uniform loads inside an application `dont_flatten` branch under
 *    soft-fault still speculate and hoist into `@preamble`. */
TEST(BufferResidency, NoNullMapPreambleSpeculationAcrossChips)
{
   struct chip_cfg {
      enum agx_chip chip;
      bool soft_fault;
   };
   const chip_cfg targets[] = {
      {AGX_CHIP_G15S, false},
      {AGX_CHIP_G16G, false},
      {AGX_CHIP_G17P, true},
      {AGX_CHIP_G17S, true},
      {AGX_CHIP_G18G, true},
   };

   for (const chip_cfg &cfg : targets) {
      SCOPED_TRACE(cfg.chip);

      /* 1. Top-level uniform guard (both `ine(map_page, 0)` and
       *    `uge(sparse, 16)` forms). */
      for (bool texel_form : {false, true}) {
         SCOPED_TRACE(texel_form);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "top_level_sparse_guard");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *desc = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

         nir_def *hdr = nir_load_global_constant(
            &b, 4, 32, desc,
            .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                                 ACCESS_CAN_SPECULATE),
            .align_mul = 16);
         nir_def *base = nir_pack_64_2x32_split(
            &b, nir_channel(&b, hdr, 0), nir_channel(&b, hdr, 1));
         nir_def *word3 = nir_channel(&b, hdr, 3);
         nir_def *has_map =
            texel_form
               ? nir_uge_imm(&b, word3,
                             1u << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT)
               : nir_ine_imm(&b, word3, 0);

         nir_if *nif = nir_push_if(&b, has_map);
         nif->control = nir_selection_control_dont_flatten;
         nir_def *map_page =
            texel_form
               ? nir_ushr_imm(&b, word3,
                              AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT)
               : word3;
         nir_def *map_base = nir_ishl_imm(&b, nir_u2u64(&b, map_page), 14);
         nir_def *resource_base = nir_load_global_constant(
            &b, 1, 64, map_base, .access = ACCESS_CAN_REORDER, .align_mul = 8);
         nir_def *page_count = nir_load_global_constant(
            &b, 1, 32, nir_iadd_imm(&b, map_base, 8),
            .access = ACCESS_CAN_REORDER, .align_mul = 4);
         nir_def *access =
            nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
         nir_def *page =
            nir_ushr_imm(&b, nir_isub(&b, access, resource_base), 14);
         nir_def *in_range = nir_ult(&b, page, nir_u2u64(&b, page_count));
         nir_def *page32 = nir_u2u32(&b, page);
         nir_def *bitmap_base = nir_iadd_imm(&b, map_base, 16);
         nir_def *map_addr = nir_iadd(
            &b, bitmap_base,
            nir_u2u64(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, page32, 5), 2)));
         nir_def *safe_addr = nir_bcsel(
            &b, in_range, map_addr, nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
         nir_def *bword = nir_load_global_constant(
            &b, 1, 32, safe_addr, .access = ACCESS_CAN_REORDER, .align_mul = 4);
         nir_def *bit = nir_iand(
            &b, bword,
            nir_ishl(&b, nir_imm_int(&b, 1), nir_iand_imm(&b, page32, 31)));
         nir_def *mapped_res =
            nir_iand(&b, in_range, nir_ine_imm(&b, bit, 0));
         nir_push_else(&b, nif);
         nir_def *direct_res = nir_imm_true(&b);
         nir_pop_if(&b, nif);

         nir_def *res = nir_if_phi(&b, mapped_res, direct_res);
         nir_store_global(
            &b, nir_b2i32(&b, res),
            nir_iadd(&b, out, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
            .align_mul = 4);

         agx_preprocess_nir(b.shader);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, cfg.chip);
         key.dev.soft_fault = cfg.soft_fault;
         key.agx3_native_cprog = agx_isa_is_agx3(key.dev.encoding);
         key.reserved_preamble = 8;

         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx3_last_pack_refusal();
         EXPECT_EQ(count_preamble_page_shift_loads(b.shader, true), 0u);
         EXPECT_GE(count_preamble_page_shift_loads(b.shader, false), 1u);
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* 2. Divergent-guarded sparse checks: zero sparse map loads hoisted
       *    anywhere into `@preamble`. */
      {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "divergent_sparse_guards");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *desc = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *out = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

         nir_if *div_if = nir_push_if(&b, nir_ult_imm(&b, tid, 16));
         nir_def *acc = nir_imm_int(&b, 0);
         for (unsigned s = 0; s < 3; ++s) {
            nir_def *hdr = nir_load_global_constant(
               &b, 4, 32, nir_iadd_imm(&b, desc, s * 16u),
               .access = (enum gl_access_qualifier)(ACCESS_CAN_REORDER |
                                                    ACCESS_CAN_SPECULATE),
               .align_mul = 16);
            nir_def *base = nir_pack_64_2x32_split(
               &b, nir_channel(&b, hdr, 0), nir_channel(&b, hdr, 1));
            nir_def *map_page = nir_channel(&b, hdr, 3);
            nir_if *nif = nir_push_if(&b, nir_ine_imm(&b, map_page, 0));
            nif->control = nir_selection_control_dont_flatten;
            nir_def *map_base = nir_ishl_imm(&b, nir_u2u64(&b, map_page), 14);
            nir_def *resource_base = nir_load_global_constant(
               &b, 1, 64, map_base, .access = ACCESS_CAN_REORDER,
               .align_mul = 8);
            nir_def *page_count = nir_load_global_constant(
               &b, 1, 32, nir_iadd_imm(&b, map_base, 8),
               .access = ACCESS_CAN_REORDER, .align_mul = 4);
            nir_def *access =
               nir_iadd(&b, base, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2));
            nir_def *page =
               nir_ushr_imm(&b, nir_isub(&b, access, resource_base), 14);
            nir_def *in_range = nir_ult(&b, page, nir_u2u64(&b, page_count));
            nir_def *page32 = nir_u2u32(&b, page);
            nir_def *bitmap_base = nir_iadd_imm(&b, map_base, 16);
            nir_def *map_addr = nir_iadd(
               &b, bitmap_base,
               nir_u2u64(&b, nir_ishl_imm(&b, nir_ushr_imm(&b, page32, 5), 2)));
            nir_def *safe_addr = nir_bcsel(
               &b, in_range, map_addr,
               nir_imm_int64(&b, AGX_ZERO_PAGE_ADDRESS));
            nir_def *bword = nir_load_global_constant(
               &b, 1, 32, safe_addr, .access = ACCESS_CAN_REORDER,
               .align_mul = 4);
            nir_def *bit = nir_iand(
               &b, bword,
               nir_ishl(&b, nir_imm_int(&b, 1), nir_iand_imm(&b, page32, 31)));
            nir_def *mapped_res =
               nir_iand(&b, in_range, nir_ine_imm(&b, bit, 0));
            nir_push_else(&b, nif);
            nir_def *direct_res = nir_imm_true(&b);
            nir_pop_if(&b, nif);
            acc = nir_iadd(&b, acc,
                           nir_b2i32(&b, nir_if_phi(&b, mapped_res, direct_res)));
         }
         nir_store_global(
            &b, acc,
            nir_iadd(&b, out, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
            .align_mul = 4);
         nir_pop_if(&b, div_if);

         agx_preprocess_nir(b.shader);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, cfg.chip);
         key.dev.soft_fault = cfg.soft_fault;
         key.agx3_native_cprog = agx_isa_is_agx3(key.dev.encoding);
         key.reserved_preamble = 8;

         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx3_last_pack_refusal();
         EXPECT_EQ(count_preamble_page_shift_loads(b.shader, false), 0u);
         free(part.binary);
         ralloc_free(b.shader);
      }

      /* 3. Negative control on soft-fault chips: an unrelated uniform constant
       *    buffer load inside a divergent outer `if` + application
       *    `dont_flatten` branch (`if (flag != 0)`) still speculates and hoists
       *    to `@preamble`. */
      if (cfg.soft_fault) {
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options,
            "unrelated_dont_flatten_hoists");
         b.shader->info.internal = false;
         b.shader->info.workgroup_size[0] = 32;
         b.shader->info.workgroup_size[1] = 1;
         b.shader->info.workgroup_size[2] = 1;

         nir_def *flag_ptr = nir_load_preamble(&b, 1, 64, .base = 0);
         nir_def *ubo_ptr = nir_load_preamble(&b, 1, 64, .base = 4);
         nir_def *out = nir_load_preamble(&b, 1, 64, .base = 8);
         nir_def *tid =
            nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);

         nir_def *flag = nir_load_global_constant(
            &b, 1, 32, flag_ptr, .access = ACCESS_CAN_REORDER, .align_mul = 4);

         nir_if *div_if = nir_push_if(&b, nir_ult_imm(&b, tid, 16));
         nir_if *df_if = nir_push_if(&b, nir_ine_imm(&b, flag, 0));
         df_if->control = nir_selection_control_dont_flatten;
         nir_def *c0 = nir_load_global_constant(
            &b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 16),
            .access = ACCESS_CAN_REORDER, .align_mul = 16);
         nir_def *c1 = nir_load_global_constant(
            &b, 4, 32, nir_iadd_imm(&b, ubo_ptr, 32),
            .access = ACCESS_CAN_REORDER, .align_mul = 16);
         nir_def *sum = nir_iadd(
            &b,
            nir_iadd(&b, nir_channel(&b, c0, 0), nir_channel(&b, c0, 1)),
            nir_iadd(&b, nir_channel(&b, c1, 2), nir_channel(&b, c1, 3)));
         nir_store_global(
            &b, nir_iadd(&b, sum, tid),
            nir_iadd(&b, out, nir_ishl_imm(&b, nir_u2u64(&b, tid), 2)),
            .align_mul = 4);
         nir_pop_if(&b, df_if);
         nir_pop_if(&b, div_if);

         agx_preprocess_nir(b.shader);
         struct agx_shader_key key = {};
         agx_device_key_set_target(&key.dev, cfg.chip);
         key.dev.soft_fault = true;
         key.agx3_native_cprog = agx_isa_is_agx3(key.dev.encoding);
         key.reserved_preamble = 12;

         struct agx_shader_part part = {};
         ASSERT_TRUE(agx_compile_shader_nir(b.shader, &key, &part))
            << agx3_last_pack_refusal();
         EXPECT_TRUE(part.info.has_preamble);
         unsigned hoisted_ubo_loads = 0;
         nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
            nir_foreach_instr(instr, block) {
               if (instr->type != nir_instr_type_intrinsic)
                  continue;
               nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
               if (intr->intrinsic == nir_intrinsic_load_preamble &&
                   nir_intrinsic_base(intr) >= 12)
                  ++hoisted_ubo_loads;
            }
         }
         /* flag + sum (or c0/c1) must hoist out of the divergent dont_flatten
          * branch into @preamble. */
         EXPECT_GE(hoisted_ubo_loads, 2u);
         free(part.binary);
         ralloc_free(b.shader);
      }
   }
}

/* On non-soft-fault targets (sparse_buffer_residency = true), ordinary
 * bindless_image_load on RAW_LONG_* storage texel buffers must query the
 * residency bitmap and zero unbound lanes rather than taking the raw fast path
 * and returning unmasked scratch-page garbage, while non-long RAW_{R32,RGBA32}
 * views remain zero-overhead. */
TEST(BufferResidency, NonSoftFaultStorageLongImageLoadMasksUnboundPages)
{
   struct Case {
      enum pipe_format fmt;
      nir_alu_type dtype;
      unsigned bits;
      uint32_t long_mode;
      uint32_t plain_raw_mode;
      uint32_t elsize_log2;
      unsigned words_per_texel;
   };
   const Case cases[] = {
      {PIPE_FORMAT_NONE, nir_type_float32, 32,
       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32,
       AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32, 4, 4},
      {PIPE_FORMAT_R32G32B32A32_UINT, nir_type_uint32, 32,
       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_RGBA32,
       AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32, 4, 4},
      {PIPE_FORMAT_R32_UINT, nir_type_uint32, 32,
       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R32,
       AGX_G17P_BUFFER_TEXTURE_RAW_R32, 2, 1},
      {PIPE_FORMAT_R8_UINT, nir_type_uint32, 32,
       AGX_G17P_BUFFER_TEXTURE_RAW_LONG_R8,
       AGX_G17P_BUFFER_TEXTURE_RAW_NONE, 0, 0},
   };

   for (const Case &c : cases) {
      SCOPED_TRACE(c.fmt);
      const uint32_t texels_per_page = AIL_PAGESIZE >> c.elsize_log2;
      const uint32_t map =
         (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
          << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
         c.elsize_log2;

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "non-sf long imageLoad");
      nir_def *idx = nir_channel(&b, nir_load_global_invocation_id(&b, 32), 0);
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);
      nir_def *coord = nir_vec4(&b, idx, zero, zero, zero);
      nir_def *res = nir_bindless_image_load(
         &b, 4, c.bits, handle, coord, zero, zero,
         .image_dim = GLSL_SAMPLER_DIM_BUF, .format = c.fmt,
         .access = ACCESS_NON_WRITEABLE, .dest_type = c.dtype);
      nir_store_global(&b, res, nir_imm_int64(&b, 0x200000));
      lower_buffer_shader(b.shader, true, false, false);

      /* Guaranteed non-sparse non-long raw views still bypass the bitmap. */
      if (c.plain_raw_mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
         BufferGraphEvaluator plain;
         plain.index = 3;
         plain.elements = 4 * texels_per_page;
         plain.tail = 0;
         plain.rgb32 = c.plain_raw_mode;
         plain.sparse = 0;
         plain.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(plain.map_reads, 0u);
         ASSERT_EQ(plain.outputs.size(), 1u);
         for (unsigned ch = 0; ch < c.words_per_texel; ++ch)
            EXPECT_EQ(plain.outputs[0][ch],
                      BufferGraphEvaluator::raw_word(
                         uint64_t(plain.index) * c.words_per_texel + ch));
      }

      /* Sparse RAW_LONG_* views must query the residency bitmap and zero
       * unbound pages (page 1) while returning raw data on bound pages (0). */
      for (uint32_t page : {0u, 1u}) {
         BufferGraphEvaluator eval;
         eval.index = page * texels_per_page + 4u;
         eval.elements = 4 * texels_per_page;
         eval.tail = 0;
         eval.rgb32 = c.long_mode;
         eval.sparse = map;
         eval.bound_pages = 0x5;
         eval.list(&nir_shader_get_entrypoint(b.shader)->body);
         EXPECT_EQ(eval.map_reads, 1u);
         ASSERT_EQ(eval.outputs.size(), 1u);
         if (page == 1) {
            for (unsigned ch = 0; ch < 4; ++ch)
               EXPECT_EQ(eval.outputs[0][ch], 0u);
         } else if (c.words_per_texel > 0) {
            for (unsigned ch = 0; ch < c.words_per_texel; ++ch)
               EXPECT_EQ(eval.outputs[0][ch],
                         BufferGraphEvaluator::raw_word(
                            uint64_t(eval.index) * c.words_per_texel + ch));
         } else {
            const uint32_t w = BufferGraphEvaluator::raw_word(eval.index / 4);
            const uint32_t byte = (w >> (8 * (eval.index & 3))) & 0xffu;
            EXPECT_EQ(eval.outputs[0][0], byte);
         }
      }

      ralloc_free(b.shader);
   }
}

/* Single-fetch loops whose buffer handle is loop-invariant (including handles
 * computed inside the loop header from root/push constants) unswitch the format
 * and sparse-residency checks outside the loop so hot raw and hardware 2D
 * iterations execute branch-free with a single preheader metadata load. */
TEST(BufferFormatGroups, UnswitchesSingleFetchLoopFormats)
{
   const uint32_t elsize_log2 = 2, texels_per_page = AIL_PAGESIZE / 4;
   const uint32_t sparse_map =
      (uint32_t(BufferGraphEvaluator::map_address / AIL_PAGESIZE)
       << AGX_G17P_BUFFER_TEXTURE_SPARSE_MAP_SHIFT) |
      elsize_log2;

   struct Case {
      unsigned mask;
      unsigned comps;
      bool is_float;
      bool sparse_feature;
   };
   const Case cases[] = {
      {0x1, 1, false, false},
      {0x3, 2, false, false},
      {0x7, 3, false, false},
      {0xf, 4, false, false},
      {0x3, 2, true, false},
      {0xf, 4, true, true},
   };

   for (const Case &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "mask=" << c.mask << " float=" << c.is_float
                   << " sparse=" << c.sparse_feature);

      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_VERTEX, &agx_nir_options, "loop buffer unswitch");
      nir_def *base_idx = nir_load_vertex_id(&b);
      nir_def *trip = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *zero_vec = nir_replicate(&b, zero, c.comps);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_cursor_current_block(b.cursor);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);

      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, c.comps, 32);

      /* In-loop invariant handle chain via load_root_agx +
       * load_global_constant_bounded (mirroring lowered UBO/root bindless
       * descriptor indexing in Vulkan). */
      nir_def *root = nir_load_root_agx(&b);
      nir_def *push_idx =
         c.is_float
            ? nir_load_global_constant_bounded(
                 &b, 1, 32, root, zero, nir_imm_int(&b, 256), .align_mul = 4)
            : nir_load_global_constant_offset(&b, 1, 32, root, zero,
                                              .align_mul = 4);
      nir_def *clamped_idx = nir_umin(&b, push_idx, nir_imm_int(&b, 0xff));
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_ishl_imm(&b, clamped_idx, 7),
                                .desc_set = 0);

      nir_def *coord = nir_iadd(&b, base_idx, &i_phi->def);
      nir_tex_instr *tex =
         buffer_fetch(&b, handle, coord, zero,
                      c.is_float ? nir_type_float32 : nir_type_uint32);
      nir_def *val = nir_trim_vector(&b, &tex->def, c.comps);
      nir_def *acc_next = nir_iadd(&b, &acc_phi->def, val);

      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
      nir_push_if(&b, nir_uge(&b, i_next, trip));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_block *latch = nir_cursor_current_block(b.cursor);

      nir_phi_instr_add_src(i_phi, pre, zero);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
      nir_phi_instr_add_src(acc_phi, pre, zero_vec);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

      nir_pop_loop(&b, loop);
      nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, c.sparse_feature, false, false);

      /* Must have 3 specialized loops (raw, hw 2D, fallback). */
      unsigned loop_count = 0;
      nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
      nir_foreach_block(block, impl) {
         nir_cf_node *next = nir_cf_node_next(&block->cf_node);
         if (next && next->type == nir_cf_node_loop)
            ++loop_count;
      }
      EXPECT_EQ(loop_count, 3u);

      const uint32_t modes[] = {
         AGX_G17P_BUFFER_TEXTURE_RAW_NONE,
         AGX_G17P_BUFFER_TEXTURE_RAW_RGB32,
         AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT,
         AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
         AGX_G17P_BUFFER_TEXTURE_RAW_R32,
         AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT,
         AGX_G17P_BUFFER_TEXTURE_RAW_RG32,
         AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT,
      };
      for (uint32_t mode : modes) {
         for (uint32_t elements : {0u, 5u, 16u}) {
            BufferGraphEvaluator eval;
            eval.index = 2;
            eval.elements = elements;
            eval.tail = 3;
            eval.rgb32 = mode;
            eval.push_word0 = 0;
            eval.push_word1 = 6; /* 6 iterations */
            eval.list(&impl->body);
            ASSERT_EQ(eval.outputs.size(), 1u);

            /* Verify exact per-channel sum across 6 iterations. */
            const uint32_t one =
               mode >= AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT ? 0x3f800000u
                                                               : 1u;
            unsigned words_per_texel = 0;
            if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32 ||
                mode == AGX_G17P_BUFFER_TEXTURE_RAW_R32_FLOAT)
               words_per_texel = 1;
            else if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32 ||
                     mode == AGX_G17P_BUFFER_TEXTURE_RAW_RG32_FLOAT)
               words_per_texel = 2;
            else if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32 ||
                     mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGB32_FLOAT)
               words_per_texel = 3;
            else if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32)
               words_per_texel = 4;

            uint32_t expected[4] = {0, 0, 0, 0};
            for (unsigned iter = 0; iter < 6; ++iter) {
               const uint32_t coord_i = eval.index + iter;
               const bool oob = coord_i >= elements;
               for (unsigned ch = 0; ch < c.comps; ++ch) {
                  uint32_t v = 0;
                  if (mode == AGX_G17P_BUFFER_TEXTURE_RAW_NONE) {
                     v = BufferGraphEvaluator::texture_word(
                        oob ? UINT32_MAX : coord_i + eval.tail, ch);
                  } else if (!oob) {
                     if (ch < words_per_texel)
                        v = BufferGraphEvaluator::raw_word(
                           uint64_t(coord_i) * words_per_texel + ch);
                     else
                        v = ch == 3 ? one : 0u;
                  } else {
                     v = (c.is_float && elements > 0 && ch == 3 &&
                          words_per_texel < 4)
                            ? one
                            : 0u;
                  }
                  expected[ch] += v;
               }
            }
            for (unsigned ch = 0; ch < c.comps; ++ch) {
               EXPECT_EQ(eval.outputs[0][ch], expected[ch])
                  << "mode=" << mode << " elements=" << elements
                  << " ch=" << ch;
            }

            /* Fast-path loops read raw_mode only once before entering the loop. */
            const bool takes_hw_fast = mode == AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
            const bool takes_raw_fast =
               elements > 0 &&
               ((c.mask & 0x8u)
                   ? mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32
                : (c.mask & ~0x1u) == 0
                   ? mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE
                : (c.mask & ~0x3u) == 0
                   ? (words_per_texel >= 2)
                   : (words_per_texel >= 3));
            if (takes_raw_fast || takes_hw_fast) {
               EXPECT_EQ(eval.mode_reads, 1u)
                  << "mode=" << mode << " elements=" << elements;
               EXPECT_EQ(eval.size_reads, 1u);
               if (takes_raw_fast) {
                  EXPECT_EQ(eval.base_reads, 1u);
               }
               if (takes_hw_fast) {
                  EXPECT_EQ(eval.tail_reads, 1u);
               }
            }
         }
      }

      /* Sparse RAW_NONE view must take fallback and mask unbound pages. */
      if (c.sparse_feature) {
         BufferGraphEvaluator eval;
         eval.index = texels_per_page - 1u; /* crosses page 0 (bound) -> page 1 (unbound) */
         eval.elements = 4 * texels_per_page;
         eval.tail = 0;
         eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_NONE;
         eval.sparse = sparse_map;
         eval.bound_pages = 0x1; /* only page 0 bound */
         eval.push_word0 = 0;
         eval.push_word1 = 3;
         eval.list(&impl->body);
         ASSERT_EQ(eval.outputs.size(), 1u);
         EXPECT_EQ(eval.map_reads, 3u);
         for (unsigned ch = 0; ch < c.comps; ++ch) {
            EXPECT_EQ(eval.outputs[0][ch],
                      BufferGraphEvaluator::texture_word(texels_per_page - 1u,
                                                         ch));
         }
      }

      ralloc_free(b.shader);
   }
}

/* Loops whose texture handle varies per iteration cannot unswitch format. */
TEST(BufferFormatGroups, SkipsLoopWithVariantBufferHandle)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "variant handle loop");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_cursor_current_block(b.cursor);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

   nir_def *handle =
      nir_bindless_image_agx(&b, nir_ishl_imm(&b, &i_phi->def, 7),
                             .desc_set = 0);
   nir_tex_instr *tex = buffer_fetch(&b, handle, &i_phi->def, zero);
   nir_def *acc_next =
      nir_iadd(&b, &acc_phi->def, nir_channel(&b, &tex->def, 0));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_uge_imm(&b, i_next, 4));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_block *latch = nir_cursor_current_block(b.cursor);

   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

   nir_pop_loop(&b, loop);
   nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

   lower_buffer_shader(b.shader, false, false, false);

   unsigned loop_count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(b.shader)) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (next && next->type == nir_cf_node_loop)
         ++loop_count;
   }
   EXPECT_EQ(loop_count, 1u);
   ralloc_free(b.shader);
}

/* Top-tested loops whose buffer fetch is guarded by an early exit must not
 * hoist descriptor metadata loads into the preheader (0-trip loops may never
 * bind the descriptor). */
TEST(BufferFormatGroups, SkipsConditionalLoopFetch)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "top-tested loop");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *trip = nir_load_push_constant(&b, 1, 32, nir_imm_int(&b, 4));
   nir_def *handle = nir_bindless_image_agx(&b, zero, .desc_set = 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_cursor_current_block(b.cursor);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

   nir_push_if(&b, nir_uge(&b, &i_phi->def, trip));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);

   nir_tex_instr *tex = buffer_fetch(&b, handle, &i_phi->def, zero);
   nir_def *acc_next =
      nir_iadd(&b, &acc_phi->def, nir_channel(&b, &tex->def, 0));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_block *latch = nir_cursor_current_block(b.cursor);

   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

   nir_pop_loop(&b, loop);
   nir_store_global(&b, &acc_phi->def, nir_imm_int64(&b, 0x200000));

   lower_buffer_shader(b.shader, false, false, false);

   unsigned loop_count = 0;
   nir_function_impl *impl = nir_shader_get_entrypoint(b.shader);
   nir_foreach_block(block, impl) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (next && next->type == nir_cf_node_loop)
         ++loop_count;
   }
   EXPECT_EQ(loop_count, 1u);

   /* 0-iteration run must never touch any descriptor metadata. */
   BufferGraphEvaluator eval;
   eval.index = 0;
   eval.elements = 4;
   eval.tail = 0;
   eval.rgb32 = AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32;
   eval.push_word1 = 0;
   eval.list(&impl->body);
   EXPECT_EQ(eval.mode_reads, 0u);
   EXPECT_EQ(eval.size_reads, 0u);
   ASSERT_EQ(eval.outputs.size(), 1u);
   EXPECT_EQ(eval.outputs[0][0], 0u);

   ralloc_free(b.shader);
}

static unsigned
count_loops(nir_shader *shader)
{
   unsigned loop_count = 0;
   nir_foreach_block(block, nir_shader_get_entrypoint(shader)) {
      nir_cf_node *next = nir_cf_node_next(&block->cf_node);
      if (next && next->type == nir_cf_node_loop)
         ++loop_count;
   }
   return loop_count;
}

static nir_tex_instr *
sample_2d(nir_builder *b, nir_texop op, nir_def *coord, nir_def *extra = nullptr)
{
   const unsigned num_srcs = extra ? 4 : 3;
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, num_srcs);
   tex->op = op;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_type_float32;
   tex->coord_components = 2;
   nir_def *tex_h = nir_bindless_image_agx(b, nir_imm_int(b, 0), .desc_set = 1);
   nir_def *samp_h = nir_bindless_sampler_agx(
      b, nir_imm_int(b, 32), nir_imm_intN_t(b, 28, 16), .desc_set = 1);
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, tex_h);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_sampler_handle, samp_h);
   if (extra) {
      tex->src[3] = nir_tex_src_for_ssa(
         op == nir_texop_txb ? nir_tex_src_bias : nir_tex_src_lod, extra);
   }
   nir_def_init(&tex->instr, &tex->def, op == nir_texop_lod ? 2 : 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   return tex;
}

/* Loops containing barriers must not be unswitched across format branches:
 * when lanes (or subgroups within a workgroup) take different buffer format
 * paths, splitting a workgroup or subgroup barrier across divergent branches
 * deadlocks the GPU. */
TEST(BufferFormatGroups, SkipsLoopWithBarrierAndDivergentHandle)
{
   struct Case {
      mesa_scope exec_scope;
      mesa_scope mem_scope;
      bool non_uniform_flag;
   };
   const Case cases[] = {
      {SCOPE_WORKGROUP, SCOPE_WORKGROUP, true},
      {SCOPE_WORKGROUP, SCOPE_WORKGROUP, false},
      {SCOPE_SUBGROUP, SCOPE_SUBGROUP, true},
      {SCOPE_NONE, SCOPE_WORKGROUP, true},
   };

   for (const Case &c : cases) {
      SCOPED_TRACE(::testing::Message()
                   << "exec=" << c.exec_scope << " mem=" << c.mem_scope
                   << " nonuniform=" << c.non_uniform_flag);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop barrier unswitch");
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *desc_idx = nir_iand_imm(&b, lane, 1);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_ishl_imm(&b, desc_idx, 7),
                                .desc_set = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_cursor_current_block(b.cursor);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

      nir_tex_instr *tex = buffer_fetch(&b, handle, &i_phi->def, zero);
      tex->texture_non_uniform = c.non_uniform_flag;
      nir_barrier(&b, .execution_scope = c.exec_scope,
                  .memory_scope = c.mem_scope,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
      nir_def *acc_next =
         nir_iadd(&b, &acc_phi->def, nir_channel(&b, &tex->def, 0));
      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
      nir_push_if(&b, nir_uge_imm(&b, i_next, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_block *latch = nir_cursor_current_block(b.cursor);

      nir_phi_instr_add_src(i_phi, pre, zero);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

      nir_pop_loop(&b, loop);
      nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, false, false);
      EXPECT_EQ(count_loops(b.shader), 1u);
      ralloc_free(b.shader);
   }
}

/* Loops containing subgroup cross-lane operations (subgroupAdd / reduce,
 * inclusive_scan, ballot, shuffle, vote) must not be unswitched across format
 * branches: with a lane-divergent buffer handle, splitting the loop partitions
 * active lanes across separate copies and produces wrong cross-lane results. */
TEST(BufferFormatGroups, SkipsLoopWithSubgroupOpsAndDivergentHandle)
{
   enum SubgroupOp { OP_REDUCE, OP_SCAN, OP_BALLOT, OP_SHUFFLE, OP_VOTE };
   for (bool non_uniform_flag : {true, false}) {
      for (SubgroupOp op : {OP_REDUCE, OP_SCAN, OP_BALLOT, OP_SHUFFLE, OP_VOTE}) {
         SCOPED_TRACE(::testing::Message()
                      << "op=" << op << " nonuniform=" << non_uniform_flag);
         nir_builder b = nir_builder_init_simple_shader(
            MESA_SHADER_COMPUTE, &agx_nir_options, "loop subgroup unswitch");
         nir_def *zero = nir_imm_int(&b, 0);
         nir_def *lane = nir_load_local_invocation_index(&b);
         nir_def *desc_idx = nir_iand_imm(&b, lane, 1);
         nir_def *handle =
            nir_bindless_image_agx(&b, nir_ishl_imm(&b, desc_idx, 7),
                                   .desc_set = 0);

         nir_block *pre = nir_cursor_current_block(b.cursor);
         nir_loop *loop = nir_push_loop(&b);
         nir_block *hdr = nir_cursor_current_block(b.cursor);

         nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
         nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
         nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

         nir_tex_instr *tex = buffer_fetch(&b, handle, &i_phi->def, zero);
         tex->texture_non_uniform = non_uniform_flag;
         nir_def *v = nir_channel(&b, &tex->def, 0);
         nir_def *lane_val = nullptr;
         switch (op) {
         case OP_REDUCE:
            lane_val = nir_reduce(&b, v, .reduction_op = nir_op_iadd);
            break;
         case OP_SCAN:
            lane_val = nir_inclusive_scan(&b, v, .reduction_op = nir_op_iadd);
            break;
         case OP_BALLOT:
            lane_val = nir_ballot(&b, 1, 32, nir_ine_imm(&b, v, 0));
            break;
         case OP_SHUFFLE:
            lane_val = nir_shuffle(&b, v, nir_ixor(&b, lane, nir_imm_int(&b, 1)));
            break;
         case OP_VOTE:
            lane_val = nir_b2i32(&b, nir_vote_any(&b, 1, nir_ine_imm(&b, v, 0)));
            break;
         }
         nir_def *acc_next = nir_iadd(&b, &acc_phi->def, lane_val);
         nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
         nir_push_if(&b, nir_uge_imm(&b, i_next, 4));
         nir_jump(&b, nir_jump_break);
         nir_pop_if(&b, NULL);
         nir_block *latch = nir_cursor_current_block(b.cursor);

         nir_phi_instr_add_src(i_phi, pre, zero);
         nir_phi_instr_add_src(i_phi, latch, i_next);
         nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
         nir_phi_instr_add_src(acc_phi, pre, zero);
         nir_phi_instr_add_src(acc_phi, latch, acc_next);
         nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

         nir_pop_loop(&b, loop);
         nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

         lower_buffer_shader(b.shader, false, false, false);
         EXPECT_EQ(count_loops(b.shader), 1u);
         ralloc_free(b.shader);
      }
   }
}

/* Fragment loops with explicit derivatives (ddx/ddy and fine/coarse variants)
 * or implicit-LOD texture ops must not be unswitched across format branches,
 * since splitting quads across branches breaks neighbor derivatives. An
 * explicit-LOD texture op (txl) in the same fragment loop still unswitches. */
TEST(BufferFormatGroups, SkipsFragmentLoopWithDerivativesOrImplicitLod)
{
   enum FragOp {
      OP_DDX,
      OP_DDY,
      OP_DDX_FINE,
      OP_DDY_FINE,
      OP_DDX_COARSE,
      OP_DDY_COARSE,
      OP_TEX,
      OP_TXB,
      OP_LOD,
      OP_TXL_SAFE,
   };
   const FragOp ops[] = {
      OP_DDX,        OP_DDY,       OP_DDX_FINE, OP_DDY_FINE, OP_DDX_COARSE,
      OP_DDY_COARSE, OP_TEX,       OP_TXB,      OP_LOD,      OP_TXL_SAFE,
   };

   for (FragOp op : ops) {
      SCOPED_TRACE(op);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_FRAGMENT, &agx_nir_options, "frag loop deriv unswitch");
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *zero_f = nir_imm_float(&b, 0.0f);
      nir_def *pos = nir_load_frag_coord(&b);
      nir_def *uv = nir_trim_vector(&b, pos, 2);
      nir_def *desc_idx =
         nir_iand_imm(&b, nir_f2u32(&b, nir_channel(&b, pos, 0)), 1);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_ishl_imm(&b, desc_idx, 7),
                                .desc_set = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_cursor_current_block(b.cursor);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

      nir_tex_instr *tex =
         buffer_fetch(&b, handle, &i_phi->def, zero, nir_type_float32);
      tex->texture_non_uniform = true;
      nir_def *v = nir_channel(&b, &tex->def, 0);
      nir_def *extra = nullptr;
      switch (op) {
      case OP_DDX:
         extra = nir_ddx(&b, v);
         break;
      case OP_DDY:
         extra = nir_ddy(&b, v);
         break;
      case OP_DDX_FINE:
         extra = nir_ddx_fine(&b, v);
         break;
      case OP_DDY_FINE:
         extra = nir_ddy_fine(&b, v);
         break;
      case OP_DDX_COARSE:
         extra = nir_ddx_coarse(&b, v);
         break;
      case OP_DDY_COARSE:
         extra = nir_ddy_coarse(&b, v);
         break;
      case OP_TEX:
         extra = nir_channel(&b, &sample_2d(&b, nir_texop_tex, uv)->def, 0);
         break;
      case OP_TXB:
         extra = nir_channel(
            &b, &sample_2d(&b, nir_texop_txb, uv, nir_imm_float(&b, 1.5f))->def,
            0);
         break;
      case OP_LOD:
         extra = nir_channel(&b, &sample_2d(&b, nir_texop_lod, uv)->def, 0);
         break;
      case OP_TXL_SAFE:
         extra =
            nir_channel(&b, &sample_2d(&b, nir_texop_txl, uv, zero_f)->def, 0);
         break;
      }
      nir_def *acc_next = nir_fadd(&b, &acc_phi->def, nir_fadd(&b, v, extra));
      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
      nir_push_if(&b, nir_uge_imm(&b, i_next, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_block *latch = nir_cursor_current_block(b.cursor);

      nir_phi_instr_add_src(i_phi, pre, zero);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
      nir_phi_instr_add_src(acc_phi, pre, zero_f);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

      nir_pop_loop(&b, loop);
      nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, false, false);
      EXPECT_EQ(count_loops(b.shader), op == OP_TXL_SAFE ? 3u : 1u);
      ralloc_free(b.shader);
   }
}

/* Loops with atomic, coherent, or volatile memory accesses must not be
 * unswitched across format branches. */
TEST(BufferFormatGroups, SkipsLoopWithAtomicCoherentOrVolatileAccess)
{
   enum MemOp {
      OP_GLOBAL_ATOMIC,
      OP_SHARED_ATOMIC,
      OP_COHERENT_LOAD,
      OP_VOLATILE_STORE,
      OP_ATOMIC_SHARED_LOAD,
   };
   const MemOp ops[] = {
      OP_GLOBAL_ATOMIC,  OP_SHARED_ATOMIC,      OP_COHERENT_LOAD,
      OP_VOLATILE_STORE, OP_ATOMIC_SHARED_LOAD,
   };

   for (MemOp op : ops) {
      SCOPED_TRACE(op);
      nir_builder b = nir_builder_init_simple_shader(
         MESA_SHADER_COMPUTE, &agx_nir_options, "loop mem ordering unswitch");
      nir_def *zero = nir_imm_int(&b, 0);
      nir_def *lane = nir_load_local_invocation_index(&b);
      nir_def *handle =
         nir_bindless_image_agx(&b, nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1), 7),
                                .desc_set = 0);

      nir_block *pre = nir_cursor_current_block(b.cursor);
      nir_loop *loop = nir_push_loop(&b);
      nir_block *hdr = nir_cursor_current_block(b.cursor);

      nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
      nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
      nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

      nir_tex_instr *tex = buffer_fetch(&b, handle, &i_phi->def, zero);
      tex->texture_non_uniform = true;
      nir_def *v = nir_channel(&b, &tex->def, 0);
      nir_def *extra = v;
      switch (op) {
      case OP_GLOBAL_ATOMIC:
         extra = nir_global_atomic(&b, 32, nir_imm_int64(&b, 0x300000), v,
                                   .atomic_op = nir_atomic_op_iadd);
         break;
      case OP_SHARED_ATOMIC:
         extra = nir_shared_atomic(&b, 32, zero, v,
                                   .atomic_op = nir_atomic_op_iadd);
         break;
      case OP_COHERENT_LOAD:
         extra = nir_load_global(&b, 1, 32, nir_imm_int64(&b, 0x300000),
                                 .access = ACCESS_COHERENT, .align_mul = 4);
         break;
      case OP_VOLATILE_STORE:
         nir_store_global(&b, v, nir_imm_int64(&b, 0x300000),
                          .access = ACCESS_VOLATILE, .align_mul = 4);
         break;
      case OP_ATOMIC_SHARED_LOAD:
         extra = nir_load_shared(&b, 1, 32, zero, .access = ACCESS_ATOMIC,
                                 .align_mul = 4);
         break;
      }
      nir_def *acc_next = nir_iadd(&b, &acc_phi->def, extra);
      nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
      nir_push_if(&b, nir_uge_imm(&b, i_next, 4));
      nir_jump(&b, nir_jump_break);
      nir_pop_if(&b, NULL);
      nir_block *latch = nir_cursor_current_block(b.cursor);

      nir_phi_instr_add_src(i_phi, pre, zero);
      nir_phi_instr_add_src(i_phi, latch, i_next);
      nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
      nir_phi_instr_add_src(acc_phi, pre, zero);
      nir_phi_instr_add_src(acc_phi, latch, acc_next);
      nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

      nir_pop_loop(&b, loop);
      nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

      lower_buffer_shader(b.shader, false, false, false);
      EXPECT_EQ(count_loops(b.shader), 1u);
      ralloc_free(b.shader);
   }
}

/* Normal compute loops without lane-dependent, barrier, derivative, or
 * atomic/coherent/volatile operations still unswitch cleanly and compute exact
 * per-lane results on both raw and hardware 2D buffer paths. */
TEST(BufferFormatGroups, UnswitchesSafeComputeLoop)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &agx_nir_options, "safe compute loop unswitch");
   nir_def *zero = nir_imm_int(&b, 0);
   nir_def *lane = nir_load_local_invocation_index(&b);
   nir_def *handle =
      nir_bindless_image_agx(&b, nir_ishl_imm(&b, nir_iand_imm(&b, lane, 1), 7),
                             .desc_set = 0);

   nir_block *pre = nir_cursor_current_block(b.cursor);
   nir_loop *loop = nir_push_loop(&b);
   nir_block *hdr = nir_cursor_current_block(b.cursor);

   nir_phi_instr *i_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&i_phi->instr, &i_phi->def, 1, 32);
   nir_phi_instr *acc_phi = nir_phi_instr_create(b.shader);
   nir_def_init(&acc_phi->instr, &acc_phi->def, 1, 32);

   nir_tex_instr *tex = buffer_fetch(&b, handle, &i_phi->def, zero);
   tex->texture_non_uniform = true;
   nir_def *acc_next =
      nir_iadd(&b, &acc_phi->def, nir_channel(&b, &tex->def, 0));
   nir_def *i_next = nir_iadd_imm(&b, &i_phi->def, 1);
   nir_push_if(&b, nir_uge_imm(&b, i_next, 4));
   nir_jump(&b, nir_jump_break);
   nir_pop_if(&b, NULL);
   nir_block *latch = nir_cursor_current_block(b.cursor);

   nir_phi_instr_add_src(i_phi, pre, zero);
   nir_phi_instr_add_src(i_phi, latch, i_next);
   nir_instr_insert(nir_before_block(hdr), &i_phi->instr);
   nir_phi_instr_add_src(acc_phi, pre, zero);
   nir_phi_instr_add_src(acc_phi, latch, acc_next);
   nir_instr_insert(nir_before_block(hdr), &acc_phi->instr);

   nir_pop_loop(&b, loop);
   nir_store_global(&b, acc_next, nir_imm_int64(&b, 0x200000));

   lower_buffer_shader(b.shader, false, false, false);
   EXPECT_EQ(count_loops(b.shader), 3u);

   for (uint32_t mode : {AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32,
                         AGX_G17P_BUFFER_TEXTURE_RAW_NONE}) {
      BufferGraphEvaluator eval;
      eval.index = mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32 ? 0 : 1;
      eval.elements = 8;
      eval.tail = 2;
      eval.rgb32 = mode;
      eval.list(&nir_shader_get_entrypoint(b.shader)->body);
      ASSERT_EQ(eval.outputs.size(), 1u);
      EXPECT_EQ(eval.mode_reads, 1u);
      EXPECT_EQ(eval.size_reads, 1u);
      uint32_t expected = 0;
      for (uint32_t i = 0; i < 4; ++i) {
         expected += mode == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32
                        ? BufferGraphEvaluator::raw_word(uint64_t(i) * 4)
                        : BufferGraphEvaluator::texture_word(i + eval.tail, 0);
      }
      EXPECT_EQ(eval.outputs[0][0], expected);
   }

   ralloc_free(b.shader);
}
