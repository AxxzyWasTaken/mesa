#include <algorithm>
#include <array>
#include <cstdint>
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
    * word for the first 32 pages */
   static constexpr uint64_t map_address = UINT64_C(0x40000000);
   uint32_t sparse = 0, bound_pages = 0;
   unsigned map_reads = 0;
   unsigned tail_reads = 0;
   unsigned raw_reads = 0, rgba_reads = 0, texture_reads = 0;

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
            case nir_op_umax: result[c] = std::max(src(0), src(1)); break;
            case nir_op_usub_sat: result[c] = src(0) > src(1) ? src(0) - src(1) : 0; break;
            case nir_op_ult: result[c] = src(0) < src(1); break;
            case nir_op_ishl: result[c] = src(0) << (src(1) & 63); break;
            case nir_op_ushr: result[c] = src(0) >> (src(1) & 63); break;
            case nir_op_udiv: result[c] = src(0) / src(1); break;
            case nir_op_umod: result[c] = src(0) % src(1); break;
            case nir_op_u2u16:
            case nir_op_i2i16: result[c] = src(0) & 0xffffu; break;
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
      } else if (instr->type == nir_instr_type_intrinsic) {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         def = nir_intrinsic_infos[intr->intrinsic].has_dest ? &intr->def : nullptr;
         switch (intr->intrinsic) {
         case nir_intrinsic_load_global_invocation_id:
            result[0] = index;
            break;
         case nir_intrinsic_load_from_texture_handle_agx:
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
            } else if (addr >= map_address) {
               EXPECT_NE(sparse, 0u) << "read a map that does not exist";
               switch (addr - map_address) {
               case AGX_SPARSE_BUFFER_MAP_RESOURCE_BASE_OFFSET:
                  result[0] = 0x100000;
                  break;
               case AGX_SPARSE_BUFFER_MAP_PAGE_COUNT_OFFSET: result[0] = 32; break;
               case AGX_SPARSE_BUFFER_MAP_BITMAP_OFFSET:
                  result[0] = bound_pages;
                  ++map_reads;
                  break;
               default: ADD_FAILURE() << "Unexpected map read " << addr;
               }
            } else if (addr >= UINT64_C(0x100000)) {
               uint64_t word = (addr - 0x100000) / 4;
               for (unsigned c = 0; c < intr->def.num_components; ++c)
                  result[c] = raw_word(word + c);
               if (rgb32 == AGX_G17P_BUFFER_TEXTURE_RAW_RGBA32)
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
               case AGX_G17P_BUFFER_TEXTURE_ADDRESS_OFFSET: result[0] = 0x100000; break;
               case AGX_G17P_BUFFER_TEXTURE_RGB32_OFFSET: result[0] = rgb32; break;
               case AGX_G17P_BUFFER_TEXTURE_SPARSE_OFFSET: result[0] = sparse; break;
               default: ADD_FAILURE() << "Unexpected metadata " << addr;
               }
            }
            break;
         }
         case nir_intrinsic_store_global:
            outputs.push_back(values.at(intr->src[0].ssa));
            break;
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
      /* The memory side's in-bounds and per-read copies */
      EXPECT_EQ(count_long_reads(&choices[0]->then_list), 2 * 4u);
      EXPECT_EQ(count_long_reads(&choices[0]->else_list),
                bit_size == 32 ? 0u : 4u);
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
         lower_buffer_shader(b.shader);
         auto choices = format_choices(b.shader);
         ASSERT_EQ(choices.size(), 1u);
         EXPECT_EQ(count_path(&choices[0]->then_list, true), 2 * std::min(count, 32u));
         EXPECT_EQ(count_path(&choices[0]->then_list, false), std::min(count, 32u));
         EXPECT_EQ(count_path(&choices[0]->else_list, true), 0u);
         EXPECT_EQ(count_path(&choices[0]->else_list, false), std::min(count, 32u));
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
                     for (unsigned i = 0; i < count; ++i) {
                        uint32_t coord = index + i;
                        bool raw = rgb && coord < elements;
                        expected_raw += raw;
                        /* Only the texture adds the tail; RGB32 reads the
                         * view's exact address (agx_abi.h). */
                        uint32_t adjusted = coord + tail;
                        uint64_t word = uint32_t(coord * 3u);
                        for (unsigned c = 0; c < 4; ++c) {
                           uint32_t expected = raw ?
                              (c < 3 ? BufferGraphEvaluator::raw_word(word + c) :
                               type == nir_type_float32 ? 0x3f800000u : 1u) :
                              BufferGraphEvaluator::texture_word(
                                 coord >= elements ? UINT32_MAX : adjusted, c);
                           EXPECT_EQ(eval.outputs[i][c], expected);
                        }
                     }
                     EXPECT_EQ(eval.raw_reads, expected_raw);
                     EXPECT_EQ(eval.texture_reads, count - expected_raw);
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
   DifferentType, SparseOpcode, SparseFeature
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
           BufferGroupControl::DifferentType, BufferGroupControl::SparseOpcode,
           BufferGroupControl::SparseFeature}) {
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
      lower_buffer_shader(b.shader, control == BufferGroupControl::SparseFeature);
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
                  EXPECT_EQ(eval.rgba_reads, in_bounds);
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
         unsigned in_bounds = 0;
         for (unsigned i = 0; i < 4; ++i)
            in_bounds += unsigned(uint32_t(idx + i) < elements);
         EXPECT_EQ(eval.rgba_reads, in_bounds);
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
                  if (mode != AGX_G17P_BUFFER_TEXTURE_RAW_NONE &&
                      idx < elements) {
                     EXPECT_EQ(eval.outputs[0][0],
                               BufferGraphEvaluator::raw_word(uint64_t(idx) * stride));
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
                      idx < elements) {
                     const bool needs_mem = (mask & ((1u << comps) - 1u)) != 0;
                     EXPECT_EQ(eval.raw_reads + eval.rgba_reads,
                               needs_mem ? 1u : 0u);
                     EXPECT_EQ(eval.texture_reads, 0u);
                     EXPECT_EQ(eval.tail_reads, 0u);
                     for (unsigned c = 0; c < 4; ++c) {
                        if (!(mask & (1u << c)))
                           continue;
                        uint32_t expected =
                           c < comps
                              ? BufferGraphEvaluator::raw_word(uint64_t(idx) * comps + c)
                              : (c == 3 ? one_bits : 0u);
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
               EXPECT_EQ(eval.raw_reads, in_bounds);
               EXPECT_EQ(eval.texture_reads, 4u - in_bounds);
               for (unsigned i = 0; i < 4; ++i) {
                  uint32_t coord = idx + i;
                  for (unsigned c = 0; c < 4; ++c) {
                     uint32_t expected;
                     if (coord < elements) {
                        expected =
                           c < comps
                              ? BufferGraphEvaluator::raw_word(uint64_t(coord) * comps + c)
                              : (c == 3 ? one_bits : 0u);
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
