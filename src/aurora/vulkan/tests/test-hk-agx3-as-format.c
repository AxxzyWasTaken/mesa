/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Every chip gets one native AS format end to end: the format the AS entry
 * points dispatch on (hk_agx3_as_format_for_chip()), the encoding scratch
 * and image layout its builds size and address, and the node encoder and
 * refit programs its pipelines are created from. GEN1 (G17P and the other
 * non-M5 chips) and M5 (G17G/G17S) must not share any of them.
 */
#include "hk_acceleration_structure.h"
#include "hk_agx3_as_layout.h"
#include "hk_agx3c_acceleration_structure.h"
#include "hk_device.h"
#include "hk_instance.h"
#include "hk_physical_device.h"
#include "hk_shader.h"
#include "aurora/compiler/agx_compile.h"
#include "aurora/compiler/agx_nir.h"
#include "compiler/glsl_types.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "compiler/spirv/nir_spirv.h"
#include "util/hash_table.h"
#include "bvh/hk_build_interface.h"
#include "bvh/vk_bvh_defines.h"
#include "vk_meta.h"
#include "vk_util.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* Every check in this test is an assert(); keep them in NDEBUG builds. Only
 * after nir.h: a release libnir has no validation functions to link with.
 */
#undef NDEBUG
#include <assert.h>

static const uint32_t hploc_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal.spv.h"
};
static const uint32_t hploc_shuffle_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal_shuffle.spv.h"
};
static const uint32_t hploc_short_spv[] = {
#include "vulkan/runtime/bvh/hploc_internal_short.spv.h"
};
static const uint32_t presplit_analyze_spv[] = {
#include "vulkan/runtime/bvh/presplit_analyze.spv.h"
};
static const uint32_t presplit_triangles_spv[] = {
#include "vulkan/runtime/bvh/presplit_triangles.spv.h"
};

/* x of the LocalSize execution mode of a SPIR-V compute module. */
static unsigned
spirv_local_size_x(const uint32_t *code, size_t size_B)
{
   assert(size_B >= 20 && size_B % 4 == 0 && code[0] == 0x07230203);
   unsigned x = 0, modes = 0;
   for (size_t i = 5; i < size_B / 4;) {
      const unsigned words = code[i] >> 16, op = code[i] & 0xffff;
      assert(words && i + words <= size_B / 4);
      if (op == 16 /* OpExecutionMode */ && words >= 6 &&
          code[i + 2] == 17 /* LocalSize */) {
         x = code[i + 3];
         assert(code[i + 4] == 1 && code[i + 5] == 1);
         modes++;
      }
      i += words;
   }
   assert(modes == 1);
   return x;
}

/* A triangle leaf of `count` children fills its slots once: `count` records
 * with zero QTB blocks on G15 (`records_first`), or `blocks` QTBs then `count`
 * records on G16/G17 (`blocks_first`). */
static void
check_leaf_slots(unsigned records_first)
{
   for (unsigned count = 1; count <= 8; ++count) {
      const unsigned capacity = count < 4 ? count : 4;
      const unsigned blocks = records_first ? 0 : (count + capacity - 1) / capacity;
      const unsigned total = records_first ? HK_AGX3_LEAF_SLOTS_RECORDS_FIRST(count)
                                           : HK_AGX3_LEAF_SLOTS_BLOCKS_FIRST(count);
      assert(total == count + blocks);
      unsigned used = 0;
      for (unsigned c = 0; c < count; ++c) {
         const unsigned slot =
            records_first ? HK_AGX3_LEAF_RECORD_SLOT_RECORDS_FIRST(blocks, c)
                          : HK_AGX3_LEAF_RECORD_SLOT_BLOCKS_FIRST(blocks, c);
         assert(slot < total && !(used & (1u << slot)));
         assert(slot == (records_first ? c : blocks + c));
         used |= 1u << slot;
      }
      for (unsigned b = 0; b < blocks; ++b) {
         const unsigned slot = HK_AGX3_LEAF_QTB_SLOT_BLOCKS_FIRST(count, b);
         assert(slot < total && !(used & (1u << slot)));
         assert(slot == b);
         used |= 1u << slot;
      }
      assert(used == (1u << total) - 1);
   }
}

/* G15 mixed inner+leaf nodes pack inner_count (1..7) and leaf_count (1..7)
 * with inner_count + leaf_count <= 8 into the 6-bit hardware control field,
 * placing inner children in slots 0..inner-1 and leaf records in slots
 * inner..inner+leaf-1 (total = inner + leaf slots, zero QTBs). */
static void
check_gen1_mixed_node_layout(void)
{
   unsigned valid_pairs = 0;
   for (unsigned inner = 1; inner <= 7; ++inner) {
      for (unsigned leaves = 1; leaves + inner <= 8; ++leaves) {
         const unsigned packed = HK_AGX3_MIXED_COUNTS(inner, leaves);
         assert(HK_AGX3_MIXED_INNER_COUNT(packed) == inner);
         assert(HK_AGX3_MIXED_LEAF_COUNT(packed) == leaves);
         assert((packed & ~0x3fu) == 0u);
         assert(packed != 0x00u && packed != 0x3fu);
         const unsigned total = inner + leaves;
         unsigned used = 0;
         for (unsigned i = 0; i < inner; ++i) {
            assert(i < total && !(used & (1u << i)));
            used |= 1u << i;
         }
         for (unsigned l = 0; l < leaves; ++l) {
            const unsigned slot = inner + l;
            assert(slot < total && !(used & (1u << slot)));
            used |= 1u << slot;
         }
         assert(used == (1u << total) - 1u);
         ++valid_pairs;
      }
   }
   assert(valid_pairs == 28);
}

static void
check_m5_qtb_layout(void)
{
   for (unsigned count = 1; count <= 8; ++count) {
      const unsigned capacity = MIN2(count, 4);
      const unsigned blocks = HK_AGX3_M5_QTB_BLOCK_COUNT(count);
      assert(blocks == DIV_ROUND_UP(count, capacity));
      for (unsigned lane = 0; lane < count; ++lane) {
         assert(HK_AGX3_M5_QTB_BLOCK(lane) == lane / capacity);
         assert(HK_AGX3_M5_QTB_LANE(lane) == lane % capacity);
      }
      for (unsigned block = 0; block < blocks; ++block) {
         unsigned present = MIN2(4, count - 4 * block);
         assert(present == MIN2(capacity, count - capacity * block));
         assert(16 + present * 12 <= 64);
      }
   }

   const uint32_t v[4][3] = {
      {0xff, 0x00, 0x97}, {0x05, 0x83, 0x49},
      {0x14, 0xff, 0x01}, {0x82, 0x00, 0x2b},
   };
   for (unsigned paired = 0; paired <= 1; ++paired) {
      const uint32_t *v3 = v[paired ? 3 : 2];
      const uint32_t words[] = {
         HK_AGX3_M5_QTB_WORD0(v3, v[2]),
         HK_AGX3_M5_QTB_WORD1(v[2], v[1]),
         HK_AGX3_M5_QTB_WORD2(v[1], v[0]),
      };
      for (unsigned i = 0; i < 12; ++i) {
         unsigned vertex = 3 - i / 3;
         unsigned axis = 2 - i % 3;
         const uint32_t *coords = vertex == 3 ? v3 : v[vertex];
         assert(((words[i / 4] >> (8 * (i % 4))) & 0xff) == coords[axis]);
      }
   }
}

static void
check_m5_root_bounds_words(void)
{
   /* Vary each coordinate through its full range, including the Y maximum
    * that crosses the word boundary. Dense values exercise overlapping bits. */
   for (unsigned axis = 0; axis < 6; ++axis) {
      for (unsigned value = 0; value < 128; ++value) {
         uint32_t lo[] = {0x7f, 0x11, 0x19}, hi[] = {0x6b, 0x7d, 0x4d};
         if (axis < 3)
            lo[axis] = value;
         else
            hi[axis - 3] = value;

         const uint64_t old = ((uint64_t)lo[0] << 57) |
                              ((uint64_t)lo[1] << 50) |
                              ((uint64_t)lo[2] << 43) |
                              ((uint64_t)hi[0] << 36) |
                              ((uint64_t)hi[1] << 29) |
                              ((uint64_t)hi[2] << 22);
         const uint64_t words =
            ((uint64_t)HK_AGX3_M5_ROOT_BOUNDS_HI(lo, hi) << 32) |
            HK_AGX3_M5_ROOT_BOUNDS_LO(hi);
         assert(words == old);
      }
   }
}

static void
check_m5_quantization_scale(void)
{
   for (unsigned e = 0; e <= 254; ++e) {
      const unsigned qtb_exp = HK_AGX3_M5_QTB_EXPONENT(e);
      const float inv_step = uif(HK_AGX3_M5_QTB_INV_STEP_BITS(qtb_exp));
      assert(isnormal(inv_step));

      /* Include subnormal deltas, exact grid lines and the adjacent
       * representable floats. Exercise underflow and overflow as well. */
      const float step = uif(qtb_exp << 23);
      const float deltas[] = {
         0.0f, FLT_TRUE_MIN, FLT_MIN, FLT_MAX,
         nextafterf(step, 0.0f), step, nextafterf(step, INFINITY),
         127.0f * step, 255.0f * step,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(deltas); ++i) {
         const float delta = deltas[i];
         assert(fui(delta * inv_step) == fui(ldexpf(delta, 127 - (int)qtb_exp)));
      }

      if (e == 0)
         continue;
      const float root_step = uif(e << 23);
      const float limit = 127.0f * root_step;
      const float extents[] = {
         0.0f, FLT_TRUE_MIN, nextafterf(limit, 0.0f), limit,
         nextafterf(limit, INFINITY), FLT_MAX,
      };
      for (unsigned i = 0; i < ARRAY_SIZE(extents); ++i) {
         const float extent = extents[i];
         if (isfinite(extent))
            assert((extent > limit) == (ceilf(extent / root_step) > 127.0f));
      }
   }
}

static float
gen1_origin_down(float x)
{
   uint32_t bits = fui(x);
   uint32_t upper = bits >> 16;
   if ((bits & 0x80000000u) != 0 && (bits & 65535u) != 0)
      ++upper;
   return uif(upper << 16);
}

static bool
gen1_fit_root_axis(float lo, float hi, float *out_base, uint32_t *out_exp)
{
   const float base = gen1_origin_down(lo);
   const float extent = hi - base;
   if (!isfinite(base) || !isfinite(extent) || lo > hi)
      return false;
   const float unit = extent * (1.0f / 127.0f);
   const uint32_t bits = fui(unit);
   uint32_t e = (bits >> 23) & 255u;
   if (e != 0 && (bits & 0x7fffffu) != 0)
      ++e;
   if (e < 1u)
      e = 1u;
   /* Single-step bump must match an unbounded loop on extent > 127 * step. */
   uint32_t e_loop = e;
   while (e_loop < 255u && extent > 127.0f * uif(e_loop << 23))
      ++e_loop;
   if (e < 255u && extent > 127.0f * uif(e << 23))
      ++e;
   assert(e == e_loop);
   if (e < 255u) {
      const float hi_bound = base + 127.0f * uif(e << 23);
      if (hi_bound < hi)
         ++e;
   }
   if (e == 255u)
      return false;
   *out_base = base;
   *out_exp = e;
   return true;
}

static void
check_gen1_root_fit_rounding(void)
{
   /* Inverted and non-finite bounds must fail cleanly. */
   float base = 0.0f;
   uint32_t exp = 0;
   assert(!gen1_fit_root_axis(2.0f, 1.0f, &base, &exp));
   assert(!gen1_fit_root_axis(NAN, 1.0f, &base, &exp));
   assert(!gen1_fit_root_axis(0.0f, INFINITY, &base, &exp));
   assert(!gen1_fit_root_axis(-FLT_MAX, FLT_MAX, &base, &exp));

   /* Exercise high-magnitude rounding cases where (hi - base) <= 127 * step(e)
    * yet base + 127 * step(e) rounds below hi before the second exponent bump,
    * as well as boundary extents across every valid exponent. */
   unsigned second_bump_hits = 0;
   const float bases[] = {
      -1.0e20f, -1048576.0f, -1024.0f, -1.0f, -0.0f, 0.0f,
      1.0f, 1024.0f, 1048576.0f, 1.0e20f,
   };
   for (unsigned bi = 0; bi < ARRAY_SIZE(bases); ++bi) {
      for (unsigned e = 1; e <= 248; ++e) {
         const float step = uif(e << 23);
         const float limit = 127.0f * step;
         const float lo_vals[] = {
            bases[bi],
            nextafterf(bases[bi], INFINITY),
            nextafterf(bases[bi], -INFINITY),
         };
         for (unsigned li = 0; li < ARRAY_SIZE(lo_vals); ++li) {
            const float lo = lo_vals[li];
            const float hi_vals[] = {
               lo,
               nextafterf(lo, INFINITY),
               lo + limit,
               nextafterf(lo + limit, -INFINITY),
               nextafterf(lo + limit, INFINITY),
            };
            for (unsigned hi_i = 0; hi_i < ARRAY_SIZE(hi_vals); ++hi_i) {
               const float hi = hi_vals[hi_i];
               if (!isfinite(hi) || lo > hi)
                  continue;
               if (!gen1_fit_root_axis(lo, hi, &base, &exp))
                  continue;
               const float s = uif(exp << 23);
               assert(base <= lo);
               assert(base + 127.0f * s >= hi);
               if (exp > 1u) {
                  const float prev_s = uif((exp - 1u) << 23);
                  if (hi - base <= 127.0f * prev_s &&
                      base + 127.0f * prev_s < hi)
                     ++second_bump_hits;
               }
            }
         }
      }
   }
   assert(second_bump_hits > 0);
}

static void
check_program(const struct hk_gen1_program *a, const struct hk_gen1_program *b)
{
   assert(a->code && b->code && a->code != b->code && strcmp(a->name, b->name));
   assert(a->size_B != b->size_B || memcmp(a->code, b->code, a->size_B));
   assert(spirv_local_size_x(a->code, a->size_B) ==
          spirv_local_size_x(b->code, b->size_B));
}

static void
check_layout(enum hk_agx3_as_format format, uint32_t leaves,
             const struct hk_agx3_as_layout *l)
{
   const uint32_t align = format == HK_AGX3_AS_FORMAT_M5 ? 1024 : 16384;
   assert(hk_agx3_as_image_align(format) == align);
   assert(hk_agx3_as_plan_tail(format) == 48);
   if (!leaves) {
      assert(l->slot_bound == 3 && l->encode_bytes == 0);
      assert(l->as_bytes == 192 + (align == 16384 ? 0 : 16 + align - 1));
      return;
   }
   const uint64_t nodes = (uint64_t)leaves + (leaves > 1 ? leaves : 2) - 1;
   const uint64_t slots = (uint64_t)leaves * 4 + 1;
   assert(l->node_bound == nodes && l->slot_bound == slots);
   assert(l->jobs == nodes * 16 && l->envelope == l->jobs + nodes * 64);
   assert(l->state == l->envelope + 48);
   /* The plan writes the indirect encode dispatch after its state. */
   assert(l->node_status == l->state + 48);
   assert(l->envelope_status == l->node_status + nodes * 4);
   const uint64_t refit_grids = (l->envelope_status + 4 + 7) & ~7u;
   assert(l->refit_grids == refit_grids);
   /* Encode, propagate and HK_AGX3_REFIT_LEVELS level launches, each a
    * six-word geometry. */
   static_assert(HK_AGX3_REFIT_GRID_BYTES == 24 && HK_AGX3_REFIT_GRID_ENCODE == 0 &&
                 HK_AGX3_REFIT_GRID_PROPAGATE == 1 && HK_AGX3_REFIT_GRID_LEVEL == 2 &&
                 HK_AGX3_REFIT_GRID_COUNT == 18, "refit launch geometries");
   assert(l->encode_bytes == refit_grids +
          (format == HK_AGX3_AS_FORMAT_GEN1 ? 18 * 24 : 0));
   assert(l->as_bytes == slots * HK_AGX3_AS_SLOT_B + 184 +
          (format == HK_AGX3_AS_FORMAT_M5 ? 16 : 0) +
                            (align == 16384 ? 0 : align - 1));
}

static struct vk_build_config m5_build_config_probe;

static VkDeviceSize
probe_m5_as_size(VkDevice _device,
                 const struct vk_acceleration_structure_build_state *state)
{
   m5_build_config_probe = state->config;
   if (state->leaf_node_count == 65536 &&
       state->config.internal_type != VK_INTERNAL_BUILD_TYPE_UPDATE) {
      /* A legacy 64-workgroup sort writes its seventh pass to the odd
       * buffer. Neither key format may truncate the leaf count or shrink
       * either scratch buffer at the 16-bit boundary. */
      assert(!state->config.packed_u64_keys);
      assert(state->morton_sort_dispatch_size == 64);
      assert(state->morton_sort_passes == 7);
      const unsigned key_size = state->config.u64_keys
         ? sizeof(struct key64_id_pair) : sizeof(struct key32_id_pair);
      assert(state->scratch.sort_buffer_offset[1] -
             state->scratch.sort_buffer_offset[0] == 65536 * key_size);
      assert(state->scratch.sort_internal_offset -
             state->scratch.sort_buffer_offset[1] == 65536 * key_size);
   }
   return hk_m5_get_as_size(_device, state);
}

static const struct vk_acceleration_structure_build_ops probe_m5_build_ops = {
   .get_build_config = hk_m5_native_build_config,
   .get_as_size = probe_m5_as_size,
   .get_encode_scratch_size = hk_m5_encode_scratch_size,
   .get_update_scratch_size = hk_m5_update_scratch_size,
};

static VkAccelerationStructureBuildSizesInfoKHR
run_m5_build_config_probe(struct hk_device *dev,
                          VkAccelerationStructureTypeKHR type,
                          VkBuildAccelerationStructureModeKHR mode,
                          VkBuildAccelerationStructureFlagsKHR flags,
                          uint32_t leaf_count)
{
   const VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                         ? VK_GEOMETRY_TYPE_INSTANCES_KHR
                         : VK_GEOMETRY_TYPE_TRIANGLES_KHR,
   };
   const VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = flags,
      .mode = mode,
      .geometryCount = 1,
      .pGeometries = &geom,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   memset(&m5_build_config_probe, 0, sizeof(m5_build_config_probe));
   vk_get_as_build_sizes(hk_device_to_handle(dev),
                         VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                         &info, &leaf_count, &sizes, &dev->accel_struct_args);
   return sizes;
}

static void
check_m5_updateable_hploc_config(void)
{
   struct hk_device dev = {
      .vk.base.type = VK_OBJECT_TYPE_DEVICE,
      .vk.as_build_ops = &probe_m5_build_ops,
      .dev.chip = AGX_CHIP_G17S,
      .m5_native_as = true,
      .accel_struct_args = {
         .subgroup_size = 32,
         .bvh_bounds_offset = 0x50,
         .morton_sort_workgroup_size = 512,
         .morton_sort_kvs_per_thread = 2,
         .morton_phase_dispatch = true,
         .hploc_shuffle_max_leaves = 4096,
         .has_update = true,
      },
   };

   const VkBuildAccelerationStructureFlagsKHR upd =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR cmp =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_build =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_trace =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

   static const struct {
      VkAccelerationStructureTypeKHR type;
      VkBuildAccelerationStructureModeKHR mode;
      VkBuildAccelerationStructureFlagsKHR flags;
      uint32_t leaves;
      enum vk_internal_build_type expect_type;
      bool expect_updateable;
   } cases[] = {
      /* Updateable BLAS initial builds (>4 leaves) use H-PLOC unless
       * PREFER_FAST_BUILD is set. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 5, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },

      /* Small BLAS (<=4 leaves) stays on LBVH. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 1, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4, VK_INTERNAL_BUILD_TYPE_LBVH, true },

      /* PREFER_FAST_BUILD keeps LBVH even with ALLOW_UPDATE / COMPACTION. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp | fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_build | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },

      /* MODE_UPDATE always stays on UPDATE. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_UPDATE, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_UPDATE, true },

      /* Non-updateable BLAS behavior is preserved. */
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        cmp, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, false },

      /* TLAS behavior is preserved across <=4 leaves, fused, and large builds. */
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 256, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 257, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4097, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 65535, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      run_m5_build_config_probe(&dev, cases[i].type, cases[i].mode,
                                cases[i].flags, cases[i].leaves);
      assert(m5_build_config_probe.internal_type == cases[i].expect_type);
      assert(m5_build_config_probe.updateable == cases[i].expect_updateable);
      assert(((m5_build_config_probe.build_flags &
               VK_BUILD_FLAG_ALWAYS_ACTIVE) != 0) == cases[i].expect_updateable);
      /* The envelope refuses infinite bounds in builds and in updates. */
      assert(m5_build_config_probe.build_flags & VK_LEAF_BUILD_FLAGS &
             VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS);
      /* Top-level builds too large for the fused leaf and Morton pass use
       * packed 64-bit Morton keys up to VK_PACKED64_MAX_LEAVES (65534) and
       * fall back to 12-byte u64 keys above that; fused TLAS builds, updates,
       * and bottom-level builds keep 32-bit keys. */
      const bool expect_tlas_64 =
         cases[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
         cases[i].mode == VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR &&
         cases[i].leaves > LEAF_MORTON_WORKGROUP_SIZE;
      assert(m5_build_config_probe.packed_u64_keys ==
             (expect_tlas_64 && cases[i].leaves <= VK_PACKED64_MAX_LEAVES));
      assert(m5_build_config_probe.u64_keys ==
             (expect_tlas_64 && cases[i].leaves > VK_PACKED64_MAX_LEAVES));
      /* Only non-fused top-level H-PLOC builds use one Morton cell size for all axes. */
      assert(((m5_build_config_probe.build_flags &
               VK_BUILD_FLAG_UNIFORM_MORTON) != 0) ==
             (expect_tlas_64 &&
              cases[i].expect_type == VK_INTERNAL_BUILD_TYPE_HPLOC));
      assert(((m5_build_config_probe.build_flags &
               VK_BUILD_FLAG_HPLOC_MERGE_CREDIT) != 0) ==
             (cases[i].expect_type == VK_INTERNAL_BUILD_TYPE_HPLOC));
   }

   /* Top-level builds keep 32-bit keys up to LEAF_MORTON_WORKGROUP_SIZE (256)
    * so they can take the fused leaf and Morton pass, select packed 64-bit keys
    * for 257..65534 leaves, and fall back cleanly to 12-byte u64 keys above
    * 65534. A size query ignores mode, so a top-level query that names UPDATE
    * must still cover the build, and one that names BUILD must cover a later
    * update. */
   static const uint32_t tlas_leaves[] = {
      0, 1, 2, 4, 5, 16, 64, 256, 257, 300, 512, 513, 1024, 1600, 6000, 8191,
      8192, 8193, 65534, 65535, 65536, 100000
   };
   for (unsigned i = 0; i < ARRAY_SIZE(tlas_leaves); ++i) {
      const bool expect_packed = tlas_leaves[i] > LEAF_MORTON_WORKGROUP_SIZE &&
                                 tlas_leaves[i] <= VK_PACKED64_MAX_LEAVES;
      const bool expect_u64 = tlas_leaves[i] > VK_PACKED64_MAX_LEAVES;
      for (unsigned u = 0; u < 2; ++u) {
         const VkBuildAccelerationStructureFlagsKHR f = u ? upd : 0;
         const VkAccelerationStructureBuildSizesInfoKHR build =
            run_m5_build_config_probe(&dev,
                                      VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                      VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                      f, tlas_leaves[i]);
         assert(m5_build_config_probe.packed_u64_keys == expect_packed);
         assert(m5_build_config_probe.u64_keys == expect_u64);
         assert(((m5_build_config_probe.build_flags &
                  VK_BUILD_FLAG_PACKED_64BIT_KEYS) != 0) == expect_packed);
         assert(((m5_build_config_probe.build_flags &
                  VK_BUILD_FLAG_64BIT_KEYS) != 0) == expect_u64);
         assert(((m5_build_config_probe.build_flags &
                  VK_BUILD_FLAG_PACKED_64BIT_MORTON17) != 0) ==
                (expect_packed && tlas_leaves[i] <= 8192));
         assert(m5_build_config_probe.internal_type ==
                (tlas_leaves[i] <= 4 ? VK_INTERNAL_BUILD_TYPE_LBVH
                                     : VK_INTERNAL_BUILD_TYPE_HPLOC));
         const VkAccelerationStructureBuildSizesInfoKHR as_update =
            run_m5_build_config_probe(&dev,
                                      VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
                                      VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                                      f, tlas_leaves[i]);
         assert(!m5_build_config_probe.packed_u64_keys);
         assert(!m5_build_config_probe.u64_keys);
         assert(!(m5_build_config_probe.build_flags &
                  (VK_BUILD_FLAG_64BIT_KEYS | VK_PACKED_64BIT_BUILD_FLAGS)));
         assert(build.accelerationStructureSize ==
                as_update.accelerationStructureSize);
         assert(as_update.buildScratchSize >= build.buildScratchSize);
         if (u)
            assert(build.updateScratchSize >= as_update.updateScratchSize);
      }
      run_m5_build_config_probe(&dev,
                                VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                0, tlas_leaves[i]);
      assert(!m5_build_config_probe.packed_u64_keys);
      assert(!m5_build_config_probe.u64_keys);
   }

   /* Scratch-size compatibility: H-PLOC initial builds and subsequent LBVH
    * refits share the same AS and build scratch sizes (dominated by M5 encode
    * scratch), and the reported updateScratchSize covers the update path's
    * LBVH node space and arrival counters. */
   static const uint32_t scratch_leaves[] = { 5, 64, 2048, 8192 };
   for (unsigned i = 0; i < ARRAY_SIZE(scratch_leaves); ++i) {
      const VkAccelerationStructureBuildSizesInfoKHR hploc =
         run_m5_build_config_probe(&dev,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                   upd, scratch_leaves[i]);
      assert(m5_build_config_probe.internal_type == VK_INTERNAL_BUILD_TYPE_HPLOC);
      const VkAccelerationStructureBuildSizesInfoKHR update =
         run_m5_build_config_probe(&dev,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
                                   upd, scratch_leaves[i]);
      assert(m5_build_config_probe.internal_type == VK_INTERNAL_BUILD_TYPE_UPDATE);
      const VkAccelerationStructureBuildSizesInfoKHR lbvh =
         run_m5_build_config_probe(&dev,
                                   VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
                                   VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
                                   upd | fast_build, scratch_leaves[i]);
      assert(m5_build_config_probe.internal_type == VK_INTERNAL_BUILD_TYPE_LBVH);
      assert(hploc.accelerationStructureSize > 0);
      assert(hploc.accelerationStructureSize == lbvh.accelerationStructureSize);
      assert(hploc.accelerationStructureSize == update.accelerationStructureSize);
      assert(hploc.buildScratchSize == lbvh.buildScratchSize);
      assert(hploc.buildScratchSize == update.buildScratchSize);
      assert(hploc.updateScratchSize >= update.updateScratchSize);
      assert(hploc.updateScratchSize >=
             update.buildScratchSize +
             (uint64_t)(scratch_leaves[i] - 1) * sizeof(uint32_t));
   }
}

static struct vk_build_config agx3b_build_config_probe;
static uint32_t agx3b_sort_workgroups_probe, agx3b_sort_passes_probe;

static VkDeviceSize
probe_agx3b_as_size(VkDevice _device,
                    const struct vk_acceleration_structure_build_state *state)
{
   agx3b_build_config_probe = state->config;
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(state->leaf_node_count, &layout));
   return layout.as_bytes;
}

static VkDeviceSize
probe_agx3b_encode_scratch_size(VkDevice _device,
                                const struct vk_acceleration_structure_build_state *state)
{
   agx3b_sort_workgroups_probe = state->morton_sort_dispatch_size;
   agx3b_sort_passes_probe = state->morton_sort_passes;
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(state->leaf_node_count, &layout));
   return layout.encode_bytes;
}

static VkDeviceSize
probe_agx3b_update_scratch_size(VkDevice _device,
                                const struct vk_acceleration_structure_build_state *state)
{
   struct hk_agx3_as_layout layout;
   assert(hk_gen1_as_layout_init(state->leaf_node_count, &layout));
   return (VkDeviceSize)state->scratch.size + (uint64_t)layout.node_bound * 16;
}

static const struct vk_acceleration_structure_build_ops probe_agx3b_build_ops = {
   .get_build_config = hk_agx3b_native_build_config,
   .get_as_size = probe_agx3b_as_size,
   .get_encode_scratch_size = probe_agx3b_encode_scratch_size,
   .get_update_scratch_size = probe_agx3b_update_scratch_size,
};

static void
check_agx3b_updateable_hploc_config(void)
{
   struct hk_device dev = {
      .vk.base.type = VK_OBJECT_TYPE_DEVICE,
      .vk.as_build_ops = &probe_agx3b_build_ops,
      .dev.chip = AGX_CHIP_G17P,
      .g17p_native_as = true,
      .accel_struct_args = {
         .subgroup_size = 32,
         .bvh_bounds_offset = 0x50,
         .morton_sort_workgroup_size = 512,
         .morton_sort_kvs_per_thread = 4,
         .morton_phase_dispatch = true,
         .hploc_shuffle_max_leaves = 4096,
         .hploc_short_search_tlas = true,
         .has_update = true,
      },
   };

   const VkBuildAccelerationStructureFlagsKHR upd =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR cmp =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_build =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_trace =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;

   static const struct {
      VkAccelerationStructureTypeKHR type;
      VkBuildAccelerationStructureModeKHR mode;
      VkBuildAccelerationStructureFlagsKHR flags;
      uint32_t leaves;
      enum vk_internal_build_type expect_type;
      bool expect_updateable;
   } cases[] = {
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 5, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | cmp | fast_trace, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd | fast_build, 64, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_UPDATE, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4, VK_INTERNAL_BUILD_TYPE_LBVH, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 64, VK_INTERNAL_BUILD_TYPE_HPLOC, false },

      /* The largest fused build, then every key format above it. */
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 256, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 257, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        fast_build, 4097, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        upd, 4097, VK_INTERNAL_BUILD_TYPE_HPLOC, true },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        0, 65535, VK_INTERNAL_BUILD_TYPE_HPLOC, false },
      { VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
        upd, 4097, VK_INTERNAL_BUILD_TYPE_UPDATE, true },
   };

   for (unsigned i = 0; i < ARRAY_SIZE(cases); ++i) {
      const VkAccelerationStructureGeometryKHR geom = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .geometryType = cases[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR
                            ? VK_GEOMETRY_TYPE_INSTANCES_KHR
                            : VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      };
      const VkAccelerationStructureBuildGeometryInfoKHR info = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = cases[i].type,
         .flags = cases[i].flags,
         .mode = cases[i].mode,
         .geometryCount = 1,
         .pGeometries = &geom,
      };
      VkAccelerationStructureBuildSizesInfoKHR sizes = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
      };
      memset(&agx3b_build_config_probe, 0, sizeof(agx3b_build_config_probe));
      vk_get_as_build_sizes(hk_device_to_handle(&dev),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &info, &cases[i].leaves, &sizes,
                            &dev.accel_struct_args);
      assert(agx3b_build_config_probe.internal_type == cases[i].expect_type);
      assert(agx3b_build_config_probe.updateable == cases[i].expect_updateable);
      /* The envelope refuses infinite bounds in builds and in updates. */
      assert(agx3b_build_config_probe.build_flags & VK_LEAF_BUILD_FLAGS &
             VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS);
      /* Top-level builds too large for the fused leaf and Morton pass sort by
       * 64-bit keys, with one Morton cell size for all axes. */
      const bool sorts_tlas =
         cases[i].type == VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR &&
         cases[i].expect_type == VK_INTERNAL_BUILD_TYPE_HPLOC &&
         cases[i].leaves > LEAF_MORTON_WORKGROUP_SIZE;
      assert(agx3b_build_config_probe.packed_u64_keys ==
             (sorts_tlas && cases[i].leaves <= VK_PACKED64_MAX_LEAVES));
      assert(agx3b_build_config_probe.u64_keys ==
             (sorts_tlas && cases[i].leaves > VK_PACKED64_MAX_LEAVES));
      assert(agx3b_build_config_probe.uniform_morton == sorts_tlas);
      assert(((agx3b_build_config_probe.build_flags &
               VK_BUILD_FLAG_UNIFORM_MORTON) != 0) == sorts_tlas);
      assert(agx3b_build_config_probe.hploc_merge_credit ==
             (cases[i].expect_type == VK_INTERNAL_BUILD_TYPE_HPLOC));
      assert(sizes.accelerationStructureSize > 0);
      /* 2048 keys per workgroup, then one pass for each doubling. */
      const uint32_t sort_workgroups = DIV_ROUND_UP(cases[i].leaves, 2048);
      assert(agx3b_sort_workgroups_probe == sort_workgroups);
      assert(1u << (agx3b_sort_passes_probe - 1) >= sort_workgroups);
      assert(sort_workgroups == 1 ? agx3b_sort_passes_probe == 1
                                  : 1u << (agx3b_sort_passes_probe - 2) < sort_workgroups);
   }
}

static void
check_m5_retained_arrivals(void)
{
   const uint32_t leaves[] = {1, 2, 3, 1024, 1025, 65536};
   for (unsigned i = 0; i < ARRAY_SIZE(leaves); ++i) {
      struct hk_agx3_as_layout layout;
      assert(hk_agx3_as_layout_init(leaves[i], &layout));
      const uint32_t nodes = layout.node_bound;
      const uint32_t counters = nodes - leaves[i];
      const uint32_t arrivals = HK_M5_PLAN_ARRIVALS(nodes);
      const uint32_t bytes = HK_M5_PLAN_BYTES(nodes, leaves[i]);

      assert(arrivals == HK_M5_PLAN_JOBS(nodes) +
                         nodes * sizeof(struct hk_agx3_leaf_job));
      assert(bytes == ALIGN_POT(arrivals + counters * sizeof(uint32_t), 8));
      /* SAVE_PLAN uses one invocation per node, including the padding word. */
      assert((bytes - arrivals) / sizeof(uint32_t) <= nodes);
   }
}

static void
check_m5_direct_refit_batches(void)
{
   static const struct {
      VkFormat format;
      uint32_t stride;
      uint32_t vertex_offset;
      uint32_t primitive_offset;
      bool transform;
   } cases[] = {
      {VK_FORMAT_R32G32B32_SFLOAT,       12, 0, 0, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    20, 0, 0, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT,    10, 2, 0, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    17, 0, 0, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT,     9, 0, 0, false},
      {VK_FORMAT_R16G16B16A16_SFLOAT,     8, 0, 1, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    16, 0, 0, true},
      {VK_FORMAT_R16G16B16A16_SNORM,      8, 0, 0, false},
      {VK_FORMAT_R32G32B32A32_SFLOAT,    16, 0, 0, false},
      {VK_FORMAT_UNDEFINED,              0, 0, 0, false},
   };
   enum { N = ARRAY_SIZE(cases) };
   VkAccelerationStructureGeometryKHR geoms[N];
   VkAccelerationStructureBuildGeometryInfoKHR infos[N];
   VkAccelerationStructureBuildRangeInfoKHR ranges[N];
   struct vk_acceleration_structure_build_state states[N];
   uint32_t order[N];
   uint32_t grouped[HK_M5_DIRECT_REFIT_MODE_COUNT][N];
   struct hk_m5_direct_refit_batch direct[HK_M5_DIRECT_REFIT_MODE_COUNT] = {0};
   struct vk_acceleration_structure handles[N + 1] = {0};

   for (unsigned i = 0; i < N; ++i) {
      handles[i].base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
      VkAccelerationStructureKHR handle = vk_acceleration_structure_to_handle(&handles[i]);
      geoms[i] = (VkAccelerationStructureGeometryKHR){
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .vertexFormat = cases[i].format,
            .vertexStride = cases[i].stride,
            .vertexData.deviceAddress = 0x1000 + cases[i].vertex_offset,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
            .transformData.deviceAddress = cases[i].transform ? 0x2000 : 0,
         },
      };
      ranges[i] = (VkAccelerationStructureBuildRangeInfoKHR){
         .primitiveCount = 1,
         .primitiveOffset = cases[i].primitive_offset,
         .firstVertex = 3,
      };
      infos[i] = (VkAccelerationStructureBuildGeometryInfoKHR){
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR,
         .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR,
         .srcAccelerationStructure = handle,
         .dstAccelerationStructure = handle,
         .geometryCount = 1,
         .pGeometries = &geoms[i],
      };
      states[i] = (struct vk_acceleration_structure_build_state){
         .build_info = &infos[i],
         .build_range_infos = &ranges[i],
         .leaf_node_count = 1,
         .config.internal_type = VK_INTERNAL_BUILD_TYPE_UPDATE,
         .config.updateable = true,
      };
      order[i] = i;
   }
   handles[N].base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
   infos[8].dstAccelerationStructure = vk_acceleration_structure_to_handle(&handles[N]);
   infos[9].type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
   geoms[9].geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;

   /* Empty geometries must not downgrade a pointer-array build. */
   const VkAccelerationStructureGeometryKHR *f16_geoms[] = {&geoms[7], &geoms[2]};
   const VkAccelerationStructureBuildRangeInfoKHR f16_ranges[] = {{0}, ranges[2]};
   infos[2].geometryCount = ARRAY_SIZE(f16_geoms);
   infos[2].pGeometries = NULL;
   infos[2].ppGeometries = f16_geoms;
   states[2].build_range_infos = f16_ranges;

   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode)
      direct[mode].order = grouped[mode];

   assert(hk_m5_partition_updates(states, order, N, direct) == 2);
   assert(order[0] == 8 && order[1] == 9);
   assert(direct[HK_M5_DIRECT_REFIT_F32].count == 2);
   assert(grouped[HK_M5_DIRECT_REFIT_F32][0] == 0);
   assert(grouped[HK_M5_DIRECT_REFIT_F32][1] == 1);
   assert(direct[HK_M5_DIRECT_REFIT_F16].count == 1);
   assert(grouped[HK_M5_DIRECT_REFIT_F16][0] == 2);
   assert(direct[HK_M5_DIRECT_REFIT_GENERIC].count == 5);
   for (unsigned i = 0; i < 5; ++i)
      assert(grouped[HK_M5_DIRECT_REFIT_GENERIC][i] == i + 3);

   /* Indirect triangle updates must bypass direct refit and stay in the
    * retained-plan batched fallback so leaf.h reads GPU indirect ranges. */
   states[0].indirect_addr = 0x4000;
   states[0].indirect_stride = sizeof(VkAccelerationStructureBuildRangeInfoKHR);
   for (unsigned i = 0; i < N; ++i)
      order[i] = i;
   for (unsigned mode = 0; mode < ARRAY_SIZE(direct); ++mode)
      direct[mode].count = 0;
   /* TLAS and BLAS envelopes now share one array, in input order. */
   order[8] = 9;
   order[9] = 8;
   assert(hk_m5_partition_updates(states, order, N, direct) == 3);
   assert(order[0] == 0 && order[1] == 9 && order[2] == 8);
   assert(direct[HK_M5_DIRECT_REFIT_F32].count == 1 &&
          grouped[HK_M5_DIRECT_REFIT_F32][0] == 1);
}

static void
check_m5_plan_opacity_hint(void)
{
   const VkGeometryFlagsKHR opaque = VK_GEOMETRY_OPAQUE_BIT_KHR;
   const VkGeometryFlagsKHR once =
      VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR;
   const struct {
      VkGeometryFlagsKHR flags[3];
      uint32_t count;
      bool homogeneous;
   } cases[] = {
      {{0}, 0, true},
      {{opaque}, 1, true},
      {{opaque, opaque, opaque}, 3, true},
      {{0, once, 0}, 3, true},
      {{opaque, opaque | once, opaque}, 3, true},
      {{opaque, opaque, 0}, 3, false},
      {{0, opaque, 0}, 3, false},
      {{opaque, once}, 2, false},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(cases); i++) {
      VkAccelerationStructureGeometryKHR geometries[3] = {0};
      const VkAccelerationStructureGeometryKHR *pointers[3];
      for (unsigned g = 0; g < 3; g++) {
         geometries[g].flags = cases[i].flags[g];
         pointers[g] = &geometries[g];
      }
      VkAccelerationStructureBuildGeometryInfoKHR info = {
         .geometryCount = cases[i].count,
         .pGeometries = geometries,
      };
      assert(hk_m5_plan_homogeneous_opacity(&info) == cases[i].homogeneous);
      info.pGeometries = NULL;
      info.ppGeometries = pointers;
      assert(hk_m5_plan_homogeneous_opacity(&info) == cases[i].homogeneous);
   }
}

static void
check_m5_plan_schedule(void)
{
   const VkBuildAccelerationStructureFlagsKHR upd =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR compact =
      VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_trace =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
   const VkBuildAccelerationStructureFlagsKHR fast_build =
      VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;

   /* Fused plans always use 1 phase. Multi-phase plans use 5 fixed direct
    * phases for fixed 3-level binary collapse, or 6 fixed direct phases
    * (with COLLAPSE between LINK and CLASSIFY) for bottom-up SAH collapse. */
   const struct hk_m5_plan_schedule f_bin = hk_m5_schedule_plan(true, false);
   const struct hk_m5_plan_schedule f_area = hk_m5_schedule_plan(true, true);
   assert(f_bin.count == 1 && f_bin.phase[0] == HK_M5_PLAN_INIT);
   assert(f_area.count == 1 && f_area.phase[0] == HK_M5_PLAN_INIT);

   const struct hk_m5_plan_schedule m_bin = hk_m5_schedule_plan(false, false);
   assert(m_bin.count == 5 &&
          m_bin.phase[0] == HK_M5_PLAN_INIT &&
          m_bin.phase[1] == HK_M5_PLAN_LINK &&
          m_bin.phase[2] == HK_M5_PLAN_CLASSIFY &&
          m_bin.phase[3] == HK_M5_PLAN_EMIT &&
          m_bin.phase[4] == HK_M5_PLAN_FINISH);

   const struct hk_m5_plan_schedule m_area = hk_m5_schedule_plan(false, true);
   assert(m_area.count == 6 &&
          m_area.phase[0] == HK_M5_PLAN_INIT &&
          m_area.phase[1] == HK_M5_PLAN_LINK &&
          m_area.phase[2] == HK_M5_PLAN_COLLAPSE &&
          m_area.phase[3] == HK_M5_PLAN_CLASSIFY &&
          m_area.phase[4] == HK_M5_PLAN_EMIT &&
          m_area.phase[5] == HK_M5_PLAN_FINISH);

   /* Every build of up to 384 leaves is planned in one dispatch, every other one
    * in fixed phases. */
   const uint32_t leaves[] = {
      1, 16, 64, 256, 384, 385, 2000, 4096, 4097, 10000, 36000, 65536, 1048576
   };
   for (unsigned i = 0; i < ARRAY_SIZE(leaves); ++i) {
      struct hk_agx3_as_layout layout;
      assert(hk_agx3_as_layout_init(leaves[i], &layout));
      assert(hk_m5_plan_is_fused(layout.node_bound, HK_AGX3_PLAN_FUSED_MAX_NODES) ==
             (leaves[i] <= 384));
   }

   /* Plans are by area unless PREFER_FAST_BUILD is set, at both levels:
    * updatable structures without PREFER_FAST_BUILD still benefit from area
    * planning, while fast builds collapse whole binary levels so per-frame
    * rebuilds do not pay the extra planner cost.
    *
    * Static bottom levels pair triangles. A fast build does not spend the time
    * on it, and with updates two triangles need not keep a common edge. */
   const uint32_t all_types[] = {
      VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      VK_GEOMETRY_TYPE_AABBS_KHR,
      VK_GEOMETRY_TYPE_INSTANCES_KHR,
   };
   const struct {
      VkBuildAccelerationStructureFlagsKHR flags;
      bool by_area, pairs;
   } policies[] = {
      {0, true, true},
      {fast_trace, true, true},
      {compact, true, true},
      {fast_trace | compact, true, true},
      {upd, true, false},
      {upd | fast_trace, true, false},
      {upd | compact, true, false},
      {fast_build, false, false},
      {fast_build | compact, false, false},
      {upd | fast_build, false, false},
   };
   for (unsigned t = 0; t < ARRAY_SIZE(all_types); ++t) {
      const bool triangles = all_types[t] == VK_GEOMETRY_TYPE_TRIANGLES_KHR;
      for (unsigned f = 0; f < ARRAY_SIZE(policies); ++f) {
         assert(HK_AGX3_PLAN_BY_AREA(policies[f].flags) == policies[f].by_area);
         assert(hk_m5_plan_use_pairs(all_types[t], policies[f].flags) ==
                (triangles && policies[f].pairs));
      }
   }

   /* AGX3B keeps its separate TLAS area-plan policy. */
   for (unsigned t = 0; t < ARRAY_SIZE(all_types); ++t) {
      const bool tlas = all_types[t] == VK_GEOMETRY_TYPE_INSTANCES_KHR;
      const VkBuildAccelerationStructureFlagsKHR all_flags[] = {
         0, fast_trace, fast_build, compact, upd, upd | fast_build, upd | fast_trace
      };
      for (unsigned f = 0; f < ARRAY_SIZE(all_flags); ++f) {
         assert(HK_AGX3B_PLAN_BY_AREA(all_flags[f], all_types[t]) ==
                (tlas || !(all_flags[f] & fast_build)));
      }
   }
}

static void
m5_shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));
   const uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   *size = comp_size * glsl_get_vector_elements(type);
   *align = comp_size;
}

static bool
m5_lower_root_agx(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   (void)data;
   if (intr->intrinsic != nir_intrinsic_load_root_agx)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def, nir_load_preamble(b, 1, 64, .base = 0));
   return true;
}

struct compiled {
   unsigned threads;
   unsigned scratch_size;
   unsigned spill_ops;
   uint32_t hash;
};

/* Compile a build shader offline. */
static struct compiled
compile_spirv(enum agx_chip chip, const char *name, const uint32_t *code,
                 size_t size_B, struct nir_spirv_specialization *spec)
{
   const struct spirv_capabilities caps = {
      .Shader = true,
      .Int8 = true,
      .Int16 = true,
      .Int64 = true,
      .Float16 = true,
      .StorageBuffer8BitAccess = true,
      .StorageBuffer16BitAccess = true,
      .PhysicalStorageBufferAddresses = true,
      .VulkanMemoryModel = true,
      .VulkanMemoryModelDeviceScope = true,
      .GroupNonUniform = true,
      .GroupNonUniformVote = true,
      .GroupNonUniformArithmetic = true,
      .GroupNonUniformBallot = true,
      .GroupNonUniformShuffle = true,
      .GroupNonUniformShuffleRelative = true,
      .GroupNonUniformClustered = true,
      .WorkgroupMemoryExplicitLayoutKHR = true,
      .SignedZeroInfNanPreserve = true,
   };

   struct hk_instance instance = {0};
   struct hk_physical_device pdev = {0};
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.vk.instance = &instance.vk;
   pdev.dev.chip = chip;
   const struct vk_pipeline_robustness_state rs = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
   };
   struct spirv_to_nir_options spv_opts =
      hk_get_spirv_options(&pdev.vk, MESA_SHADER_COMPUTE, &rs);
   spv_opts.environment = NIR_SPIRV_VULKAN;
   spv_opts.capabilities = &caps;
   spv_opts.push_const_addr_format = nir_address_format_32bit_offset;
   spv_opts.skip_os_break_in_debug_build = true;
   const nir_shader_compiler_options *nir_opts =
      hk_get_nir_options(&pdev.vk, MESA_SHADER_COMPUTE, &rs);

   nir_shader *nir = spirv_to_nir(code, size_B / 4, spec,
                                  MESA_SHADER_COMPUTE, "main",
                                  &spv_opts, nir_opts);
   assert(nir != NULL);
   nir->info.internal = true;
   nir_lower_variable_initializers(nir, nir_var_function_temp);
   nir_lower_returns(nir);
   nir_inline_functions(nir);
   nir_opt_copy_prop(nir);
   nir_opt_constant_folding(nir);
   nir_opt_deref(nir);
   nir_remove_non_entrypoints(nir);
   nir_lower_variable_initializers(nir, ~nir_var_function_temp);
   hk_preprocess_nir_internal(&pdev.vk, nir);
   /* AGX lowers NumSubgroups in terms of the workgroup size. Resolve it
    * before descriptor lowering, as hk_preprocess_nir() does. */
   const nir_lower_compute_system_values_options csv_opts = {
      .has_base_workgroup_id = true,
   };
   nir_lower_compute_system_values(nir, &csv_opts);
   nir_lower_explicit_io(nir, nir_var_mem_push_const,
                         nir_address_format_32bit_offset);
   nir_lower_explicit_io(nir, nir_var_mem_global,
                         nir_address_format_64bit_global);
   nir_lower_vars_to_explicit_types(nir, nir_var_mem_shared,
                                    m5_shared_var_info);
   nir_lower_explicit_io(nir, nir_var_mem_shared,
                         nir_address_format_32bit_offset);
   hk_nir_lower_descriptors(nir, &rs, 0, NULL, false, false, 0, false,
                            false, false, false, false, false, false);
   nir_shader_intrinsics_pass(nir, m5_lower_root_agx,
                              nir_metadata_control_flow, NULL);
   nir->info.io_lowered = true;
   if (agx_chip_native_agx3(chip))
      agx_preprocess_nir_native(nir, chip);
   else if (agx_chip_g17_m5(chip) || agx_chip_is_agx3d(chip))
      agx_preprocess_nir_m5_chip(nir, chip);
   else
      agx_preprocess_nir_for_encoding(nir, agx_chip_isa_encoding(chip));

   struct agx_shader_key key = {
      .reserved_preamble = 4,
      .has_scratch = true,
      .max_scratch_B = 1u << 16,
      .promote_constants = true,
      .promote_textures = true,
      .agx3_native_cprog = agx_chip_native_agx3(chip) || agx_chip_g17_m5(chip),
      .no_preamble = chip == AGX_CHIP_G18G,
   };
   agx_device_key_set_target(&key.dev, chip);
   key.dev.soft_fault = chip != AGX_CHIP_G16G;
   key.dev.needs_g13x_coherency = U_TRISTATE_NO;

   struct agx_shader_part part = {0};
   const bool ok = agx_compile_shader_nir(nir, &key, &part);
   assert(ok && part.binary != NULL && part.info.binary_size > 0);
   const struct agx_occupancy occ =
      agx_occupancy_for_register_count(part.info.nr_gprs);
   printf("  %s %-20s: gprs=%3u threads=%4u scratch=%uB spills=%u shared=%uB bin=%uB\n",
          chip == AGX_CHIP_G17S   ? "G17S (AGX3C)"
          : chip == AGX_CHIP_G18G ? "G18G (AGX3D)"
          : chip == AGX_CHIP_G17P ? "G17P (AGX3B)"
          : chip == AGX_CHIP_G15S ? "G15S (AGX3B)"
          : chip == AGX_CHIP_G16G ? "G16G (AGX3B)"
                                  : "G13G (AGX2)",
          name,
          part.info.nr_gprs, occ.max_threads, part.info.scratch_size,
          part.info.ra_spill_ops, nir->info.shared_size,
          part.info.binary_size);
   const struct compiled compiled = {
      .threads = occ.max_threads,
      .scratch_size = part.info.scratch_size,
      .spill_ops = part.info.ra_spill_ops,
      .hash = _mesa_hash_data(part.binary, part.info.binary_size),
   };
   free(part.binary);
   ralloc_free(nir);
   return compiled;
}

static void
check_m5_plan_spirv_and_compile(void)
{
   const struct {
      const char *name;
      bool fused;
      bool pairs;
      bool area_or_collapse;
      unsigned expected_local_x;
      unsigned min_threads;
   } variants[] = {
      {"plan",             false, false, false, 64u,                         1024u},
      {"plan_pairs",       false, true,  false, 64u,                         1024u},
      {"plan_collapse",    false, false, true,  64u,                          512u},
      {"plan_fused",       true,  false, false, HK_AGX3_PLAN_FUSED_GROUP_SIZE, 1024u},
      {"plan_fused_area",  true,  false, true,  HK_AGX3_PLAN_FUSED_GROUP_SIZE,  512u},
      {"plan_fused_pairs", true,  true,  true,  HK_AGX3_PLAN_FUSED_GROUP_SIZE,  512u},
   };

   const uint32_t *codes[ARRAY_SIZE(variants)];
   size_t sizes[ARRAY_SIZE(variants)];
   for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i) {
      codes[i] = hk_m5_agx3_plan_spirv(variants[i].fused, variants[i].pairs,
                                       variants[i].area_or_collapse, &sizes[i]);
      assert(codes[i] && sizes[i] > 0);
      assert(spirv_local_size_x(codes[i], sizes[i]) ==
             variants[i].expected_local_x);
      for (unsigned j = 0; j < i; ++j)
         assert(codes[i] != codes[j]);
   }

   const enum agx_chip chips[] = { AGX_CHIP_G17S, AGX_CHIP_G18G };
   glsl_type_singleton_init_or_ref();

   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      for (unsigned i = 0; i < ARRAY_SIZE(variants); ++i) {
         const struct compiled compiled = compile_spirv(
            chips[c], variants[i].name, codes[i], sizes[i], NULL);
         assert(compiled.scratch_size == 0 && compiled.spill_ops == 0);
         assert(compiled.threads >= variants[i].min_threads);
      }
   }
   glsl_type_singleton_decref();
}

static void
check_packed_morton_compile(void)
{
   static const uint32_t spv[] = {
#include "vulkan/runtime/bvh/morton_sort_packed64.spv.h"
   };
   const uint32_t constants[][2] = {
      {SUBGROUP_SIZE_ID, 32},
      {BVH_BOUNDS_OFFSET_ID, 0x50},
      {BUILD_FLAGS_ID, VK_BUILD_FLAG_PACKED_64BIT_KEYS | VK_BUILD_FLAG_UNIFORM_MORTON},
      {ROOT_FLAGS_OFFSET_ID, 0},
      {MORTON_SORT_WORKGROUP_SIZE_ID, 512},
      {MORTON_SORT_KVS_PER_THREAD_ID, 4},
      {MORTON_PHASE_DISPATCH_ID, true},
   };
   struct nir_spirv_specialization *spec =
      vtn_alloc_specialization(ARRAY_SIZE(constants));
   assert(spec);
   for (unsigned k = 0; k < ARRAY_SIZE(constants); ++k) {
      const bool added = vtn_add_specialization_entry(
         spec, k, constants[k][0], sizeof(uint32_t), &constants[k][1], false);
      assert(added);
   }
   glsl_type_singleton_init_or_ref();
   const struct compiled sort = compile_spirv(
      AGX_CHIP_G15S, "packed Morton", spv, sizeof(spv), spec);
   assert(sort.scratch_size == 0 && sort.spill_ops == 0);
   assert(sort.threads == 1024);
   glsl_type_singleton_decref();
   vtn_free_specialization(spec);
}

/* The merge credit keeps the occupancy of the H-PLOC shaders, and adds no
 * spills, on the chips of every builder. */
static void
check_merge_credit_compile(void)
{
   const struct {
      const char *name;
      const uint32_t *code;
      size_t size_B;
      uint32_t flags;
   } shaders[] = {
      {"hploc", hploc_spv, sizeof(hploc_spv), 0},
      {"hploc_shuffle", hploc_shuffle_spv, sizeof(hploc_shuffle_spv), 0},
      {"hploc_shuffle_tlas", hploc_shuffle_spv, sizeof(hploc_shuffle_spv),
       VK_PACKED_64BIT_BUILD_FLAGS},
      {"hploc_short_tlas", hploc_short_spv, sizeof(hploc_short_spv),
       VK_PACKED_64BIT_BUILD_FLAGS},
   };
   const enum agx_chip chips[] = {
      AGX_CHIP_G17S, AGX_CHIP_G18G, AGX_CHIP_G17P, AGX_CHIP_G16G, AGX_CHIP_G13G,
   };

   glsl_type_singleton_init_or_ref();
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const bool m5 = chips[c] == AGX_CHIP_G17S || chips[c] == AGX_CHIP_G18G;
      for (unsigned i = 0; i < ARRAY_SIZE(shaders); ++i) {
         struct compiled compiled[2];
         for (unsigned on = 0; on < 2; ++on) {
            /* As in dev->accel_struct_args. */
            const uint32_t constants[][2] = {
               {SUBGROUP_SIZE_ID, 32},
               {BVH_BOUNDS_OFFSET_ID, 0x50},
               {BUILD_FLAGS_ID,
                shaders[i].flags | (on ? VK_BUILD_FLAG_HPLOC_MERGE_CREDIT : 0)},
               {ROOT_FLAGS_OFFSET_ID, 0},
               {MORTON_SORT_WORKGROUP_SIZE_ID, 512},
               {MORTON_SORT_KVS_PER_THREAD_ID, m5 ? 4 : 2},
               {MORTON_PHASE_DISPATCH_ID, true},
            };
            struct nir_spirv_specialization *spec =
               vtn_alloc_specialization(ARRAY_SIZE(constants));
            assert(spec);
            for (unsigned k = 0; k < ARRAY_SIZE(constants); ++k) {
               const bool added = vtn_add_specialization_entry(
                  spec, k, constants[k][0], sizeof(uint32_t),
                  &constants[k][1], false);
               assert(added);
            }
            char name[32];
            snprintf(name, sizeof(name), "%s%s", shaders[i].name,
                     on ? "+credit" : "");
            compiled[on] = compile_spirv(chips[c], name, shaders[i].code,
                                         shaders[i].size_B, spec);
            vtn_free_specialization(spec);
         }
         /* The flag has to reach the shader. */
         assert(compiled[1].hash != compiled[0].hash);
         assert(compiled[1].threads >= compiled[0].threads);
         assert(compiled[1].scratch_size <= compiled[0].scratch_size);
         assert(compiled[1].spill_ops <= compiled[0].spill_ops);
         assert(!m5 || (compiled[1].scratch_size == 0 && compiled[1].spill_ops == 0));
      }
   }
   glsl_type_singleton_decref();
}

static void
check_m5_static_envelopes(void)
{
   /* Two full push blocks and a tail, with adjacent half-open intervals. */
   enum { N = 2 * HK_M5_STATIC_ENVELOPES + 1 };
   struct vk_acceleration_structure dst[N] = {0};
   VkAccelerationStructureBuildGeometryInfoKHR infos[N];
   struct vk_acceleration_structure_build_state states[N];
   VkAccelerationStructureGeometryKHR geom = {
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
   };
   const VkAccelerationStructureGeometryKHR *ptrs[] = {&geom, &geom};
   VkAccelerationStructureBuildRangeInfoKHR ranges[] = {
      {.primitiveCount = 1}, {.primitiveCount = 2},
   };
   for (unsigned i = 0; i < N; ++i) {
      dst[i].base.type = VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR;
      dst[i].addr = 0x10000 + i * 8192;
      dst[i].size = 4096;
      infos[i] = (VkAccelerationStructureBuildGeometryInfoKHR){
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         .dstAccelerationStructure = vk_acceleration_structure_to_handle(&dst[i]),
         .geometryCount = 2, .ppGeometries = ptrs,
         .scratchData.deviceAddress = dst[i].addr + 4096,
      };
      states[i] = (struct vk_acceleration_structure_build_state){
         .build_info = &infos[i], .build_range_infos = ranges,
         .leaf_node_count = 3, .internal_node_count = 2,
         .scratch = {.size = 4096, .ir_offset = 1024,
                     .internal_node_offset = 1024 + 3 * sizeof(struct vk_ir_triangle_node)},
      };
   }
   assert(!hk_m5_can_batch_static_envelopes(states, 0));
   assert(!hk_m5_can_batch_static_envelopes(states, 1));
   assert(hk_m5_can_batch_static_envelopes(states, 2));
   assert(hk_m5_can_batch_static_envelopes(states, HK_M5_STATIC_ENVELOPES));
   assert(hk_m5_can_batch_static_envelopes(states, N));

   VkAccelerationStructureBuildGeometryInfoKHR *last = &infos[N - 1];
   const VkAccelerationStructureBuildGeometryInfoKHR saved = *last;
   last->flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   last->flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   last->flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
   assert(hk_m5_can_batch_static_envelopes(states, N));
   last->mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   *last = saved;
   states[0].indirect_addr = 0x1000;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   states[0].indirect_addr = 0;
   geom.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   geom.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
   ranges[1].primitiveCount = 0;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   ranges[1].primitiveCount = 2;

   last->scratchData.deviceAddress++;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   last->scratchData.deviceAddress = (UINT64_C(1) << 48) - 128;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   last->scratchData.deviceAddress = infos[0].scratchData.deviceAddress + 128;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   last->scratchData.deviceAddress = dst[0].addr;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
   *last = saved;
   /* Pre-split static BLAS: orig_leaf_node_count matches sum(primitiveCount),
    * while leaf_node_count and scratch offsets cover the expanded capacity. */
   struct vk_acceleration_structure_build_state saved_state0 = states[0];
   states[0].config.triangle_presplit = true;
   states[0].orig_leaf_node_count = 3;
   states[0].leaf_node_count = 4;
   states[0].internal_node_count = 3;
   states[0].scratch.internal_node_offset =
      1024 + 4 * sizeof(struct vk_ir_triangle_node);
   assert(hk_m5_can_batch_static_envelopes(states, N));
   states[0] = saved_state0;
   dst[N - 1].addr = dst[0].addr;
   assert(!hk_m5_can_batch_static_envelopes(states, N));
}

/* Calls that update structures on both sides of the fused size, batched as
 * hk_cmd_refit_agx3() batches them. Whatever large updates a call has, its
 * small ones launch as they would without: several of them from an exact grid.
 * The large ones always encode beside prepare, with a job per triangle. */
static void
check_mixed_direct_refits(void)
{
   static const struct {
      uint32_t large_count, large, small_count, small;
   } calls[] = {
      {1, 9000, 32, 6000}, {1, 9000, 32, 2000}, {1, 60000, 32, 2000},
      {3, 8193, 2, 8192},  {1, 9000, 1, 6000},  {0, 0, 32, 6000},
      {1, 9000, 0, 0},     {4, 1u << 18, 0, 0}, {0, 0, 1, 4},
      {0, 0, 1, 5},        {0, 0, 2, 4},
   };
   for (unsigned m = 0; m < HK_AGX3_DIRECT_REFIT_MODE_COUNT; ++m) {
      for (unsigned c = 0; c < ARRAY_SIZE(calls); ++c) {
         const uint32_t updates = calls[c].large_count + calls[c].small_count;
         uint32_t count = 0;
         uint64_t groups = 0;
         uint32_t prepares = 0;
         for (uint32_t i = 0; i < updates; ++i) {
            const uint32_t leaves =
               i < calls[c].small_count ? calls[c].small : calls[c].large;
            assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 1, leaves, leaves));
            count++;
            groups += hk_agx3_refit_direct_leaf_invocations(leaves) /
                      HK_AGX3_GEN1_NODE_GROUP_LANES;
            prepares += hk_agx3_refit_needs_prepare(true, leaves);
         }
         /* Single-dispatch bottom-up direct refit handles every BLAS size
          * without prepare, and sizes every multi-BLAS or multi-workgroup
          * launch exactly via the GPU grid pass. */
         assert(count == updates && prepares == 0);
         const bool grid = hk_agx3_refit_uses_direct_grid(count, groups);
         assert(grid == (count > 1 || groups > 1));
      }
   }
}

static void
check_triangle_presplit_config(void)
{
   /* Extra leaf budget boundaries and monotonicity across the 8M cap. */
   assert(vk_presplit_extra_leaf_count(0) == 0);
   assert(vk_presplit_extra_leaf_count(1) == 0);
   assert(vk_presplit_extra_leaf_count(VK_PRESPLIT_MIN_LEAVES - 1) == 0);
   assert(vk_presplit_extra_leaf_count(VK_PRESPLIT_MIN_LEAVES) == 16);
   assert(vk_presplit_extra_leaf_count(65) == 16);
   assert(vk_presplit_extra_leaf_count(1000) == 250);
   assert(vk_presplit_extra_leaf_count(6400000) == 1600000);
   assert(vk_presplit_extra_leaf_count(6400001) == 1599999);
   assert(vk_presplit_extra_leaf_count(7000000) == 1000000);
   assert(vk_presplit_extra_leaf_count(7999999) == 1);
   assert(vk_presplit_extra_leaf_count(VK_PRESPLIT_MAX_TOTAL_LEAVES) == 0);
   assert(vk_presplit_extra_leaf_count(10000000) == 0);
   assert(vk_presplit_extra_leaf_count(UINT32_MAX) == 0);

   static const uint32_t mono_pts[] = {
      0, 1, 63, 64, 65, 68, 100, 1000, 65536,
      6399998, 6399999, 6400000, 6400001, 6400002,
      7000000, 7999998, 7999999, 8000000, 8000001, 10000000,
   };
   uint64_t prev_total = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(mono_pts); ++i) {
      const uint64_t total =
         (uint64_t)mono_pts[i] + vk_presplit_extra_leaf_count(mono_pts[i]);
      assert(total >= prev_total);
      prev_total = total;
   }

   /* Geometry & build-flag gating. */
   const VkAccelerationStructureGeometryKHR opaque_tri = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
   };
   const VkAccelerationStructureGeometryKHR nonopaque_tri = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = 0,
   };
   const VkAccelerationStructureGeometryKHR nonopaque_nodup = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR,
   };
   const VkAccelerationStructureGeometryKHR opaque_nodup = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR |
               VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR,
   };
   const VkAccelerationStructureGeometryKHR aabb_opaque = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
   };
   const VkAccelerationStructureGeometryKHR inst_opaque = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
   };
   const VkAccelerationStructureGeometryKHR mixed_ok[2] = {
      nonopaque_nodup, opaque_tri,
   };
   const VkAccelerationStructureGeometryKHR *mixed_ok_ptrs[2] = {
      &nonopaque_nodup, &opaque_tri,
   };
   const VkAccelerationStructureGeometryKHR mixed_bad[2] = {
      nonopaque_tri, opaque_nodup,
   };

   VkAccelerationStructureBuildGeometryInfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
      .flags = 0,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = 1,
      .pGeometries = &opaque_tri,
   };
   assert(vk_as_can_presplit_triangles(&info, 64));
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(!vk_as_can_presplit_triangles(&info, 63));
   assert(!vk_as_can_presplit_triangles(&info, VK_PRESPLIT_MAX_TOTAL_LEAVES));

   /* Mode-independent (vkGetAccelerationStructureBuildSizesKHR ignores mode). */
   info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   info.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;

   /* Allowed flags vs disallowed flags. */
   info.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR |
                VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   info.flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
   assert(!vk_as_can_presplit_triangles(&info, 1000));
   info.flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
   assert(!vk_as_can_presplit_triangles(&info, 1000));
   info.flags = 0;

   /* Size reservation is invariant to per-geometry flags (GetBuildSizes vs
    * CmdBuild may differ on geom->flags), while vk_as_should_run_presplit()
    * gates runtime execution on OPAQUE and !NO_DUPLICATE_ANY_HIT. */
   info.pGeometries = &opaque_tri;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(vk_as_should_run_presplit(&info));
   info.pGeometries = &nonopaque_tri;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(!vk_as_should_run_presplit(&info));
   info.pGeometries = &opaque_nodup;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(!vk_as_should_run_presplit(&info));
   info.geometryCount = 2;
   info.pGeometries = mixed_ok;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(vk_as_should_run_presplit(&info));
   info.pGeometries = NULL;
   info.ppGeometries = mixed_ok_ptrs;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(vk_as_should_run_presplit(&info));
   info.ppGeometries = NULL;
   info.pGeometries = mixed_bad;
   assert(vk_as_can_presplit_triangles(&info, 1000));
   assert(!vk_as_should_run_presplit(&info));
   info.geometryCount = 1;
   info.pGeometries = &aabb_opaque;
   assert(!vk_as_can_presplit_triangles(&info, 1000));
   assert(!vk_as_should_run_presplit(&info));
   info.type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
   info.pGeometries = &inst_opaque;
   assert(!vk_as_can_presplit_triangles(&info, 1000));
   info.type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
   info.geometryCount = 0;
   info.pGeometries = NULL;
   assert(!vk_as_can_presplit_triangles(&info, 1000));
   assert(!vk_as_should_run_presplit(&info));

   /* Probe both M5 and AGX3B build-size paths for static opaque triangle BLASes. */
   struct hk_device m5_dev = {
      .vk.base.type = VK_OBJECT_TYPE_DEVICE,
      .vk.as_build_ops = &probe_m5_build_ops,
      .dev.chip = AGX_CHIP_G17S,
      .m5_native_as = true,
      .accel_struct_args = {
         .subgroup_size = 32,
         .bvh_bounds_offset = 0x50,
         .morton_sort_workgroup_size = 512,
         .morton_sort_kvs_per_thread = 4,
         .morton_phase_dispatch = true,
         .hploc_shuffle_max_leaves = 4096,
         .has_update = true,
      },
   };
   struct hk_device gen1_dev = {
      .vk.base.type = VK_OBJECT_TYPE_DEVICE,
      .vk.as_build_ops = &probe_agx3b_build_ops,
      .dev.chip = AGX_CHIP_G17P,
      .g17p_native_as = true,
      .accel_struct_args = {
         .subgroup_size = 32,
         .bvh_bounds_offset = 0x50,
         .morton_sort_workgroup_size = 512,
         .morton_sort_kvs_per_thread = 4,
         .morton_phase_dispatch = true,
         .hploc_shuffle_max_leaves = 4096,
         .has_update = true,
      },
   };

   struct hk_device *devs[2] = { &m5_dev, &gen1_dev };
   struct vk_build_config *probes[2] = {
      &m5_build_config_probe, &agx3b_build_config_probe,
   };
   for (unsigned d = 0; d < 2; ++d) {
      const uint32_t prims = 1000;
      const VkAccelerationStructureBuildGeometryInfoKHR op_build = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
         .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
         .flags = VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
         .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
         .geometryCount = 1,
         .pGeometries = &opaque_tri,
      };
      VkAccelerationStructureBuildGeometryInfoKHR op_upd = op_build;
      op_upd.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
      VkAccelerationStructureBuildGeometryInfoKHR nonop = op_build;
      nonop.pGeometries = &nonopaque_tri;
      VkAccelerationStructureBuildGeometryInfoKHR fast_build = op_build;
      fast_build.flags |= VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
      VkAccelerationStructureBuildGeometryInfoKHR allow_upd = op_build;
      allow_upd.flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;

      VkAccelerationStructureBuildSizesInfoKHR s_op = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
      };
      VkAccelerationStructureBuildSizesInfoKHR s_op_upd = s_op, s_nonop = s_op,
         s_fast = s_op, s_allow_upd = s_op;

      memset(probes[d], 0, sizeof(*probes[d]));
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &op_build, &prims, &s_op,
                            &devs[d]->accel_struct_args);
      assert(probes[d]->triangle_presplit);
      assert(probes[d]->internal_type == VK_INTERNAL_BUILD_TYPE_HPLOC);

      memset(probes[d], 0, sizeof(*probes[d]));
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &op_upd, &prims, &s_op_upd,
                            &devs[d]->accel_struct_args);
      assert(probes[d]->triangle_presplit);
      assert(s_op.accelerationStructureSize == s_op_upd.accelerationStructureSize);
      assert(s_op.buildScratchSize == s_op_upd.buildScratchSize);

      /* Build sizes stay identical if geom->flags changes between GetBuildSizes
       * and CmdBuild. */
      memset(probes[d], 0, sizeof(*probes[d]));
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &nonop, &prims, &s_nonop,
                            &devs[d]->accel_struct_args);
      assert(probes[d]->triangle_presplit);
      assert(s_op.accelerationStructureSize == s_nonop.accelerationStructureSize);
      assert(s_op.buildScratchSize == s_nonop.buildScratchSize);

      memset(probes[d], 0, sizeof(*probes[d]));
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &fast_build, &prims, &s_fast,
                            &devs[d]->accel_struct_args);
      assert(!probes[d]->triangle_presplit);
      assert(s_op.accelerationStructureSize > s_fast.accelerationStructureSize);
      assert(s_op.buildScratchSize > s_fast.buildScratchSize);

      memset(probes[d], 0, sizeof(*probes[d]));
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &allow_upd, &prims, &s_allow_upd,
                            &devs[d]->accel_struct_args);
      assert(!probes[d]->triangle_presplit);

      /* Monotonicity of reported sizes across the 8M pre-split cap. */
      const uint32_t p_lo = 6400000, p_mid = 7000000, p_hi = 8000000;
      VkAccelerationStructureBuildSizesInfoKHR s_lo = {
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
      };
      VkAccelerationStructureBuildSizesInfoKHR s_mid = s_lo, s_hi = s_lo;
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &op_build, &p_lo, &s_lo,
                            &devs[d]->accel_struct_args);
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &op_build, &p_mid, &s_mid,
                            &devs[d]->accel_struct_args);
      vk_get_as_build_sizes(hk_device_to_handle(devs[d]),
                            VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                            &op_build, &p_hi, &s_hi,
                            &devs[d]->accel_struct_args);
      assert(s_lo.accelerationStructureSize <= s_mid.accelerationStructureSize);
      assert(s_mid.accelerationStructureSize <= s_hi.accelerationStructureSize);
      assert(s_lo.buildScratchSize <= s_mid.buildScratchSize);
      assert(s_mid.buildScratchSize <= s_hi.buildScratchSize);
   }

   /* Compile both pre-split SPIR-V shaders and the updated triangle leaf
    * encoders to real AGX machine code across AGX3B/AGX3C/AGX3D. */
   const enum agx_chip chips[] = { AGX_CHIP_G17P, AGX_CHIP_G17S, AGX_CHIP_G18G };
   const uint32_t constants[][2] = {
      {SUBGROUP_SIZE_ID, 32},
      {BVH_BOUNDS_OFFSET_ID, 0x50},
      {BUILD_FLAGS_ID, 0},
      {ROOT_FLAGS_OFFSET_ID, 0},
   };
   struct nir_spirv_specialization *spec =
      vtn_alloc_specialization(ARRAY_SIZE(constants));
   assert(spec);
   for (unsigned k = 0; k < ARRAY_SIZE(constants); ++k) {
      const bool added = vtn_add_specialization_entry(
         spec, k, constants[k][0], sizeof(uint32_t), &constants[k][1], false);
      assert(added);
   }
   glsl_type_singleton_init_or_ref();
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const struct compiled analyze = compile_spirv(
         chips[c], "presplit_analyze", presplit_analyze_spv,
         sizeof(presplit_analyze_spv), spec);
      assert(analyze.scratch_size == 0 && analyze.spill_ops == 0);
      assert(analyze.threads >= 1024u);

      const struct compiled split = compile_spirv(
         chips[c], "presplit_triangles", presplit_triangles_spv,
         sizeof(presplit_triangles_spv), spec);
      assert(split.hash != 0);

      size_t enc_B = 0;
      const uint32_t *enc = hk_agx3_node_encoder_spirv(chips[c], &enc_B);
      const struct compiled leaf_enc = compile_spirv(
         chips[c], "leaf_encoder", enc, enc_B, NULL);
      assert(leaf_enc.scratch_size == 0 && leaf_enc.spill_ops == 0);
   }
   vtn_free_specialization(spec);
   glsl_type_singleton_decref();
}

/* Minimal CPU NIR interpreter for executing presplit_triangles_spv directly on
 * real triangle inputs to verify AABB coverage invariants. */
struct presplit_interp {
   nir_const_value (*vals)[NIR_MAX_VEC_COMPONENTS];
   const void *push_consts;
   size_t push_consts_size;
   uint8_t *scratch;
   uint32_t scratch_size;
   uint32_t global_id[3];
   const nir_block *prev;
   nir_jump_type jump;
   bool jumping;
};

static nir_const_value *
ps_val(struct presplit_interp *s, nir_src src)
{
   return s->vals[src.ssa->index];
}

static uint64_t
ps_uint(struct presplit_interp *s, nir_src src)
{
   return nir_const_value_as_uint(ps_val(s, src)[0], src.ssa->bit_size);
}

static void
ps_move(void *mem, nir_const_value *v, unsigned bit_size, unsigned mask,
        bool store)
{
   u_foreach_bit(c, mask) {
      void *at = (uint8_t *)mem + c * (bit_size / 8);
      if (store)
         memcpy(at, &v[c], bit_size / 8);
      else
         memcpy(&v[c], at, bit_size / 8);
   }
}

static void
ps_run_intrinsic(struct presplit_interp *s, nir_intrinsic_instr *intr)
{
   nir_const_value *dest =
      nir_intrinsic_infos[intr->intrinsic].has_dest ? s->vals[intr->def.index] : NULL;
   const unsigned comps = dest ? BITFIELD_MASK(intr->def.num_components) : 0;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_push_constant: {
      const uint64_t off = nir_intrinsic_base(intr) + ps_uint(s, intr->src[0]);
      assert(off + intr->def.num_components * (intr->def.bit_size / 8) <=
             s->push_consts_size);
      ps_move((uint8_t *)s->push_consts + off, dest, intr->def.bit_size,
              comps, false);
      break;
   }
   case nir_intrinsic_load_global_invocation_id:
      for (unsigned c = 0; c < intr->def.num_components; ++c)
         dest[c].u32 = s->global_id[c];
      break;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
      ps_move((void *)(uintptr_t)ps_uint(s, intr->src[0]), dest,
              intr->def.bit_size, comps, false);
      break;
   case nir_intrinsic_store_global:
      ps_move((void *)(uintptr_t)ps_uint(s, intr->src[1]),
              ps_val(s, intr->src[0]), intr->src[0].ssa->bit_size,
              nir_intrinsic_write_mask(intr), true);
      break;
   case nir_intrinsic_global_atomic: {
      uint32_t *ptr = (uint32_t *)(uintptr_t)ps_uint(s, intr->src[0]);
      const uint32_t rhs = (uint32_t)ps_uint(s, intr->src[1]);
      const uint32_t prev = *ptr;
      switch (nir_intrinsic_atomic_op(intr)) {
      case nir_atomic_op_iadd:
         *ptr = prev + rhs;
         break;
      default:
         assert(!"unexpected presplit atomic op");
      }
      dest[0].u32 = prev;
      break;
   }
   case nir_intrinsic_load_scratch: {
      const uint64_t off = ps_uint(s, intr->src[0]);
      assert(off + intr->def.num_components * (intr->def.bit_size / 8) <=
             s->scratch_size);
      ps_move(s->scratch + off, dest, intr->def.bit_size, comps, false);
      break;
   }
   case nir_intrinsic_store_scratch: {
      const uint64_t off = ps_uint(s, intr->src[1]);
      assert(off + intr->src[0].ssa->num_components *
                       (intr->src[0].ssa->bit_size / 8) <= s->scratch_size);
      ps_move(s->scratch + off, ps_val(s, intr->src[0]),
              intr->src[0].ssa->bit_size, nir_intrinsic_write_mask(intr), true);
      break;
   }
   default:
      fprintf(stderr, "unexpected presplit intrinsic %s\n",
              nir_intrinsic_infos[intr->intrinsic].name);
      abort();
   }
}

static void
ps_run_list(struct presplit_interp *s, struct exec_list *list);

static void
ps_run_block(struct presplit_interp *s, nir_block *block)
{
   nir_const_value phis[128][NIR_MAX_VEC_COMPONENTS];
   unsigned count = 0;
   nir_foreach_phi(phi, block) {
      assert(count < ARRAY_SIZE(phis));
      memcpy(phis[count++],
             ps_val(s, nir_phi_get_src_from_block(phi, (nir_block *)s->prev)->src),
             sizeof(phis[0]));
   }
   count = 0;
   nir_foreach_phi(phi, block)
      memcpy(s->vals[phi->def.index], phis[count++], sizeof(phis[0]));

   s->prev = block;
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_phi:
      case nir_instr_type_undef:
      case nir_instr_type_deref:
         break;
      case nir_instr_type_load_const: {
         nir_load_const_instr *load = nir_instr_as_load_const(instr);
         memcpy(s->vals[load->def.index], load->value,
                sizeof(load->value[0]) * load->def.num_components);
         break;
      }
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
         nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
         unsigned bits = nir_alu_type_get_type_size(nir_op_infos[alu->op].output_type)
                            ? 0 : alu->def.bit_size;
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
            if (!bits &&
                !nir_alu_type_get_type_size(nir_op_infos[alu->op].input_types[i]))
               bits = alu->src[i].src.ssa->bit_size;
            for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
               src[i][c] = ps_val(s, alu->src[i].src)[alu->src[i].swizzle[c]];
            srcs[i] = src[i];
         }
         nir_const_value out[NIR_MAX_VEC_COMPONENTS] = {0};
         nir_eval_const_opcode(alu->op, out, NULL, alu->def.num_components,
                               bits ? bits : 32, srcs,
                               FLOAT_CONTROLS_DEFAULT_FLOAT_CONTROL_MODE);
         memcpy(s->vals[alu->def.index], out, sizeof(out));
         break;
      }
      case nir_instr_type_intrinsic:
         ps_run_intrinsic(s, nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_jump:
         s->jumping = true;
         s->jump = nir_instr_as_jump(instr)->type;
         return;
      default:
         assert(!"unexpected presplit NIR instruction");
      }
   }
}

static void
ps_run_list(struct presplit_interp *s, struct exec_list *list)
{
   foreach_list_typed(nir_cf_node, node, node, list) {
      if (node->type == nir_cf_node_block) {
         ps_run_block(s, nir_cf_node_as_block(node));
      } else if (node->type == nir_cf_node_if) {
         nir_if *nif = nir_cf_node_as_if(node);
         ps_run_list(s, ps_val(s, nif->condition)[0].b ? &nif->then_list
                                                       : &nif->else_list);
      } else {
         nir_loop *loop = nir_cf_node_as_loop(node);
         assert(!nir_loop_has_continue_construct(loop));
         for (unsigned iter = 0;; ++iter) {
            assert(iter < 1000);
            ps_run_list(s, &loop->body);
            if (s->jumping && s->jump == nir_jump_break)
               break;
            assert(!s->jumping || s->jump == nir_jump_continue);
            s->jumping = false;
         }
         s->jumping = false;
      }
      if (s->jumping)
         return;
   }
}

static int32_t
presplit_to_emulated_float(float f)
{
   int32_t bits;
   memcpy(&bits, &f, sizeof(bits));
   return bits < 0 ? (int32_t)(0x80000000u - (uint32_t)bits) : bits;
}

static void
check_triangle_presplit_thin_axis_coverage(void)
{
   const struct spirv_capabilities caps = {
      .Shader = true,
      .Int8 = true,
      .Int16 = true,
      .Int64 = true,
      .Float16 = true,
      .StorageBuffer8BitAccess = true,
      .StorageBuffer16BitAccess = true,
      .PhysicalStorageBufferAddresses = true,
      .VulkanMemoryModel = true,
      .VulkanMemoryModelDeviceScope = true,
      .GroupNonUniform = true,
      .GroupNonUniformVote = true,
      .GroupNonUniformArithmetic = true,
      .GroupNonUniformBallot = true,
      .SignedZeroInfNanPreserve = true,
   };
   const uint32_t constants[][2] = {
      {SUBGROUP_SIZE_ID, 32},
      {BVH_BOUNDS_OFFSET_ID, 0x50},
      {BUILD_FLAGS_ID, 0},
      {ROOT_FLAGS_OFFSET_ID, 0},
   };
   struct nir_spirv_specialization *spec =
      vtn_alloc_specialization(ARRAY_SIZE(constants));
   assert(spec);
   for (unsigned k = 0; k < ARRAY_SIZE(constants); ++k) {
      const bool added = vtn_add_specialization_entry(
         spec, k, constants[k][0], sizeof(uint32_t), &constants[k][1], false);
      assert(added);
   }

   glsl_type_singleton_init_or_ref();
   struct hk_instance instance = {0};
   struct hk_physical_device pdev = {0};
   pdev.vk.base.type = VK_OBJECT_TYPE_PHYSICAL_DEVICE;
   pdev.vk.instance = &instance.vk;
   pdev.dev.chip = AGX_CHIP_G17S;
   const struct vk_pipeline_robustness_state rs = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED_EXT,
      .images = VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_DISABLED_EXT,
   };
   struct spirv_to_nir_options spv_opts =
      hk_get_spirv_options(&pdev.vk, MESA_SHADER_COMPUTE, &rs);
   spv_opts.environment = NIR_SPIRV_VULKAN;
   spv_opts.capabilities = &caps;
   spv_opts.push_const_addr_format = nir_address_format_32bit_offset;
   spv_opts.skip_os_break_in_debug_build = true;
   const nir_shader_compiler_options *nir_opts =
      hk_get_nir_options(&pdev.vk, MESA_SHADER_COMPUTE, &rs);

   nir_shader *nir = spirv_to_nir(presplit_triangles_spv,
                                  sizeof(presplit_triangles_spv) / 4, spec,
                                  MESA_SHADER_COMPUTE, "main",
                                  &spv_opts, nir_opts);
   assert(nir != NULL);
   nir_lower_variable_initializers(nir, nir_var_function_temp);
   nir_lower_returns(nir);
   nir_inline_functions(nir);
   nir_opt_copy_prop(nir);
   nir_opt_constant_folding(nir);
   nir_opt_deref(nir);
   nir_remove_non_entrypoints(nir);
   nir_lower_variable_initializers(nir, ~nir_var_function_temp);
   nir_lower_system_values(nir);
   const struct nir_lower_compute_system_values_options csv_opts = {0};
   nir_lower_compute_system_values(nir, &csv_opts);
   nir_lower_continue_constructs(nir);
   nir_lower_explicit_io(nir, nir_var_mem_push_const,
                         nir_address_format_32bit_offset);
   nir_lower_explicit_io(nir, nir_var_mem_global,
                         nir_address_format_64bit_global);
   nir_lower_global_vars_to_local(nir);
   nir_lower_var_copies(nir);
   nir_lower_vars_to_ssa(nir);
   nir_lower_vars_to_explicit_types(nir, nir_var_function_temp,
                                    glsl_get_natural_size_align_bytes);
   nir_lower_explicit_io(nir, nir_var_function_temp,
                         nir_address_format_32bit_offset);
   nir_opt_constant_folding(nir);
   nir_opt_dce(nir);
   nir_validate_shader(nir, "presplit_triangles interpreter");

   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_index_ssa_defs(impl);

   struct {
      const char *name;
      float v[3][3];
      bool expect_split;
   } cases[] = {
      /* Thin Z below 1e-12 normalized across all edge orientations. */
      {"thin_z_sub_eps_a",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 5e-10f}, {100.0f, 101.0f, 2.6e-10f}},
       true},
      {"thin_z_sub_eps_b",
       {{1000.0f, 1000.0f, 5e-10f}, {0.0f, 0.0f, 0.0f}, {100.0f, 101.0f, 2.6e-10f}},
       true},
      {"thin_z_sub_eps_c",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 5e-10f}, {999.0f, 1000.0f, 0.0f}},
       true},
      {"thin_z_sub_eps_d",
       {{999.0f, 1000.0f, 0.0f}, {1000.0f, 1000.0f, 5e-10f}, {0.0f, 0.0f, 0.0f}},
       true},
      /* Straddling 1e-12: one edge >= 1e-12, two edges < 1e-12. */
      {"thin_z_straddle_1e12",
       {{1000.0f, 1000.0f, 1.5e-9f}, {0.0f, 0.0f, 0.0f}, {100.0f, 101.0f, 0.7e-9f}},
       true},
      /* Thin Z between 1e-12 and 1e-5 (skipped as split axis; split along X/Y). */
      {"thin_z_1e9",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 1e-6f}, {1000.0f, 998.0f, 4e-7f}},
       true},
      {"thin_z_1e6",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 1e-3f}, {1000.0f, 998.0f, 3e-4f}},
       true},
      {"thin_z_at_1e5",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 1e-2f}, {1000.0f, 998.0f, 4e-3f}},
       true},
      /* Just above 1e-5 threshold. */
      {"thin_z_above_1e5",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 2e-2f}, {1000.0f, 998.0f, 8e-3f}},
       true},
      /* Thin X and thin Y axes. */
      {"thin_x_sub_eps",
       {{0.0f, 0.0f, 0.0f}, {5e-10f, 1000.0f, 1000.0f}, {2.6e-10f, 100.0f, 101.0f}},
       true},
      {"thin_y_sub_eps",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 5e-10f, 1000.0f}, {101.0f, 2.6e-10f, 100.0f}},
       true},
      /* Negative / shifted coordinates with sub-epsilon thin axis. */
      {"thin_z_shifted_neg",
       {{-5000.0f, 3000.0f, -2.0f},
        {-4000.0f, 4000.0f, -2.0f + 5e-10f},
        {-4900.0f, 3101.0f, -2.0f + 2.6e-10f}},
       true},
      /* Normal 3D diagonal control triangle. */
      {"diag_3d_control",
       {{0.0f, 0.0f, 0.0f}, {1000.0f, 1000.0f, 1000.0f}, {500.0f, 510.0f, 490.0f}},
       true},
   };

   const uint32_t orig_leaves = 64u;
   const uint32_t total_leaves = 80u;
   struct vk_ir_triangle_node nodes[80];
   uint32_t ids[80];

   for (unsigned ci = 0; ci < ARRAY_SIZE(cases); ++ci) {
      memset(nodes, 0, sizeof(nodes));
      for (unsigned i = 0; i < total_leaves; ++i)
         ids[i] = VK_BVH_INVALID_NODE;

      struct vk_ir_triangle_node *src = &nodes[0];
      float fmin[3] = {INFINITY, INFINITY, INFINITY};
      float fmax[3] = {-INFINITY, -INFINITY, -INFINITY};
      for (unsigned vi = 0; vi < 3; ++vi) {
         for (unsigned a = 0; a < 3; ++a) {
            src->coords[vi][a] = cases[ci].v[vi][a];
            if (cases[ci].v[vi][a] < fmin[a])
               fmin[a] = cases[ci].v[vi][a];
            if (cases[ci].v[vi][a] > fmax[a])
               fmax[a] = cases[ci].v[vi][a];
         }
      }
      src->base.aabb.min = (vec3){fmin[0], fmin[1], fmin[2]};
      src->base.aabb.max = (vec3){fmax[0], fmax[1], fmax[2]};
      src->triangle_id = 42u;
      src->geometry_id_and_flags = VK_GEOMETRY_OPAQUE | 3u;
      ids[0] = 0u | vk_ir_node_triangle;

      /* Scene bounds match the test triangle; mean_norm_ha is 1/64 so the
       * single large triangle qualifies for up to PRESPLIT_MAX_PIECES (8). */
      struct vk_ir_header hdr = {0};
      for (unsigned a = 0; a < 3; ++a) {
         hdr.min_bounds[a] = presplit_to_emulated_float(fmin[a]);
         hdr.max_bounds[a] = presplit_to_emulated_float(fmax[a]);
      }
      hdr.active_leaf_count = orig_leaves;

      struct vk_presplit_state st = {
         .sum_lo = 16777216u, /* normalized half-area 1.0 across 64 leaves */
         .sum_hi = 0u,
         .orig_active_count = orig_leaves,
         .extra_allocated = 0u,
      };

      const struct presplit_args args = {
         .bvh = (uintptr_t)nodes,
         .header = (uintptr_t)&hdr,
         .ids = (uintptr_t)ids,
         .state = (uintptr_t)&st,
         .orig_leaf_count = orig_leaves,
         .leaf_count = total_leaves,
      };

      struct presplit_interp s = {
         .vals = calloc(impl->ssa_alloc, sizeof(*s.vals)),
         .push_consts = &args,
         .push_consts_size = sizeof(args),
         .scratch_size = nir->scratch_size,
         .scratch = calloc(1, MAX2(nir->scratch_size, 1u)),
         .global_id = {0u, 0u, 0u},
      };
      assert(s.vals && s.scratch);
      ps_run_list(&s, &impl->body);
      free(s.scratch);
      free(s.vals);

      const uint32_t pieces = 1u + st.extra_allocated;
      assert(hdr.active_leaf_count == orig_leaves + st.extra_allocated);
      if (cases[ci].expect_split)
         assert(pieces > 1u && pieces <= 8u);

      /* Collect emitted piece AABBs and check validity + containment in full_box. */
      vk_aabb piece_boxes[8];
      piece_boxes[0] = nodes[0].base.aabb;
      for (uint32_t k = 1; k < pieces; ++k) {
         const uint32_t slot = orig_leaves + (k - 1u);
         assert(ids[slot] == ((slot * (uint32_t)sizeof(struct vk_ir_triangle_node)) |
                              vk_ir_node_triangle));
         assert(nodes[slot].triangle_id == 42u);
         assert(nodes[slot].geometry_id_and_flags == (VK_GEOMETRY_OPAQUE | 3u));
         piece_boxes[k] = nodes[slot].base.aabb;
      }
      for (uint32_t k = 0; k < pieces; ++k) {
         const float bmin[3] = {
            piece_boxes[k].min.x, piece_boxes[k].min.y, piece_boxes[k].min.z,
         };
         const float bmax[3] = {
            piece_boxes[k].max.x, piece_boxes[k].max.y, piece_boxes[k].max.z,
         };
         for (unsigned a = 0; a < 3; ++a) {
            assert(isfinite(bmin[a]) && isfinite(bmax[a]));
            assert(bmin[a] <= bmax[a]);
            assert(bmin[a] >= fmin[a] && bmax[a] <= fmax[a]);
         }
      }

      /* Dense barycentric coverage check: every point on the triangle (all
       * vertices, edges, and interior) must fall inside at least one emitted
       * piece AABB. */
      const unsigned steps = 32;
      for (unsigned iu = 0; iu <= steps; ++iu) {
         for (unsigned iv = 0; iv <= steps - iu; ++iv) {
            const double u = (double)iu / (double)steps;
            const double v = (double)iv / (double)steps;
            const double w = 1.0 - u - v;
            float p[3];
            for (unsigned a = 0; a < 3; ++a) {
               p[a] = (float)(w * (double)cases[ci].v[0][a] +
                              u * (double)cases[ci].v[1][a] +
                              v * (double)cases[ci].v[2][a]);
            }
            bool covered = false;
            for (uint32_t k = 0; k < pieces; ++k) {
               if (p[0] >= piece_boxes[k].min.x && p[0] <= piece_boxes[k].max.x &&
                   p[1] >= piece_boxes[k].min.y && p[1] <= piece_boxes[k].max.y &&
                   p[2] >= piece_boxes[k].min.z && p[2] <= piece_boxes[k].max.z) {
                  covered = true;
                  break;
               }
            }
            if (!covered) {
               fprintf(stderr,
                       "FAIL: presplit %s dropped point (%.9g, %.9g, %.9g) "
                       "(pieces=%u)\n",
                       cases[ci].name, p[0], p[1], p[2], pieces);
               abort();
            }
         }
      }
   }

   ralloc_free(nir);
   vtn_free_specialization(spec);
   glsl_type_singleton_decref();
}

static const uint32_t gen1_range_batch_leaf_spv[] = {
#include "bvh/hk_agx3_gen1_range_batch_build_leaf.spv.h"
};
static const uint32_t gen1_range_batch_leaf_triangles_spv[] = {
#include "bvh/hk_agx3_gen1_range_batch_build_leaf_triangles.spv.h"
};
static const uint32_t gen1_range_batch_leaf_instances_spv[] = {
#include "bvh/hk_agx3_gen1_range_batch_build_leaf_instances.spv.h"
};

static void
check_gen1_range_batch_leaf_compile(void)
{
   const enum agx_chip chips[] = { AGX_CHIP_G15S, AGX_CHIP_G17P };
   const uint32_t constants[][2] = {
      {SUBGROUP_SIZE_ID, 32},
      {BVH_BOUNDS_OFFSET_ID, 0x50},
      {BUILD_FLAGS_ID, VK_BUILD_FLAG_FINITE_INSTANCE_BOUNDS},
      {ROOT_FLAGS_OFFSET_ID, 0},
   };
   struct nir_spirv_specialization *spec =
      vtn_alloc_specialization(ARRAY_SIZE(constants));
   assert(spec);
   for (unsigned k = 0; k < ARRAY_SIZE(constants); ++k) {
      const bool added = vtn_add_specialization_entry(
         spec, k, constants[k][0], sizeof(uint32_t), &constants[k][1], false);
      assert(added);
   }
   glsl_type_singleton_init_or_ref();
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const struct compiled gen = compile_spirv(
         chips[c], "gen1_range_leaf_generic", gen1_range_batch_leaf_spv,
         sizeof(gen1_range_batch_leaf_spv), spec);
      const struct compiled tri = compile_spirv(
         chips[c], "gen1_range_leaf_triangles",
         gen1_range_batch_leaf_triangles_spv,
         sizeof(gen1_range_batch_leaf_triangles_spv), spec);
      const struct compiled inst = compile_spirv(
         chips[c], "gen1_range_leaf_instances",
         gen1_range_batch_leaf_instances_spv,
         sizeof(gen1_range_batch_leaf_instances_spv), spec);
      assert(gen.scratch_size == 0 && gen.spill_ops == 0);
      assert(tri.scratch_size == 0 && tri.spill_ops == 0);
      assert(inst.scratch_size == 0 && inst.spill_ops == 0);
      assert(tri.threads >= gen.threads && inst.threads >= gen.threads);
   }
   vtn_free_specialization(spec);
   glsl_type_singleton_decref();
}

static void
check_gen1_direct_refit_compile(void)
{
   const struct hk_gen1_leaf_programs *sets[2] = {
      hk_gen1_leaf_programs(false),
      hk_gen1_leaf_programs(true),
   };
   const enum agx_chip chips[2] = { AGX_CHIP_G17P, AGX_CHIP_G15S };
   glsl_type_singleton_init_or_ref();
   for (unsigned c = 0; c < ARRAY_SIZE(chips); ++c) {
      const struct hk_gen1_leaf_programs *leaf = sets[c];
      for (unsigned m = 0; m < HK_AGX3_DIRECT_REFIT_MODE_COUNT; ++m) {
         const struct hk_gen1_program *prog =
            hk_gen1_direct_refit_program(leaf, (enum hk_agx3_direct_refit_mode)m);
         const struct compiled compiled =
            compile_spirv(chips[c], prog->name, prog->code, prog->size_B, NULL);
         assert(compiled.scratch_size == 0 && compiled.spill_ops == 0);
      }
      const struct compiled node_c =
         compile_spirv(chips[c], leaf->node.name, leaf->node.code,
                       leaf->node.size_B, NULL);
      const struct compiled pairs_c =
         compile_spirv(chips[c], leaf->node_pairs.name, leaf->node_pairs.code,
                       leaf->node_pairs.size_B, NULL);
      assert(node_c.scratch_size == 0 && node_c.spill_ops == 0);
      assert(pairs_c.scratch_size == 0 && pairs_c.spill_ops == 0);
   }
   glsl_type_singleton_decref();
}

static const uint32_t *bvh_prewarm_captured_spv;
static size_t bvh_prewarm_captured_spv_size;
static struct vk_object_base bvh_prewarm_mock_objs[256];
static unsigned bvh_prewarm_mock_obj_count;
static mtx_t bvh_prewarm_gate_mtx;
static cnd_t bvh_prewarm_gate_cnd;
static bool bvh_prewarm_gate_blocked;

static VKAPI_ATTR VkResult VKAPI_CALL
bvh_prewarm_mock_create_pipeline_layout(
   VkDevice device, const VkPipelineLayoutCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator, VkPipelineLayout *pPipelineLayout)
{
   unsigned idx = p_atomic_fetch_add(&bvh_prewarm_mock_obj_count, 1);
   assert(idx < ARRAY_SIZE(bvh_prewarm_mock_objs));
   struct vk_object_base *obj = &bvh_prewarm_mock_objs[idx];
   memset(obj, 0, sizeof(*obj));
   obj->type = VK_OBJECT_TYPE_PIPELINE_LAYOUT;
   *pPipelineLayout = (VkPipelineLayout)(uintptr_t)obj;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
bvh_prewarm_mock_destroy_pipeline_layout(VkDevice device,
                                         VkPipelineLayout pipelineLayout,
                                         const VkAllocationCallbacks *pAllocator)
{
}

static VKAPI_ATTR VkResult VKAPI_CALL
bvh_prewarm_mock_create_compute_pipelines(
   VkDevice device, VkPipelineCache pipelineCache, uint32_t createInfoCount,
   const VkComputePipelineCreateInfo *pCreateInfos,
   const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   assert(createInfoCount == 1);
   const VkShaderModuleCreateInfo *mod =
      vk_find_struct_const(pCreateInfos[0].stage.pNext,
                           SHADER_MODULE_CREATE_INFO);
   assert(mod != NULL);
   mtx_lock(&bvh_prewarm_gate_mtx);
   while (bvh_prewarm_gate_blocked)
      cnd_wait(&bvh_prewarm_gate_cnd, &bvh_prewarm_gate_mtx);
   bvh_prewarm_captured_spv = mod->pCode;
   bvh_prewarm_captured_spv_size = mod->codeSize;
   mtx_unlock(&bvh_prewarm_gate_mtx);
   unsigned idx = p_atomic_fetch_add(&bvh_prewarm_mock_obj_count, 1);
   assert(idx < ARRAY_SIZE(bvh_prewarm_mock_objs));
   struct vk_object_base *obj = &bvh_prewarm_mock_objs[idx];
   memset(obj, 0, sizeof(*obj));
   obj->type = VK_OBJECT_TYPE_PIPELINE;
   pPipelines[0] = (VkPipeline)(uintptr_t)obj;
   return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL
bvh_prewarm_mock_destroy_pipeline(VkDevice device, VkPipeline pipeline,
                                  const VkAllocationCallbacks *pAllocator)
{
}

static void *VKAPI_CALL
bvh_prewarm_custom_alloc(void *pUserData, size_t size, size_t alignment,
                         VkSystemAllocationScope scope)
{
   return NULL;
}

static void
check_bvh_prewarm_override_and_specs(void)
{
   static const uint32_t fake_override_spv[4] = {
      0x07230203u, 0x00010500u, 0xdeadbeefu, 0x12345678u,
   };

   assert(mtx_init(&bvh_prewarm_gate_mtx, mtx_plain) == thrd_success);
   assert(cnd_init(&bvh_prewarm_gate_cnd) == thrd_success);
   bvh_prewarm_gate_blocked = false;
   bvh_prewarm_mock_obj_count = 0;

   struct vk_acceleration_structure_build_ops ops = {
      .leaf_morton_spirv_override = fake_override_spv,
      .leaf_morton_spirv_override_size = sizeof(fake_override_spv),
   };
   struct vk_device dev = {
      .base = { .type = VK_OBJECT_TYPE_DEVICE },
      .alloc = *vk_default_allocator(),
      .as_build_ops = &ops,
   };
   dev.dispatch_table.CreatePipelineLayout =
      bvh_prewarm_mock_create_pipeline_layout;
   dev.dispatch_table.DestroyPipelineLayout =
      bvh_prewarm_mock_destroy_pipeline_layout;
   dev.dispatch_table.CreateComputePipelines =
      bvh_prewarm_mock_create_compute_pipelines;
   dev.dispatch_table.DestroyPipeline = bvh_prewarm_mock_destroy_pipeline;

   struct vk_meta_device meta;
   assert(vk_meta_device_init(&dev, &meta) == VK_SUCCESS);

   const struct vk_acceleration_structure_build_args args = {
      .subgroup_size = 32,
   };

   /* 1. Pre-warming LEAF_MORTON with leaf_morton_spirv_override compiles the
    * override SPIR-V rather than generic leaf_morton32_spv. */
   bvh_prewarm_captured_spv = NULL;
   bvh_prewarm_captured_spv_size = 0;
   assert(vk_prewarm_bvh_build_pipeline(&dev, &meta,
                                        VK_META_OBJECT_KEY_LEAF_MORTON,
                                        &args, 0) == VK_SUCCESS);
   assert(bvh_prewarm_captured_spv == fake_override_spv);
   assert(bvh_prewarm_captured_spv_size == sizeof(fake_override_spv));

   /* 2. Without an override, pre-warming LEAF_MORTON compiles the generic
    * leaf_morton32_spv (using a distinct flag so the cache misses). */
   ops.leaf_morton_spirv_override = NULL;
   ops.leaf_morton_spirv_override_size = 0;
   bvh_prewarm_captured_spv = NULL;
   bvh_prewarm_captured_spv_size = 0;
   assert(vk_prewarm_bvh_build_pipeline(&dev, &meta,
                                        VK_META_OBJECT_KEY_LEAF_MORTON, &args,
                                        VK_BUILD_FLAG_ALWAYS_ACTIVE) ==
          VK_SUCCESS);
   assert(bvh_prewarm_captured_spv != NULL);
   assert(bvh_prewarm_captured_spv != fake_override_spv);
   assert(bvh_prewarm_captured_spv_size > sizeof(fake_override_spv));

   vk_meta_device_finish(&dev, &meta);

   /* 3. Software-AS (!g17p_native_as) pre-warm spec for VK_META_OBJECT_KEY_LEAF
    * must match hk_soft_build_leaves_batched()'s batched leaf SPIR-V and
    * hk_leaf_range_batch_consts push-constant ABI (unaligned_dispatch=false). */
   struct hk_device hk_dev = {0};
   hk_dev.dev.chip = AGX_CHIP_G13G;
   hk_dev.g17p_native_as = false;
   struct hk_bvh_prewarm_spec specs[64];
   const unsigned n =
      hk_bvh_prewarm_collect_specs(&hk_dev, specs, ARRAY_SIZE(specs));
   assert(n > 0);
   bool found_soft_leaf = false;
   for (unsigned i = 0; i < n; ++i) {
      if (specs[i].common_type == VK_META_OBJECT_KEY_LEAF &&
          (specs[i].kind == HK_BVH_PREWARM_COMMON ||
           specs[i].kind == HK_BVH_PREWARM_COMMON_SPV)) {
         assert(specs[i].kind == HK_BVH_PREWARM_COMMON_SPV);
         assert(specs[i].spv != NULL && specs[i].spv_size > 0);
         /* Matches sizeof(struct hk_leaf_range_batch_consts) == 24 ABI. */
         assert(specs[i].push_constant_size == 24u);
         assert(!specs[i].unaligned_dispatch);
         found_soft_leaf = true;
      }
   }
   assert(found_soft_leaf);

   /* 4. Custom VkAllocationCallbacks must skip spawning background workers. */
   hk_dev.vk.enabled_features.accelerationStructure = true;
   hk_dev.vk.as_build_ops = &ops;
   hk_dev.vk.alloc.pfnAllocation = bvh_prewarm_custom_alloc;
   hk_bvh_prewarm_start(&hk_dev);
   assert(!hk_dev.bvh_prewarm.queue_ok);
   assert(hk_dev.bvh_prewarm.jobs == NULL);

   /* 5. Fast start+finish before workers dequeue must never wrap write_idx
    * onto read_idx (which would skip fence signalling in util_queue_destroy()
    * and abort in util_queue_fence_destroy()). */
   hk_dev.vk.base.type = VK_OBJECT_TYPE_DEVICE;
   hk_dev.vk.alloc = *vk_default_allocator();
   hk_dev.vk.dispatch_table.CreatePipelineLayout =
      bvh_prewarm_mock_create_pipeline_layout;
   hk_dev.vk.dispatch_table.DestroyPipelineLayout =
      bvh_prewarm_mock_destroy_pipeline_layout;
   hk_dev.vk.dispatch_table.CreateComputePipelines =
      bvh_prewarm_mock_create_compute_pipelines;
   hk_dev.vk.dispatch_table.DestroyPipeline = bvh_prewarm_mock_destroy_pipeline;
   hk_dev.accel_struct_args = args;

   for (unsigned iter = 0; iter < 32; ++iter) {
      bvh_prewarm_mock_obj_count = 0;
      assert(vk_meta_device_init(&hk_dev.vk, &hk_dev.meta) == VK_SUCCESS);
      hk_bvh_prewarm_start(&hk_dev);
      assert(hk_dev.bvh_prewarm.queue_ok);
      assert(hk_dev.bvh_prewarm.job_count == n);
      assert(hk_dev.bvh_prewarm.queue.max_jobs > hk_dev.bvh_prewarm.job_count);
      hk_bvh_prewarm_finish(&hk_dev);
      assert(!hk_dev.bvh_prewarm.queue_ok);
      assert(hk_dev.bvh_prewarm.jobs == NULL);
      vk_meta_device_finish(&hk_dev.vk, &hk_dev.meta);
   }

   /* 6. Deterministic drop while workers are blocked (or before they wake up):
    * util_queue_drop_job() must cancel tail jobs in the ring without blocking
    * on the stalled workers, and hk_bvh_prewarm_finish() must cleanly signal
    * every remaining queued fence once unblocked. */
   bvh_prewarm_mock_obj_count = 0;
   assert(vk_meta_device_init(&hk_dev.vk, &hk_dev.meta) == VK_SUCCESS);
   mtx_lock(&bvh_prewarm_gate_mtx);
   bvh_prewarm_gate_blocked = true;
   mtx_unlock(&bvh_prewarm_gate_mtx);

   hk_bvh_prewarm_start(&hk_dev);
   assert(hk_dev.bvh_prewarm.queue_ok);
   assert(hk_dev.bvh_prewarm.queue.max_jobs > hk_dev.bvh_prewarm.job_count);

   /* With <= 4 workers blocked on the first jobs (or not yet started), tail
    * jobs are still queued in the ring and must cancel immediately. */
   hk_bvh_prewarm_wait_name(&hk_dev, "hk-bvh-soft-copy");
   hk_bvh_prewarm_wait_common(&hk_dev.vk, VK_META_OBJECT_KEY_LBVH_GENERATE_IR,
                              0);

   mtx_lock(&bvh_prewarm_gate_mtx);
   bvh_prewarm_gate_blocked = false;
   cnd_broadcast(&bvh_prewarm_gate_cnd);
   mtx_unlock(&bvh_prewarm_gate_mtx);

   hk_bvh_prewarm_finish(&hk_dev);
   assert(!hk_dev.bvh_prewarm.queue_ok);
   vk_meta_device_finish(&hk_dev.vk, &hk_dev.meta);

   cnd_destroy(&bvh_prewarm_gate_cnd);
   mtx_destroy(&bvh_prewarm_gate_mtx);
}

int
main(void)
{
   check_m5_retained_arrivals();
   check_m5_direct_refit_batches();
   check_m5_plan_opacity_hint();
   check_m5_plan_schedule();
   check_m5_plan_spirv_and_compile();
   check_packed_morton_compile();
   check_merge_credit_compile();
   unsigned m5 = 0, gen1 = 0;
   for (enum agx_chip chip = 0; chip < AGX_CHIP_UNKNOWN; ++chip) {
      const enum hk_agx3_as_format format = hk_agx3_as_format_for_chip(chip);
      const bool is_m5 = chip == AGX_CHIP_G17G || chip == AGX_CHIP_G17S ||
                         chip == AGX_CHIP_G17C || chip == AGX_CHIP_G17D ||
                         chip == AGX_CHIP_G18G;
      assert(format == (is_m5 ? HK_AGX3_AS_FORMAT_M5 : HK_AGX3_AS_FORMAT_GEN1));
      m5 += is_m5;
      gen1 += !is_m5;

      /* The scratch and image layout the chip's builds use. */
      static const uint32_t leaves[] = {0, 1, 2, 3, 7, 64, 1000, 1u << 20};
      for (unsigned i = 0; i < sizeof(leaves) / sizeof(leaves[0]); ++i) {
         struct hk_agx3_as_layout l, other;
         assert(hk_agx3_as_layout_init_format(format, leaves[i], &l));
         assert(is_m5 ? hk_agx3_as_layout_init(leaves[i], &other)
                      : hk_gen1_as_layout_init(leaves[i], &other));
         assert(!memcmp(&l, &other, sizeof(l)));
         check_layout(format, leaves[i], &l);
      }

      /* The node encoder: four 8-lane jobs per workgroup. */
      size_t size_B;
      const uint32_t *encoder = hk_agx3_node_encoder_spirv(chip, &size_B);
      assert(encoder && spirv_local_size_x(encoder, size_B) ==
                           (is_m5 ? HK_AGX3_M5_NODE_GROUP_LANES
                                  : HK_AGX3_GEN1_NODE_GROUP_LANES));
      size_t own_B;
      const uint32_t *own = is_m5 ? hk_m5_agx3_node_encoder_spirv(&own_B)
                                  : hk_gen1_agx3_node_encoder_spirv(false, &own_B);
      assert(own == encoder && own_B == size_B);

      /* The refit of the same records. */
      const uint32_t *refit = hk_agx3_refit_spirv(chip, &size_B);
      own = is_m5 ? hk_m5_agx3_refit_spirv(&own_B) : hk_gen1_agx3_refit_spirv(&own_B);
      assert(refit && own == refit && own_B == size_B);
   }
   assert(m5 == 5 && gen1 == AGX_CHIP_UNKNOWN - 5);

   /* The two formats share no program, and the GEN1 triangle pair variant
    * keeps its workgroup shape. */
   size_t gen1_B, m5_B, pairs_B, gen1_refit_B, m5_refit_B;
   const uint32_t *gen1_enc = hk_gen1_agx3_node_encoder_spirv(false, &gen1_B);
   const uint32_t *m5_enc = hk_m5_agx3_node_encoder_spirv(&m5_B);
   const uint32_t *pairs = hk_gen1_agx3_node_encoder_spirv(true, &pairs_B);
   assert(gen1_enc != m5_enc && pairs != gen1_enc);
   assert(gen1_B != m5_B || memcmp(gen1_enc, m5_enc, gen1_B));
   assert(spirv_local_size_x(pairs, pairs_B) == HK_AGX3_GEN1_NODE_GROUP_LANES);
   const uint32_t *gen1_refit = hk_gen1_agx3_refit_spirv(&gen1_refit_B);
   const uint32_t *m5_refit = hk_m5_agx3_refit_spirv(&m5_refit_B);
   assert(gen1_refit != m5_refit &&
          (gen1_refit_B != m5_refit_B ||
           memcmp(gen1_refit, m5_refit, gen1_refit_B)));

   size_t refit_top_B;
   const uint32_t *refit_top = hk_gen1_agx3_refit_top_spirv(&refit_top_B);
   assert(refit_top && refit_top != gen1_refit && refit_top != m5_refit);
   assert(spirv_local_size_x(refit_top, refit_top_B) == HK_AGX3_REFIT_TOP_LANES);

   size_t refit_direct_B;
   const uint32_t *refit_direct =
      hk_gen1_agx3_refit_encode_direct_spirv(&refit_direct_B);
   assert(refit_direct && refit_direct != gen1_enc && refit_direct != m5_enc);
   assert(spirv_local_size_x(refit_direct, refit_direct_B) ==
          HK_AGX3_GEN1_NODE_GROUP_LANES);

   /* GEN1 planner variants: fused single-workgroup builds run 256-lane
    * workgroups and omit DRAW_INDIRECT barriers when no unfused build is
    * present in the batch. */
   size_t plan_B, plan_pairs_B, plan_fused_B, plan_fused_pairs_B;
   const uint32_t *plan = hk_gen1_agx3_plan_spirv(false, false, &plan_B);
   const uint32_t *plan_pairs =
      hk_gen1_agx3_plan_spirv(false, true, &plan_pairs_B);
   const uint32_t *plan_fused =
      hk_gen1_agx3_plan_spirv(true, false, &plan_fused_B);
   const uint32_t *plan_fused_pairs =
      hk_gen1_agx3_plan_spirv(true, true, &plan_fused_pairs_B);
   assert(plan && plan_pairs && plan_fused && plan_fused_pairs);
   assert(plan != plan_pairs && plan_fused != plan_fused_pairs &&
          plan != plan_fused);
   assert(spirv_local_size_x(plan, plan_B) == 64u);
   assert(spirv_local_size_x(plan_pairs, plan_pairs_B) == 64u);
   assert(spirv_local_size_x(plan_fused, plan_fused_B) ==
          HK_AGX3_PLAN_FUSED_GROUP_SIZE);
   assert(spirv_local_size_x(plan_fused_pairs, plan_fused_pairs_B) ==
          HK_AGX3_PLAN_FUSED_GROUP_SIZE);
   assert(!hk_agx3_plan_barrier_needs_indirect(false, false));
   assert(!hk_agx3_plan_barrier_needs_indirect(true, false));
   assert(!hk_agx3_plan_barrier_needs_indirect(false, true));
   assert(hk_agx3_plan_barrier_needs_indirect(true, true));

   /* GEN1 refit scheduling policy: small/medium updates fuse every inner level
    * and envelope into one direct workgroup; larger updates fuse the top three
    * levels plus envelope and keep aligned prepare grids. */
   assert(hk_agx3_refit_fused_all(0));
   assert(hk_agx3_refit_fused_all(1));
   assert(hk_agx3_refit_fused_all(256));
   assert(hk_agx3_refit_fused_all(2048));
   assert(hk_agx3_refit_fused_all(HK_AGX3_REFIT_FUSED_MAX_LEAVES));
   assert(!hk_agx3_refit_fused_all(HK_AGX3_REFIT_FUSED_MAX_LEAVES + 1));
   assert(!hk_agx3_refit_fused_all(1u << 20));
   assert(hk_agx3_refit_top_levels(2048) == 16u);
   assert(hk_agx3_refit_top_levels(HK_AGX3_REFIT_FUSED_MAX_LEAVES) == 16u);
   assert(hk_agx3_refit_top_levels(HK_AGX3_REFIT_FUSED_MAX_LEAVES + 1) ==
          HK_AGX3_REFIT_TOP_LEVELS);
   assert(hk_agx3_refit_prepare_threads(2048, 4095, 0, false, false) ==
          HK_AGX3_REFIT_PREPARE_GROUP_SIZE);
   assert(hk_agx3_refit_prepare_threads(272, 543, 0, false, true) == 320u);
   assert(hk_agx3_refit_prepare_threads(65536, 131071, 0, false, false) ==
          HK_AGX3_REFIT_PREPARE_MAX_THREADS);
   assert(hk_agx3_refit_prepare_threads(1u << 20, (2u << 20) - 1, 1ull << 26,
                                        true, false) ==
          HK_AGX3_REFIT_COPY_MAX_THREADS);
   static const uint32_t sample_leaves[] = {0, 1, 17, 256, 2048, 8192, 65536};
   for (unsigned i = 0; i < sizeof(sample_leaves) / sizeof(sample_leaves[0]); ++i) {
      const uint32_t n = sample_leaves[i];
      for (unsigned copy = 0; copy < 2; ++copy) {
         for (unsigned inst = 0; inst < 2; ++inst) {
            const uint32_t t = hk_agx3_refit_prepare_threads(
               n, n ? 2 * n - 1 : 0, (uint64_t)n * 64, copy, inst);
            assert(t >= HK_AGX3_REFIT_PREPARE_GROUP_SIZE);
            assert(t % HK_AGX3_REFIT_PREPARE_GROUP_SIZE == 0);
         }
      }
   }

   /* A fused update's prepare has nothing of the leaf pass to wait for: no
    * arrival counters where the leaf ids are, and its state past them. */
   for (uint32_t leaves = 1; leaves <= 2 * HK_AGX3_REFIT_FUSED_MAX_LEAVES; ++leaves) {
      assert(hk_agx3_refit_orders_leaves_before_prepare(leaves) ==
             (leaves > HK_AGX3_REFIT_FUSED_MAX_LEAVES));
      struct hk_agx3_as_layout l;
      assert(hk_gen1_as_layout_init(leaves, &l));
      /* The runtime aligns the ids to 16 bytes, the driver its scratch to 8. */
      assert(l.nodes == 0 && l.state >= 8 + (uint64_t)leaves * sizeof(uint32_t));
   }

   /* Direct leaf-job refit dispatch sizing and single-geometry triangle fast
    * path predicates. */
   assert(hk_agx3_refit_direct_leaf_invocations(0) == 32u);
   assert(hk_agx3_refit_direct_leaf_invocations(1) == 32u);
   assert(hk_agx3_refit_direct_leaf_invocations(4) == 32u);
   assert(hk_agx3_refit_direct_leaf_invocations(5) == 64u);
   assert(hk_agx3_refit_direct_leaf_invocations(256) == 2048u);
   assert(hk_agx3_refit_direct_leaf_invocations(272) == 2176u);
   assert(hk_agx3_refit_direct_leaf_invocations(2048) == 16384u);
   assert(hk_agx3_refit_direct_leaf_invocations(8192) == 65536u);
   assert(hk_agx3_refit_uses_direct_triangles(true, true, 1, 2048, 2048));
   assert(hk_agx3_refit_uses_direct_triangles(true, true, 1, 8192, 8192));
   assert(!hk_agx3_refit_uses_direct_triangles(false, true, 1, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, false, 1, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 2, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 1, 1024, 2048));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 1, 0, 0));
   assert(hk_agx3_refit_uses_direct_triangles(true, true, 1, 8193, 8193));
   assert(hk_agx3_refit_uses_direct_triangles(true, true, 1, 1u << 20, 1u << 20));
   assert(!hk_agx3_refit_uses_direct_triangles(true, false, 1, 1u << 20, 1u << 20));
   assert(!hk_agx3_refit_uses_direct_triangles(false, true, 1, 1u << 20, 1u << 20));
   assert(!hk_agx3_refit_uses_direct_triangles(true, true, 1, (1u << 20) - 1, 1u << 20));
   /* A job per triangle at most, also for the largest structure. */
   assert(hk_agx3_refit_direct_leaf_invocations(1u << 20) == 8u << 20);
   {
      uint32_t leaves = 1u << 31;
      struct hk_agx3_as_layout l;
      while (!hk_gen1_as_layout_init(leaves, &l))
         leaves >>= 1;
      leaves *= 2; /* no more than this fits */
      assert(hk_agx3_refit_direct_leaf_invocations(leaves) == (uint64_t)leaves * 8);
   }
   static_assert(sizeof(struct hk_agx3_envelope_args) == 64,
                 "batched envelope task ABI");
   static_assert(sizeof(struct hk_agx3_envelope_batch_args) == 16,
                 "batched envelope push-constant ABI");
   static_assert(sizeof(struct hk_agx3_refit_args) == 152,
                 "batched refit-save task ABI");
   static_assert(sizeof(struct hk_agx3_refit_save_batch_args) == 24,
                 "batched refit-save push-constant ABI");
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 1, 2048, 2048));
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 4, 6000, 6000));
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 8, 8192, 8192));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, true, 0, 0, 0));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(false, true, 2, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, false, 2, 2048, 2048));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, true, 2, 1024, 2048));
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 2, 8193, 8193));
   assert(hk_agx3_refit_uses_direct_multi_triangles(true, true, 3, 1u << 20, 1u << 20));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, false, 3, 1u << 20, 1u << 20));
   assert(!hk_agx3_refit_uses_direct_multi_triangles(true, true, 3, 1u << 19, 1u << 20));
   /* Direct in-place triangle updates never need prepare at any tree size;
    * non-direct updates still run prepare. */
   assert(!hk_agx3_refit_needs_prepare(true, 1));
   assert(!hk_agx3_refit_needs_prepare(true, 8192));
   assert(!hk_agx3_refit_needs_prepare(true, 8193));
   assert(!hk_agx3_refit_needs_prepare(true, 1u << 20));
   assert(hk_agx3_refit_needs_prepare(false, 1));
   assert(hk_agx3_refit_needs_prepare(false, 1u << 20));
   /* Every multi-BLAS or multi-workgroup direct batch sizes its launch via
    * direct_grid; only a single tiny (<= 4-triangle, 1-WG) update skips it. */
   assert(!hk_agx3_refit_uses_direct_grid(0, 0));
   assert(!hk_agx3_refit_uses_direct_grid(1, 1));
   assert(hk_agx3_refit_uses_direct_grid(1, 2));
   assert(hk_agx3_refit_uses_direct_grid(1, 4096));
   assert(hk_agx3_refit_uses_direct_grid(2, 2));
   check_mixed_direct_refits();

   /* The layouts differ exactly where the formats do. */
   struct hk_agx3_as_layout g, m, g_no_qtb;
   assert(hk_gen1_as_layout_init(64, &g) && hk_agx3_as_layout_init(64, &m));
   assert(hk_gen1_as_layout_init_no_qtb(64, true, &g_no_qtb));
   assert(g.state == m.state && g.node_status == m.node_status);
   assert(g_no_qtb.encode_bytes == g.encode_bytes &&
          g_no_qtb.node_bound == g.node_bound &&
          g_no_qtb.slot_bound == 64u * 3u + 1u &&
          g_no_qtb.as_bytes < g.as_bytes);
   struct hk_agx3_as_layout g1;
   assert(hk_gen1_as_layout_init_no_qtb(1, true, &g1) && g1.slot_bound == 5u);
   assert(m.as_bytes == g.as_bytes + 16 + 1023);

   printf("hk_agx3_as_format: %u M5 and %u GEN1 chips, each with its own "
          "layout, encoder and refit\n", m5, gen1);
   /* G15 leaves: records at the child slot, chosen by the GPU generation;
    * every encoder that places leaf records has a records-first build. */
   check_leaf_slots(0);
   check_leaf_slots(1);
   check_gen1_mixed_node_layout();
   check_m5_qtb_layout();
   check_m5_root_bounds_words();
   check_m5_quantization_scale();
   check_gen1_root_fit_rounding();
   for (enum agx_chip chip = AGX_CHIP_G13G; chip <= AGX_CHIP_UNKNOWN; ++chip) {
      const bool expect_g15 =
         agx_chip_command_stream_generation(chip) == AGX_CS_GENERATION_G15;
      assert(hk_agx3_gen1_records_first(chip) == expect_g15);
   }
   const struct hk_gen1_leaf_programs *blocks_first = hk_gen1_leaf_programs(false);
   const struct hk_gen1_leaf_programs *records_first = hk_gen1_leaf_programs(true);
   size_t own_B;
   assert(blocks_first->node.code == hk_gen1_agx3_node_encoder_spirv(false, &own_B) &&
          blocks_first->node.size_B == own_B);
   assert(blocks_first->node_pairs.code == hk_gen1_agx3_node_encoder_spirv(true, &own_B) &&
          blocks_first->node_pairs.size_B == own_B);
   assert(blocks_first->refit_direct.code ==
             hk_gen1_agx3_refit_encode_direct_spirv(&own_B) &&
          blocks_first->refit_direct.size_B == own_B);
   check_program(&blocks_first->node, &records_first->node);
   check_program(&blocks_first->node_pairs, &records_first->node_pairs);
   check_program(&blocks_first->refit_encode, &records_first->refit_encode);
   check_program(&blocks_first->refit_encode_triangles,
                 &records_first->refit_encode_triangles);
   check_program(&blocks_first->refit_encode_triangles_batched,
                 &records_first->refit_encode_triangles_batched);
   check_program(&blocks_first->refit_direct, &records_first->refit_direct);
   check_program(&blocks_first->refit_direct_f32,
                 &records_first->refit_direct_f32);
   check_program(&blocks_first->refit_direct_f16,
                 &records_first->refit_direct_f16);
   for (unsigned m = 0; m < HK_AGX3_DIRECT_REFIT_MODE_COUNT; ++m) {
      for (unsigned n = m + 1; n < HK_AGX3_DIRECT_REFIT_MODE_COUNT; ++n) {
         assert(hk_gen1_direct_refit_program(blocks_first, m)->code !=
                hk_gen1_direct_refit_program(blocks_first, n)->code);
         assert(hk_gen1_direct_refit_program(records_first, m)->code !=
                hk_gen1_direct_refit_program(records_first, n)->code);
      }
   }
   check_gen1_direct_refit_compile();
   check_gen1_range_batch_leaf_compile();
   check_m5_static_envelopes();
   check_m5_updateable_hploc_config();
   check_agx3b_updateable_hploc_config();
   check_triangle_presplit_config();
   check_triangle_presplit_thin_axis_coverage();
   check_bvh_prewarm_override_and_specs();

   return 0;
}
