/* Copyright 2026 Aurora Silicon; SPDX-License-Identifier: MIT */

/* Several Gen1 ray queries of one thread that are active at the same time.
 *
 * All of them traverse in the storage of the thread, so a launch destroys what
 * an earlier traversal left there. These tests lower a shader, run the NIR on a
 * model of that storage and compare what the shader saw with the scene.
 */
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <tuple>
#include <vector>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_constant_expressions.h"
#include "compiler/spirv/spirv.h"

extern "C" {
#include "agx_compile.h"
#include "agx_nir.h"
#include "agx_nir_gen1_ray_query.h"
}

namespace {

constexpr uint64_t AS_VA = 0x10002000000ull;
constexpr uint64_t LOG_VA = 0x10003000000ull;
constexpr uint64_t INDEX_VA = 0x10004000000ull;
constexpr uint64_t LEAF_VA = 0x20000000000ull;
constexpr uint64_t NODE_VA = 0x30000000000ull;

constexpr uint32_t THREAD = 37;
constexpr uint32_t LANE = THREAD & 31;
constexpr uint32_t QUERY = 0x2f8000 + (THREAD >> 5) * 304 * 32;
constexpr uint32_t PAYLOAD = 0x8000 + THREAD * 32;
constexpr uint32_t LEVEL_PAYLOAD = PAYLOAD + 0x20000;
constexpr uint32_t LAUNCH_HEADER = 0x210000;
constexpr unsigned QUEUE_SIZE = 10;

struct Prim {
   float t;
   bool opaque, aabb;
   unsigned instance, leaf;
   bool paired, second;

   unsigned index() const { return leaf * 2 + second; }
};

/* In the order hardware finds them. */
using Scene = std::vector<Prim>;

struct Event {
   unsigned tag;
   std::array<uint32_t, 4> data;
};

/* One thread of a Gen1 core. There is one traversal, whichever query launched
 * it. It suspends when the queue is full and when it leaves an instance with
 * candidates, because the queue has one instance pointer. */
class Machine {
public:
   explicit Machine(std::vector<Scene> s) : scenes(std::move(s)), scs(0x310000) {}

   std::vector<Event> events;
   unsigned launches = 0;
   unsigned index = 0; /* What the shader reads at INDEX_VA. */

   void run(nir_shader *nir)
   {
      nir_function_impl *impl = nir_shader_get_entrypoint(nir);
      nir_index_ssa_defs(impl);
      defs.assign(impl->ssa_alloc, {});

      nir_block *prev = NULL, *block = nir_start_block(impl);
      for (unsigned steps = 0; block != impl->end_block; ++steps) {
         ASSERT_LT(steps, 1000000u) << "the shader does not end";
         run_phis(block, prev);
         nir_foreach_instr(instr, block) {
            run_instr(instr);
            if (::testing::Test::HasFatalFailure())
               return;
         }
         prev = block;
         nir_if *nif = nir_block_get_following_if(block);
         block = nif && !defs[nif->condition.ssa->index][0].b
            ? block->successors[1] : block->successors[0];
      }
   }

private:
   using Value = std::array<nir_const_value, NIR_MAX_VEC_COMPONENTS>;

   std::vector<Scene> scenes;
   std::vector<uint8_t> scs;
   std::vector<Value> defs;
   const Scene *scene = NULL;
   unsigned position = 0;

   uint32_t read(uint32_t address, unsigned bytes = 4)
   {
      uint32_t v = 0;
      EXPECT_LE(address + bytes, scs.size());
      if (address + bytes <= scs.size())
         memcpy(&v, &scs[address], bytes);
      return v;
   }

   void write(uint32_t address, uint32_t v, unsigned bytes = 4)
   {
      EXPECT_LE(address + bytes, scs.size());
      if (address + bytes <= scs.size())
         memcpy(&scs[address], &v, bytes);
   }

   void write_pointer(uint32_t address, uint64_t v)
   {
      write(address, v);
      write(address + 4, v >> 32, 2);
   }

   void traverse()
   {
      ASSERT_NE(scene, nullptr);
      const uint32_t qctrl = read(QUERY + LANE * 8);
      const uint32_t override = qctrl & 0xd800;
      const bool cull_no_opaque = qctrl & (2u << 17);
      const bool first_hit = read(PAYLOAD + 28) & (1u << 16);
      uint32_t control = read(QUERY + 1792 + LANE * 4);
      EXPECT_EQ(control & 0x1e00001, 0u) << "the queue was not reset";

      unsigned count = 0;
      for (; position < scene->size(); ++position) {
         const Prim &p = (*scene)[position];
         const uint64_t node = NODE_VA + p.instance * 128;
         const bool opaque =
            !p.aabb && (override == 0x4800 || (p.opaque && override != 0x9000));

         if (count && (*scene)[position - 1].instance != p.instance) {
            control |= 1;
            break;
         }
         if (p.t > uif(read(PAYLOAD + 24)))
            continue;
         if (cull_no_opaque && !opaque && !p.opaque)
            continue;
         if (opaque) {
            write(QUERY + 256 + LANE * 8, p.index() | 1u << 30);
            write(QUERY + 260 + LANE * 8, 0);
            write_pointer(QUERY + 8960 + LANE * 6, node);
            write((first_hit ? LEVEL_PAYLOAD : PAYLOAD) + 24, fui(p.t));
            if (first_hit) {
               position = scene->size();
               break;
            }
            continue;
         }
         if (count == QUEUE_SIZE) {
            control |= 1;
            break;
         }
         const uint64_t leaf = LEAF_VA + p.leaf * 64;
         const uint32_t type = p.aabb ? 5 : p.paired ? 1 : 0;
         const uint32_t record = QUERY + 1920 + LANE * 200 + count++ * 20;
         write(record, leaf);
         write(record + 4,
               leaf >> 32 | (type << 11 | (uint32_t)p.second << 10) << 16);
         write(record + 8, p.aabb ? fui(p.t) : 0);
         write(record + 16, p.aabb ? 0 : fui(p.t));
         write_pointer(QUERY + 9152 + LANE * 6, node);
      }
      write(QUERY + 1792 + LANE * 4, control | count << 21);
   }

   uint32_t read_global(uint64_t address)
   {
      if (address >= NODE_VA) {
         const uint64_t offset = address - NODE_VA;
         return offset % 128 == 100 ? offset / 128 : 0;
      }
      if (address >= LEAF_VA) {
         const uint64_t offset = address - LEAF_VA, field = offset % 64;
         return field == 28 || field == 52 ? offset / 64 * 2
              : field == 56 ? offset / 64 * 2 + 1 : 0;
      }
      return address == INDEX_VA ? index : 0;
   }

   uint64_t uint_src(const nir_src &src, unsigned comp = 0)
   {
      return nir_const_value_as_uint(defs[src.ssa->index][comp],
                                     src.ssa->bit_size);
   }

   void run_phis(nir_block *block, nir_block *prev)
   {
      std::vector<std::pair<unsigned, Value>> values;
      nir_foreach_phi(phi, block) {
         nir_phi_src *src = nir_phi_get_src_from_block(phi, prev);
         ASSERT_NE(src, nullptr);
         values.push_back({phi->def.index, defs[src->src.ssa->index]});
      }
      for (const auto &v : values)
         defs[v.first] = v.second;
   }

   void run_alu(nir_alu_instr *alu)
   {
      const nir_op_info &info = nir_op_infos[alu->op];
      nir_const_value src[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *srcs[NIR_ALU_MAX_INPUTS];
      unsigned bit_size = nir_alu_type_get_type_size(info.output_type)
         ? 0 : alu->def.bit_size;
      for (unsigned i = 0; i < info.num_inputs; ++i) {
         if (!bit_size && !nir_alu_type_get_type_size(info.input_types[i]))
            bit_size = alu->src[i].src.ssa->bit_size;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, i); ++c)
            src[i][c] = defs[alu->src[i].src.ssa->index][alu->src[i].swizzle[c]];
         srcs[i] = src[i];
      }
      nir_component_mask_t poison = 0;
      nir_eval_const_opcode(alu->op, defs[alu->def.index].data(), &poison,
                            alu->def.num_components, bit_size ? bit_size : 32,
                            srcs, 0);
   }

   /* The SCS address of a load or a store whose address starts at source `s`. */
   uint32_t scs_address(nir_intrinsic_instr *intr, unsigned s)
   {
      switch (intr->intrinsic) {
      case nir_intrinsic_load_scs_agx:
      case nir_intrinsic_store_scs_agx:
         return nir_intrinsic_base(intr);
      case nir_intrinsic_load_scs_base_agx:
      case nir_intrinsic_store_scs_base_agx:
         return uint_src(intr->src[s]) + nir_intrinsic_base(intr);
      default:
         return uint_src(intr->src[s]) + nir_intrinsic_base(intr) +
                (uint_src(intr->src[s + 1]) << nir_intrinsic_component(intr));
      }
   }

   static unsigned scs_bytes(nir_intrinsic_instr *intr, unsigned bit_size)
   {
      return nir_intrinsic_has_format(intr) &&
             nir_intrinsic_format(intr) == PIPE_FORMAT_R8_UINT ? 1 : bit_size / 8;
   }

   void run_intrinsic(nir_intrinsic_instr *intr)
   {
      Value none = {};
      Value &def = nir_intrinsic_infos[intr->intrinsic].has_dest
         ? defs[intr->def.index] : none;

      switch (intr->intrinsic) {
      case nir_intrinsic_load_preamble: {
         const unsigned base = nir_intrinsic_base(intr);
         def[0] = nir_const_value_for_raw_uint(
            base == 116 ? 0x6000 : base == 118 ? 0x8000 : base == 128 ? 0x100 : 0,
            intr->def.bit_size);
         break;
      }
      case nir_intrinsic_load_scs_thread_index_agx:
         def[0] = nir_const_value_for_raw_uint(THREAD, intr->def.bit_size);
         break;
      case nir_intrinsic_load_active_subgroup_invocation_agx:
         def[0] = nir_const_value_for_raw_uint(0, intr->def.bit_size);
         break;
      case nir_intrinsic_load_scs_agx:
      case nir_intrinsic_load_scs_base_agx:
      case nir_intrinsic_load_scs_indexed_agx:
      case nir_intrinsic_load_scs_uniform_agx: {
         if (nir_intrinsic_has_flags(intr) &&
             (nir_intrinsic_flags(intr) & AGX_NIR_SCS_TOUCH))
            break;
         const uint32_t address = scs_address(intr, 0);
         const unsigned bytes = scs_bytes(intr, intr->def.bit_size);
         for (unsigned c = 0; c < intr->def.num_components; ++c)
            def[c] = nir_const_value_for_raw_uint(
               read(address + c * bytes, bytes), intr->def.bit_size);
         break;
      }
      case nir_intrinsic_store_scs_agx:
      case nir_intrinsic_store_scs_base_agx:
      case nir_intrinsic_store_scs_indexed_agx:
      case nir_intrinsic_store_scs_uniform_agx: {
         const uint32_t address = scs_address(intr, 1);
         const unsigned bytes = scs_bytes(intr, nir_src_bit_size(intr->src[0]));
         for (unsigned c = 0; c < nir_src_num_components(intr->src[0]); ++c)
            write(address + c * bytes, uint_src(intr->src[0], c), bytes);
         break;
      }
      case nir_intrinsic_load_global:
      case nir_intrinsic_load_global_constant: {
         const uint64_t address = uint_src(intr->src[0]);
         const unsigned bytes = intr->def.bit_size / 8;
         for (unsigned c = 0; c < intr->def.num_components; ++c) {
            uint64_t v = read_global(address + c * bytes);
            if (bytes == 8)
               v |= (uint64_t)read_global(address + c * bytes + 4) << 32;
            def[c] = nir_const_value_for_raw_uint(v, intr->def.bit_size);
         }
         break;
      }
      case nir_intrinsic_store_global: {
         Event e = {(unsigned)(uint_src(intr->src[1]) - LOG_VA) / 16, {}};
         for (unsigned c = 0; c < nir_src_num_components(intr->src[0]); ++c)
            e.data[c] = uint_src(intr->src[0], c);
         events.push_back(e);
         break;
      }
      case nir_intrinsic_intersect_ray_gen1_agx: {
         EXPECT_EQ(uint_src(intr->src[2]), THREAD + LAUNCH_HEADER);
         const unsigned which = uif(read(PAYLOAD));
         ASSERT_LT(which, scenes.size());
         scene = &scenes[which];
         position = 0;
         launches++;
         traverse();
         break;
      }
      case nir_intrinsic_continue_ray_gen1_agx:
         ASSERT_EQ(nir_intrinsic_base(intr), 1) << "nothing was left pending";
         traverse();
         break;
      default:
         FAIL() << "no model of " << nir_intrinsic_infos[intr->intrinsic].name;
      }
   }

   void run_instr(nir_instr *instr)
   {
      switch (instr->type) {
      case nir_instr_type_alu:
         run_alu(nir_instr_as_alu(instr));
         break;
      case nir_instr_type_load_const: {
         nir_load_const_instr *lc = nir_instr_as_load_const(instr);
         std::copy_n(lc->value, lc->def.num_components,
                     defs[lc->def.index].begin());
         break;
      }
      case nir_instr_type_intrinsic:
         run_intrinsic(nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_undef:
      case nir_instr_type_phi:
      case nir_instr_type_jump:
         break;
      default:
         FAIL() << "unexpected instruction type " << instr->type;
      }
   }
};

constexpr unsigned BEHIND_HIT = 99;

enum Tag {
   Q_CANDIDATE,
   Q_COMMITTED,
   R_CANDIDATE,
   R_COMMITTED,
   R_START,
};

class Gen1RqOverlap : public ::testing::Test {
protected:
   nir_builder b;

   void SetUp() override
   {
      glsl_type_singleton_init_or_ref();
      b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, &agx_nir_options,
                                         "Gen1 overlapping ray queries");
      b.shader->info.workgroup_size[0] = 64;
      b.shader->info.workgroup_size[1] = b.shader->info.workgroup_size[2] = 1;
   }

   void TearDown() override
   {
      ralloc_free(b.shader);
      glsl_type_singleton_decref();
   }

   nir_variable *variable(const glsl_type *type = glsl_uint64_t_type())
   {
      nir_variable *v = nir_local_variable_create(b.impl, type, "query");
      v->data.ray_query = true;
      b.shader->info.ray_queries +=
         glsl_type_is_array(type) ? glsl_get_length(type) : 1;
      return v;
   }

   nir_def *query() { return &nir_build_deref_var(&b, variable())->def; }

   nir_def *element(nir_variable *array, nir_def *index)
   {
      return &nir_build_deref_array(&b, nir_build_deref_var(&b, array), index)->def;
   }

   /* The origin of a ray picks the scene. */
   void initialize(nir_def *q, unsigned scene, uint32_t flags = 0)
   {
      nir_rq_initialize(&b, q, nir_imm_int64(&b, AS_VA), nir_imm_int(&b, flags),
                        nir_imm_int(&b, 255), nir_imm_vec3(&b, scene, 0, 0),
                        nir_imm_float(&b, 0), nir_imm_vec3(&b, 0, 0, 1),
                        nir_imm_float(&b, 100));
   }

   nir_def *load(nir_def *q, nir_ray_query_value value, bool committed)
   {
      return nir_rq_load(&b, 1, 32, q, .ray_query_value = value,
                         .committed = committed);
   }

   void log(unsigned tag, nir_def *q, bool committed)
   {
      nir_def *t = load(q, nir_ray_query_value_intersection_t, committed);
      nir_def *type = load(q, nir_ray_query_value_intersection_type, committed);
      /* No candidate may be behind the committed hit. */
      if (!committed)
         type = nir_bcsel(&b,
            nir_flt(&b, load(q, nir_ray_query_value_intersection_t, true), t),
            nir_imm_int(&b, BEHIND_HIT), type);
      nir_def *v = nir_vec4(&b, type, t,
         load(q, nir_ray_query_value_intersection_primitive_index, committed),
         load(q, nir_ray_query_value_intersection_instance_id, committed));
      nir_store_global(&b, v, nir_imm_int64(&b, LOG_VA + tag * 16));
   }

   static bool accepts(unsigned index) { return index % 8 >= 6; }

   /* The body of a proceed loop: accept some of the candidates. */
   void candidate(unsigned tag, nir_def *q)
   {
      log(tag, q, false);
      nir_def *index =
         load(q, nir_ray_query_value_intersection_primitive_index, false);
      nir_push_if(&b, nir_uge_imm(&b, nir_iand_imm(&b, index, 7), 6));
      nir_push_if(&b, nir_ieq_imm(&b,
         load(q, nir_ray_query_value_intersection_type, false),
         SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionAABBKHR));
      nir_rq_generate_intersection(&b, q, nir_fadd_imm(&b,
         load(q, nir_ray_query_value_intersection_t, false), 0.25));
      nir_push_else(&b, NULL);
      nir_rq_confirm_intersection(&b, q);
      nir_pop_if(&b, NULL);
      nir_pop_if(&b, NULL);
   }

   void triangle_alpha_test(nir_def *q)
   {
      nir_def *is_tri = nir_ieq_imm(&b,
         load(q, nir_ray_query_value_intersection_type, false),
         SpvRayQueryCandidateIntersectionTypeRayQueryCandidateIntersectionTriangleKHR);
      nir_def *index =
         load(q, nir_ray_query_value_intersection_primitive_index, false);
      nir_def *pass = nir_uge_imm(&b, nir_iand_imm(&b, index, 7), 6);
      nir_push_if(&b, nir_iand(&b, is_tri, pass));
      nir_rq_confirm_intersection(&b, q);
      nir_pop_if(&b, NULL);
   }

   void loop(const std::function<nir_def *()> &proceed,
             const std::function<void()> &body)
   {
      nir_push_loop(&b);
      nir_break_if(&b, nir_inot(&b, proceed()));
      body();
      nir_pop_loop(&b, NULL);
   }

   void run_to_end(unsigned tag, nir_def *q, const std::function<void()> &then = {})
   {
      loop([&] { return nir_rq_proceed(&b, 1, q); }, [&] {
         candidate(tag, q);
         if (then)
            then();
      });
   }

   void trace_r(nir_def *r, uint32_t flags = 0)
   {
      nir_store_global(&b, nir_imm_int(&b, 0),
                       nir_imm_int64(&b, LOG_VA + R_START * 16));
      initialize(r, 1, flags);
      run_to_end(R_CANDIDATE, r);
      log(R_COMMITTED, r, true);
   }

   /* `r` inside the proceed loop of `q`. */
   void build_nested(nir_def *q, nir_def *r, uint32_t flags = 0)
   {
      initialize(q, 0, flags);
      run_to_end(Q_CANDIDATE, q, [&] { trace_r(r); });
      log(Q_COMMITTED, q, true);
   }

   void lower(bool opt_candidate_type = false)
   {
      struct agx_gen1_ray_query_layout layout = {};
      layout.payload_uniform = 118;
      layout.bvh_uniform = 96;
      layout.status_uniform = 128;
      layout.instance_traversal = true;
      layout.candidates = true;
      layout.launch_header = LAUNCH_HEADER;
      nir_validate_shader(b.shader, "before lowering");
      if (opt_candidate_type)
         NIR_PASS(_, b.shader, agx_nir_opt_gen1_candidate_type);
      ASSERT_TRUE(agx_nir_lower_gen1_ray_query(b.shader, &layout));
      nir_validate_shader(b.shader, "after lowering");
      /* The model has no variables. */
      NIR_PASS(_, b.shader, nir_lower_indirect_derefs_to_if_else_trees,
               nir_var_function_temp, UINT32_MAX);
      NIR_PASS(_, b.shader, nir_lower_vars_to_ssa);
      NIR_PASS(_, b.shader, nir_opt_dce);
   }

   static Scene random_scene(std::mt19937 &rng)
   {
      auto below = [&](unsigned n) { return (unsigned)(rng() % n); };
      Scene scene;
      const unsigned instances = below(5);
      for (unsigned i = 0; i < instances; ++i) {
         /* Now and then more than one queue of candidates. */
         const unsigned prims = below(4) ? below(6) : below(28);
         for (unsigned l = 0; l < prims; ++l) {
            Prim p = {};
            /* Few distances, so that some are the same. */
            p.t = 1 + below(40) * 0.5f;
            p.opaque = !below(6);
            p.aabb = !below(3);
            p.instance = i;
            p.leaf = l;
            p.paired = !p.aabb && below(2);
            p.second = p.paired && below(2);
            scene.push_back(p);
            /* The other triangle of the pair at the same distance. */
            if (p.paired && !p.second && below(2)) {
               p.second = true;
               scene.push_back(p);
            }
         }
      }
      return scene;
   }

   /* Check one complete query. `events` are its candidates in the order the
    * shader saw them. */
   static void check(const Scene &scene, const std::vector<Event> &events,
                     const Event &committed, bool first_hit = false,
                     bool opaque_skip_aabbs = false)
   {
      using Id = std::tuple<unsigned, unsigned>;
      std::map<Id, const Prim *> prims;
      std::set<float> hits;
      for (const Prim &p : scene) {
         prims[Id(p.instance, p.index())] = &p;
         if (opaque_skip_aabbs) {
            if (!p.aabb)
               hits.insert(p.t);
         } else if (p.aabb ? accepts(p.index()) : p.opaque || accepts(p.index())) {
            hits.insert(p.t + (p.aabb ? 0.25f : 0));
         }
      }

      std::set<Id> seen;
      for (const Event &e : events) {
         const Id id(e.data[3], e.data[2]);
         ASSERT_TRUE(prims.count(id)) << "not in this scene";
         const Prim &p = *prims[id];
         EXPECT_TRUE(p.aabb || !p.opaque);
         EXPECT_EQ(e.data[0], p.aabb ? 1u : 0u);
         EXPECT_EQ(uif(e.data[1]), p.t);
         EXPECT_TRUE(seen.insert(id).second) << "candidate seen twice";
      }

      ASSERT_EQ(committed.data[0] != 0, !hits.empty());
      const float t = hits.empty() ? 100 : uif(committed.data[1]);
      if (first_hit) {
         EXPECT_TRUE(hits.empty() || hits.count(t));
         return;
      }
      if (!hits.empty()) {
         EXPECT_EQ(t, *hits.begin());
      }
      if (opaque_skip_aabbs) {
         EXPECT_TRUE(events.empty());
         if (!hits.empty()) {
            const Id id(committed.data[3], committed.data[2]);
            ASSERT_TRUE(prims.count(id)) << "committed hit not in this scene";
            const Prim &p = *prims[id];
            EXPECT_FALSE(p.aabb);
            EXPECT_EQ(p.t, *hits.begin());
         }
         return;
      }
      for (const auto &entry : prims) {
         const Prim &p = *entry.second;
         if ((p.aabb || !p.opaque) && p.t < t) {
            EXPECT_TRUE(seen.count(entry.first)) << "lost a candidate at " << p.t;
         }
      }
   }

   static std::vector<Event> with_tag(const std::vector<Event> &events,
                                      unsigned tag)
   {
      std::vector<Event> out;
      for (const Event &e : events) {
         if (e.tag == tag)
            out.push_back(e);
      }
      return out;
   }

   struct Launches {
      unsigned total, q_proceeds, r_inits;
   };

   /* Run the lowered shader on random scenes and check every query. */
   void run(const std::function<void(const Launches &)> &check_launches = {},
            bool first_hit = false, unsigned index = 0,
            bool r_opaque_skip_aabbs = false)
   {
      std::mt19937 rng(3793);
      for (unsigned i = 0; i < 150; ++i) {
         SCOPED_TRACE(i);
         const Scene q_scene = random_scene(rng), r_scene = random_scene(rng);
         Machine machine({q_scene, r_scene});
         machine.index = index;
         machine.run(b.shader);
         ASSERT_FALSE(HasFatalFailure());

         const auto q = with_tag(machine.events, Q_CANDIDATE);
         const auto committed = with_tag(machine.events, Q_COMMITTED);
         ASSERT_EQ(committed.size(), 1u);
         check(q_scene, q, committed[0], first_hit);

         /* `r` may run any number of times. */
         std::vector<Event> r;
         unsigned r_inits = 0;
         for (const Event &e : machine.events) {
            if (e.tag == R_START) {
               r_inits++;
               r.clear();
            } else if (e.tag == R_CANDIDATE) {
               r.push_back(e);
            } else if (e.tag == R_COMMITTED) {
               check(r_scene, r, e, false, r_opaque_skip_aabbs);
            }
         }
         if (check_launches)
            check_launches({machine.launches, (unsigned)q.size() + 1, r_inits});
         ASSERT_FALSE(HasFailure());
      }
   }

   void compile()
   {
      agx_preprocess_nir(b.shader);
      struct agx_shader_key key = {};
      key.dev.chip = AGX_CHIP_G17P;
      key.dev.encoding = AGX_ISA_ENCODING_AGX3B;
      key.no_preamble = true;
      key.has_scratch = true;
      struct agx_shader_part part = {};
      EXPECT_TRUE(agx_compile_shader_nir(b.shader, &key, &part));
      EXPECT_TRUE(part.info.uses_ray_traversal);
      free(part.binary);
   }
};

/* One launch for each initialize: nothing is traced twice. */
void
launched_once(unsigned total, unsigned inits)
{
   EXPECT_EQ(total, inits);
}

} /* namespace */

TEST_F(Gen1RqOverlap, NestedInProceedLoop)
{
   nir_def *q = query(), *r = query();
   build_nested(q, r);
   lower();
   run([](const Launches &l) {
      /* Only the outer query traces again. */
      EXPECT_LE(l.total, l.q_proceeds + l.r_inits);
   });
   compile();
}

TEST_F(Gen1RqOverlap, NestedTerminateOnFirstHit)
{
   nir_def *q = query(), *r = query();
   build_nested(q, r, SpvRayFlagsTerminateOnFirstHitKHRMask);
   lower();
   run({}, true);
}

/* A shadow ray that finishes in its launch destroys the outer query's state
 * just as well. */
TEST_F(Gen1RqOverlap, NestedOpaqueQuery)
{
   nir_def *q = query(), *r = query();
   initialize(q, 0);
   run_to_end(Q_CANDIDATE, q, [&] {
      initialize(r, 1, SpvRayFlagsOpaqueKHRMask |
                       SpvRayFlagsTerminateOnFirstHitKHRMask);
      loop([&] { return nir_rq_proceed(&b, 1, r); }, [] {});
      nir_store_global(&b,
         load(r, nir_ray_query_value_intersection_type, true),
         nir_imm_int64(&b, LOG_VA + R_START * 16));
   });
   log(Q_COMMITTED, q, true);
   lower();
   run([](const Launches &l) {
      EXPECT_LE(l.total, l.q_proceeds + l.r_inits);
   });
}

TEST_F(Gen1RqOverlap, TakingTurns)
{
   nir_def *q = query(), *r = query();
   nir_store_global(&b, nir_imm_int(&b, 0),
                    nir_imm_int64(&b, LOG_VA + R_START * 16));
   initialize(q, 0);
   initialize(r, 1);
   nir_push_loop(&b);
   nir_def *more_q = nir_rq_proceed(&b, 1, q);
   nir_push_if(&b, more_q);
   candidate(Q_CANDIDATE, q);
   nir_pop_if(&b, NULL);
   nir_def *more_r = nir_rq_proceed(&b, 1, r);
   nir_push_if(&b, more_r);
   candidate(R_CANDIDATE, r);
   nir_pop_if(&b, NULL);
   nir_break_if(&b, nir_inot(&b, nir_ior(&b, more_q, more_r)));
   nir_pop_loop(&b, NULL);
   log(Q_COMMITTED, q, true);
   log(R_COMMITTED, r, true);
   lower();
   run();
   compile();
}

/* A finished Opaque|SkipAABBs query whose triangle candidate branch is folded
 * away does not trace on later Proceeds. Another query tracing in between
 * overwrites SCS, so committed hit fields must not be loaded late. */
TEST_F(Gen1RqOverlap, TakingTurnsWithOpaqueSkipAABBs)
{
   nir_def *q = query(), *r = query();
   nir_store_global(&b, nir_imm_int(&b, 0),
                    nir_imm_int64(&b, LOG_VA + R_START * 16));
   initialize(q, 0);
   initialize(r, 1, SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask);
   nir_push_loop(&b);
   nir_def *more_q = nir_rq_proceed(&b, 1, q);
   nir_push_if(&b, more_q);
   candidate(Q_CANDIDATE, q);
   nir_pop_if(&b, NULL);
   nir_def *more_r = nir_rq_proceed(&b, 1, r);
   nir_push_if(&b, more_r);
   triangle_alpha_test(r);
   nir_pop_if(&b, NULL);
   nir_break_if(&b, nir_inot(&b, nir_ior(&b, more_q, more_r)));
   nir_pop_loop(&b, NULL);
   log(Q_COMMITTED, q, true);
   log(R_COMMITTED, r, true);
   lower(true);
   run({}, false, 0, true);
   compile();
}

TEST_F(Gen1RqOverlap, FinishedOpaqueProceedsAfterOtherQuery)
{
   nir_def *q = query(), *r = query();
   nir_store_global(&b, nir_imm_int(&b, 0),
                    nir_imm_int64(&b, LOG_VA + R_START * 16));
   initialize(q, 0);
   initialize(r, 1, SpvRayFlagsOpaqueKHRMask | SpvRayFlagsSkipAABBsKHRMask);
   nir_push_if(&b, nir_rq_proceed(&b, 1, r));
   triangle_alpha_test(r);
   nir_pop_if(&b, NULL);
   run_to_end(Q_CANDIDATE, q);
   loop([&] { return nir_rq_proceed(&b, 1, r); }, [&] {
      triangle_alpha_test(r);
   });
   log(Q_COMMITTED, q, true);
   log(R_COMMITTED, r, true);
   lower(true);
   run({}, false, 0, true);
   compile();
}

TEST_F(Gen1RqOverlap, NestedElementsOfAnArray)
{
   nir_variable *array = variable(glsl_array_type(glsl_uint64_t_type(), 2, 0));
   build_nested(element(array, nir_imm_int(&b, 0)),
                element(array, nir_imm_int(&b, 1)));
   lower();
   run();
}

TEST_F(Gen1RqOverlap, NestedElementsWithDynamicIndex)
{
   nir_variable *array = variable(glsl_array_type(glsl_uint64_t_type(), 2, 0));
   nir_def *index = nir_load_global(&b, 1, 32, nir_imm_int64(&b, INDEX_VA));
   build_nested(element(array, index),
                element(array, nir_isub_imm(&b, 1, index)));
   lower();
   run({}, false, 0);
   run({}, false, 1);
}

/* The queries below do not overlap, so none of them may trace again. */

TEST_F(Gen1RqOverlap, SequentialLaunchesOnce)
{
   nir_def *q = query(), *r = query();
   nir_variable *i = nir_local_variable_create(b.impl, glsl_uint_type(), "i");
   nir_store_var(&b, i, nir_imm_int(&b, 0), 1);
   trace_r(r);
   initialize(q, 0);
   run_to_end(Q_CANDIDATE, q);
   log(Q_COMMITTED, q, true);
   /* And in a loop, where each one runs after the other as well. */
   nir_push_loop(&b);
   nir_def *n = nir_load_var(&b, i);
   nir_break_if(&b, nir_uge_imm(&b, n, 2));
   nir_store_var(&b, i, nir_iadd_imm(&b, n, 1), 1);
   trace_r(r);
   trace_r(q);
   nir_pop_loop(&b, NULL);
   lower();
   run([](const Launches &l) { launched_once(l.total, 1 + l.r_inits); });
}

TEST_F(Gen1RqOverlap, SequentialElementsLaunchOnce)
{
   nir_variable *array = variable(glsl_array_type(glsl_uint64_t_type(), 2, 0));
   nir_def *q = element(array, nir_imm_int(&b, 0));
   initialize(q, 0);
   run_to_end(Q_CANDIDATE, q);
   log(Q_COMMITTED, q, true);
   trace_r(element(array, nir_imm_int(&b, 1)));
   lower();
   run([](const Launches &l) { launched_once(l.total, 1 + l.r_inits); });
}

TEST_F(Gen1RqOverlap, TerminatedQueryLaunchesOnce)
{
   nir_def *q = query(), *r = query();
   initialize(q, 0);
   loop([&] { return nir_rq_proceed(&b, 1, q); }, [&] {
      nir_def *index =
         load(q, nir_ray_query_value_intersection_primitive_index, false);
      nir_push_if(&b, nir_ieq_imm(&b, nir_iand_imm(&b, index, 7), 6));
      nir_rq_terminate(&b, q);
      trace_r(r);
      nir_pop_if(&b, NULL);
   });
   /* Not the point here, but run() wants one. */
   initialize(q, 0);
   run_to_end(Q_CANDIDATE, q);
   log(Q_COMMITTED, q, true);
   lower();
   run([](const Launches &l) { launched_once(l.total, 2 + l.r_inits); });
}
