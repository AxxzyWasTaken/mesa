/*
 * Copyright 2026 Aurora Silicon contributors
 * SPDX-License-Identifier: MIT
 */

#pragma once

#include <map>
#include <string.h>
#include <vector>
#include "compiler/nir/nir.h"
#include "compiler/nir/nir_constant_expressions.h"

/* Runs one workgroup of a small compute shader, and checks what it does to
 * shared memory.
 *
 * Each invocation runs up to the next workgroup barrier by itself. Between two
 * barriers nothing orders the invocations, so two of them accessing the same
 * byte is a race if one changes it. That finds every race the shader has with
 * this input, whatever order the hardware would run it in, and without any the
 * result is the same in every order.
 */
struct workgroup_interp {
   nir_shader *shader;
   unsigned invocations;

   /* Stores to global memory, by address */
   std::map<uint64_t, uint32_t> global;
   std::vector<uint8_t> shared;

   bool race = false;
   /* Out of bounds, stuck at different barriers, or something the interpreter
    * does not know
    */
   bool error = false;
   unsigned barriers = 0;

   workgroup_interp(nir_shader *s) : shader(s)
   {
      invocations = nir_static_workgroup_size(s);
      /* Leave room to tell loads of data that was never stored. */
      shared.assign(s->info.shared_size, 0xa5);
      accesses.resize(s->info.shared_size);
      threads.resize(invocations);

      nir_function_impl *impl = nir_shader_get_entrypoint(s);
      nir_index_ssa_defs(impl);
      for (unsigned i = 0; i < invocations; ++i) {
         threads[i].defs.resize(impl->ssa_alloc);
         threads[i].block = nir_start_block(impl);
         threads[i].instr = nir_block_first_instr(threads[i].block);
      }

      run();
   }

 private:
   typedef std::vector<nir_const_value> value;

   struct thread {
      std::vector<value> defs;
      nir_block *block, *pred = NULL;
      nir_instr *instr;
      bool done = false;
   };

   struct access {
      /* One more than the invocation, 0 for none, and -1 for several */
      int reader = 0, writer = 0;
   };

   std::vector<thread> threads;
   std::vector<access> accesses;
   unsigned steps = 0;

   void run()
   {
      while (!error) {
         nir_instr *at = NULL;
         unsigned waiting = 0;

         for (unsigned i = 0; i < invocations && !error; ++i) {
            run_to_barrier(i);
            if (threads[i].done)
               continue;
            if (waiting++ == 0)
               at = threads[i].instr;
            error |= at != threads[i].instr;
         }

         if (!waiting)
            return;

         error |= waiting != invocations;
         accesses.assign(accesses.size(), access());
         barriers++;
         for (thread &t : threads)
            t.instr = nir_instr_next(t.instr);
      }
   }

   uint64_t get(const thread &t, nir_src src, unsigned comp = 0)
   {
      return nir_const_value_as_uint(t.defs[src.ssa->index][comp],
                                     src.ssa->bit_size);
   }

   void set(thread &t, nir_def *def, unsigned comp, uint64_t v)
   {
      t.defs[def->index].resize(def->num_components);
      t.defs[def->index][comp] = nir_const_value_for_raw_uint(v, def->bit_size);
   }

   void access_shared(unsigned i, uint64_t offset, unsigned bytes, uint8_t *data,
                      bool store)
   {
      if (offset + bytes > shared.size()) {
         error = true;
         memset(data, 0, store ? 0 : bytes);
         return;
      }

      for (unsigned b = 0; b < bytes; ++b) {
         access &a = accesses[offset + b];
         const int self = i + 1;

         if (store) {
            /* Storing the same value twice is fine. */
            race |= a.reader && a.reader != self;
            race |= a.writer && a.writer != self &&
                    shared[offset + b] != data[b];
            a.writer = a.writer && a.writer != self ? -1 : self;
            shared[offset + b] = data[b];
         } else {
            race |= a.writer && a.writer != self;
            a.reader = a.reader && a.reader != self ? -1 : self;
            data[b] = shared[offset + b];
         }
      }
   }

   void run_alu(thread &t, nir_alu_instr *alu)
   {
      const nir_op_info *info = &nir_op_infos[alu->op];
      nir_const_value srcs[NIR_ALU_MAX_INPUTS][NIR_MAX_VEC_COMPONENTS];
      nir_const_value *ptrs[NIR_ALU_MAX_INPUTS];
      unsigned bit_size = 0;

      if (!nir_alu_type_get_type_size(info->output_type))
         bit_size = alu->def.bit_size;

      for (unsigned s = 0; s < info->num_inputs; ++s) {
         ptrs[s] = srcs[s];
         if (!bit_size && !nir_alu_type_get_type_size(info->input_types[s]))
            bit_size = alu->src[s].src.ssa->bit_size;
         for (unsigned c = 0; c < nir_ssa_alu_instr_src_components(alu, s); ++c)
            srcs[s][c] =
               t.defs[alu->src[s].src.ssa->index][alu->src[s].swizzle[c]];
      }

      nir_const_value dest[NIR_MAX_VEC_COMPONENTS] = {};
      nir_eval_const_opcode(alu->op, dest, NULL, alu->def.num_components,
                            bit_size ? bit_size : 32, ptrs, 0);
      t.defs[alu->def.index].assign(dest, dest + alu->def.num_components);
   }

   void run_intrinsic(unsigned i, nir_intrinsic_instr *intr)
   {
      const uint16_t *size = shader->info.workgroup_size;
      thread &t = threads[i];

      switch (intr->intrinsic) {
      case nir_intrinsic_load_subgroup_id:
         set(t, &intr->def, 0, i / 32);
         break;
      case nir_intrinsic_load_subgroup_invocation:
         set(t, &intr->def, 0, i % 32);
         break;
      case nir_intrinsic_elect:
         /* Elsewhere it takes to know who else is there. */
         error |= intr->instr.block->cf_node.parent->type !=
                  nir_cf_node_function;
         set(t, &intr->def, 0, i % 32 == 0);
         break;
      case nir_intrinsic_load_local_invocation_index:
         set(t, &intr->def, 0, i);
         break;
      case nir_intrinsic_load_local_invocation_id:
         set(t, &intr->def, 0, i % size[0]);
         set(t, &intr->def, 1, i / size[0] % size[1]);
         set(t, &intr->def, 2, i / (size[0] * size[1]));
         break;
      case nir_intrinsic_load_preamble:
         for (unsigned c = 0; c < intr->def.num_components; ++c)
            set(t, &intr->def, c, 0x10000 * (nir_intrinsic_base(intr) + 1));
         break;
      case nir_intrinsic_load_global:
         for (unsigned c = 0; c < intr->def.num_components; ++c)
            set(t, &intr->def, c, get(t, intr->src[0]) * 7 + c);
         break;
      case nir_intrinsic_store_global:
         for (unsigned c = 0; c < nir_src_num_components(intr->src[0]); ++c) {
            if (nir_intrinsic_write_mask(intr) & BITFIELD_BIT(c))
               global[get(t, intr->src[1]) + c * 4] = get(t, intr->src[0], c);
         }
         break;
      case nir_intrinsic_load_shared: {
         const unsigned bytes = intr->def.bit_size / 8;
         for (unsigned c = 0; c < intr->def.num_components; ++c) {
            uint64_t v = 0;
            access_shared(i,
                          get(t, intr->src[0]) + nir_intrinsic_base(intr) +
                             c * bytes,
                          bytes, (uint8_t *)&v, false);
            set(t, &intr->def, c, v);
         }
         break;
      }
      case nir_intrinsic_store_shared: {
         const unsigned bytes = nir_src_bit_size(intr->src[0]) / 8;
         for (unsigned c = 0; c < nir_src_num_components(intr->src[0]); ++c) {
            uint64_t v = get(t, intr->src[0], c);
            if (nir_intrinsic_write_mask(intr) & BITFIELD_BIT(c)) {
               access_shared(i,
                             get(t, intr->src[1]) + nir_intrinsic_base(intr) +
                                c * bytes,
                             bytes, (uint8_t *)&v, true);
            }
         }
         break;
      }
      default:
         error = true;
         break;
      }
   }

   void enter(thread &t, nir_block *block)
   {
      t.pred = t.block;
      t.block = block;
      t.instr = nir_block_first_instr(block);

      /* Phis read their sources all at once. */
      std::vector<std::pair<unsigned, value>> phis;
      nir_foreach_phi(phi, block) {
         nir_foreach_phi_src(src, phi) {
            if (src->pred == t.pred)
               phis.push_back({phi->def.index, t.defs[src->src.ssa->index]});
         }
         t.instr = nir_instr_next(&phi->instr);
      }
      for (auto &phi : phis)
         t.defs[phi.first] = phi.second;
   }

   void run_to_barrier(unsigned i)
   {
      thread &t = threads[i];

      while (!t.done && !error) {
         /* No test runs for long. */
         error |= ++steps > 50000000;

         if (!t.instr) {
            nir_if *nif = nir_block_get_following_if(t.block);
            nir_block *next =
               t.block->successors[nif && !get(t, nif->condition)];
            t.done = next == nir_shader_get_entrypoint(shader)->end_block;
            if (!t.done)
               enter(t, next);
            continue;
         }

         switch (t.instr->type) {
         case nir_instr_type_load_const: {
            nir_load_const_instr *lc = nir_instr_as_load_const(t.instr);
            t.defs[lc->def.index].assign(lc->value,
                                         lc->value + lc->def.num_components);
            break;
         }
         case nir_instr_type_undef: {
            nir_def *def = &nir_instr_as_undef(t.instr)->def;
            for (unsigned c = 0; c < def->num_components; ++c)
               set(t, def, c, 0);
            break;
         }
         case nir_instr_type_alu:
            run_alu(t, nir_instr_as_alu(t.instr));
            break;
         case nir_instr_type_intrinsic: {
            nir_intrinsic_instr *intr = nir_instr_as_intrinsic(t.instr);
            if (intr->intrinsic != nir_intrinsic_barrier)
               run_intrinsic(i, intr);
            else if (nir_intrinsic_execution_scope(intr) >= SCOPE_WORKGROUP)
               return;
            break;
         }
         case nir_instr_type_jump:
            /* The block has the right successor. */
            break;
         default:
            error = true;
            break;
         }

         t.instr = nir_instr_next(t.instr);
      }
   }
};
