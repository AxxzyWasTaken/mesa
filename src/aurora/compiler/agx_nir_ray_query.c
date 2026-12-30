/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "agx_nir_ray_query.h"
#include "aurora/libagx/agx3_as_margin.h"

/* Gen1 packet math from native 25G83 query.next; shared arithmetic ported
 * from the M5 helper, with Gen1 control fields and a 32-byte core. */
#include "compiler/nir/nir_builder.h"

void
agx_nir_gen1_ray_core_words(nir_builder *b, nir_def *origin,
                                nir_def *direction,
                                nir_def *t_max, nir_def *bounds_min,
                                nir_def *bounds_max, nir_def *cull_mode,
                                nir_def *flag16, nir_def *words[2])
{
   nir_def *o[3], *d[3], *far[3];
   for (unsigned i = 0; i < 3; ++i) {
      o[i] = nir_channel(b, origin, i);
      d[i] = nir_channel(b, direction, i);
      nir_def *lo = nir_fsub(b, o[i], nir_channel(b, bounds_min, i));
      nir_def *hi = nir_fsub(b, o[i], nir_channel(b, bounds_max, i));
      /* One-ULP outward bias, as in the captured native woop setup. */
      lo = nir_fmul(b, lo, nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0), lo),
                                   nir_imm_float(b, 0x1.fffffcp-1f),
                                   nir_imm_float(b, 0x1.000002p0f)));
      hi = nir_fmul(b, hi, nir_bcsel(b, nir_flt(b, nir_imm_float(b, 0), hi),
                                   nir_imm_float(b, 0x1.000002p0f),
                                   nir_imm_float(b, 0x1.fffffcp-1f)));
      far[i] = nir_fmax(b, nir_fabs(b, lo), nir_fabs(b, hi));
      /* Boxes that reach farther than this have the rest of the margin. */
      far[i] = nir_fmin(b, far[i], nir_fadd_imm(b, nir_fabs(b, o[i]), AGX3_AS_NEAR));
   }
   nir_def *y_major = nir_flt(b, nir_fabs(b, d[0]), nir_fabs(b, d[1]));
   nir_def *xy_major = nir_bcsel(b, y_major, d[1], d[0]);
   nir_def *z_major = nir_flt(b, nir_fabs(b, xy_major), nir_fabs(b, d[2]));
   nir_def *major = nir_bcsel(b, z_major, nir_imm_int(b, 2),
                             nir_b2i32(b, y_major));
   nir_def *major_dir = nir_bcsel(b, z_major, d[2], xy_major);
   nir_def *major_far = nir_bcsel(b, z_major, far[2],
                                 nir_bcsel(b, y_major, far[1], far[0]));
   nir_def *other_far = nir_bcsel(
      b, z_major, nir_fmax(b, far[0], far[1]),
      nir_fmax(b, far[2], nir_bcsel(b, y_major, far[0], far[1])));
   nir_def *epsilon = nir_fmul_imm(b, nir_fadd(b, major_far, other_far), 0x1.4p-22f);
   nir_def *quantized = nir_iand_imm(
      b, nir_ushr_imm(b, nir_iadd_imm(b, epsilon, 131071), 17), 0x3fff);
   nir_def *u = nir_bcsel(b, nir_ieq_imm(b, major, 2), nir_imm_int(b, 0),
                         nir_iadd_imm(b, major, 1));
   nir_def *v = nir_bcsel(b, nir_ieq_imm(b, major, 0), nir_imm_int(b, 2),
                         nir_iadd_imm(b, major, -1));
   nir_def *negative = nir_flt(b, major_dir, nir_imm_float(b, 0));
   nir_def *sx = nir_bcsel(b, negative, v, u);
   nir_def *sy = nir_bcsel(b, negative, u, v);
   nir_def *control = nir_ior(
      b, major, nir_ior(b, nir_ishl_imm(b, quantized, 2),
         nir_ior(b, nir_ishl_imm(b, nir_b2i32(b, flag16), 16),
            nir_ior(b, nir_ishl_imm(b, cull_mode, 18),
               nir_ior(b, nir_ishl_imm(b, sx, 20), nir_ishl_imm(b, sy, 22))))));
   words[0] = nir_vec4(b, o[0], d[0], o[1], d[1]);
   words[1] = nir_vec4(b, o[2], d[2], t_max, control);
}

nir_def *
agx_nir_gen1_trace_opaque_with_status(nir_builder *b, nir_def *bvh, nir_def *request,
                         nir_def *query_base, nir_def *lane,
                         nir_def *launch, unsigned context_uniform, unsigned status_uniform)
{
   nir_intersect_ray_gen1_agx(b, bvh, request, launch, nir_imm_int(b,0),
                             .base=context_uniform);
   return agx_nir_gen1_wait_traversal(b, query_base, lane, status_uniform);
}

nir_def *
agx_nir_gen1_wait_traversal(nir_builder *b, nir_def *query_base, nir_def *lane,
                           unsigned status_uniform)
{
   nir_variable *completed = nir_local_variable_create(b->impl,
      glsl_bool_type(), "rq_traversal_completed");
   nir_store_var(b, completed, nir_imm_true(b), 1);
   nir_def *pending = nir_load_scs_base_agx(b,1,16,
      nir_iadd(b,query_base,nir_ishl_imm(b,lane,3)),
      .base=263,.format=PIPE_FORMAT_R8_UINT,.component=4,.flags=8);
   nir_push_if(b,nir_ine_imm(b,nir_iand_imm(b,pending,64),0));
   nir_def *status_address=nir_iadd(b,query_base,nir_ishl_imm(b,lane,3));
   status_address=nir_iadd(b,status_address,
                          nir_load_preamble(b,1,32,.base=status_uniform));
   /* A continue can suspend while RayCore traverses a large overlapping TLAS.
    * Poll count is not an instance/node limit or a completion indication.
    * Never return an unfinished result as a miss or reuse its live context.
    * The kernel's job timeout bounds a stuck traversal, as for other GPU work.
    */
   nir_push_loop(b);
   nir_def *status=nir_load_scs_base_agx(b,1,16,status_address,
      .base=7,.format=PIPE_FORMAT_R8_UINT,.component=4,.flags=4);
   nir_store_scs_base_agx(b,nir_iand_imm(b,status,~64u),
      status_address,.base=7,.format=PIPE_FORMAT_R8_UINT,.component=4);
   /* G17P Metal publishes the zero-extended SR59 resident ID to staging4. */
   nir_continue_ray_gen1_agx(b, nir_load_scs_thread_index_agx(b));
   status=nir_load_scs_base_agx(b,1,16,status_address,
      .base=7,.format=PIPE_FORMAT_R8_UINT,.component=4,.flags=8);
   nir_def *done = nir_ieq_imm(b,nir_iand_imm(b,status,64),0);
   nir_store_var(b, completed, done, 1);
   nir_break_if(b, done);
   nir_pop_loop(b,NULL);
   nir_pop_if(b,NULL);
   return nir_load_var(b, completed);
}
