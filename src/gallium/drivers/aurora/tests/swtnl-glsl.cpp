/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#include "swtnl-glsl.h"

#include <stdio.h>
#include <stdlib.h>

#include "main/mtypes.h"
#include "pipe/p_screen.h"
#include "ir.h"
#include "gl_nir_linker.h"
#include "glsl_parser_extras.h"
#include "glsl_to_nir.h"
#include "builtin_functions.h"
#include "nir_builder.h"
#include "standalone_scaffolding.h"

static bool
is_64bit(const nir_instr *const_instr, const void *data)
{
   nir_instr *instr = const_cast<nir_instr *>(const_instr);
   if (instr->type != nir_instr_type_alu)
      return false;

   nir_alu_instr *alu = nir_instr_as_alu(instr);
   if (alu->def.bit_size == 64)
      return true;
   for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; ++i) {
      if (nir_src_bit_size(alu->src[i].src) == 64)
         return true;
   }
   return false;
}

nir_shader *
swtnl_test_glsl_to_nir(mesa_shader_stage stage, bool es, const char *source,
                       const nir_shader_compiler_options *options)
{
   static const GLenum types[] = {GL_VERTEX_SHADER, GL_TESS_CONTROL_SHADER,
                                  GL_TESS_EVALUATION_SHADER,
                                  GL_GEOMETRY_SHADER};
   struct gl_context *ctx = (struct gl_context *)calloc(1, sizeof(*ctx));

   glsl_type_singleton_init_or_ref();
   initialize_context_to_defaults(ctx, es ? API_OPENGLES2 : API_OPENGL_CORE);
   ctx->Version = es ? 32 : 46;
   ctx->Const.GLSLVersion = 460;
   ctx->Const.MaxGeometryOutputVertices = 256;
   ctx->Const.MaxGeometryTotalOutputComponents = 1024;
   ctx->Const.Program[MESA_SHADER_VERTEX].MaxOutputComponents = 128;
   ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxInputComponents = 128;
   ctx->Const.Program[MESA_SHADER_GEOMETRY].MaxOutputComponents = 128;
   ctx->Const.MaxVarying = 32;
   ctx->Const.MaxUserAssignableUniformLocations = 1024;
   ctx->Extensions.OES_geometry_shader = true;
   ctx->Extensions.AMD_gpu_shader_half_float = true;
   /* The driver's shader_pack_half_float: keep packHalf2x16 and
    * unpackHalf2x16 instead of expanding them in the GLSL compiler. */
   ctx->Const.GLSLHasHalfFloatPacking = true;
   for (unsigned i = 0; i < MESA_SHADER_MESH_STAGES; ++i) {
      struct pipe_shader_caps *caps =
         (struct pipe_shader_caps *)&ctx->screen->shader_caps[i];
      caps->fp16 = caps->glsl_16bit_consts = caps->glsl_16bit_load_dst = true;
      caps->integers = true;
      ctx->screen->nir_options[i] = options;
   }
   _mesa_glsl_builtin_functions_init_or_ref();

   struct gl_shader_program *prog = standalone_create_shader_program();
   prog->IsES = es;
   struct gl_shader *sh =
      standalone_add_shader_source(ctx, prog, types[stage], source);
   _mesa_glsl_compile_shader(ctx, sh, NULL, false, false, true);
   if (sh->CompileStatus != COMPILE_SUCCESS || !sh->nir) {
      fprintf(stderr, "GLSL: %s\n", sh->InfoLog ? sh->InfoLog : "no shader");
      exit(1);
   }

   nir_shader *nir = nir_shader_clone(NULL, sh->nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_returns);
   NIR_PASS(_, nir, nir_inline_functions);
   NIR_PASS(_, nir, nir_opt_deref);
   nir_remove_non_entrypoints(nir);
   NIR_PASS(_, nir, nir_lower_variable_initializers, nir_var_all);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_system_values);
   gl_nir_opts(nir);

   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   if ((nir->info.bit_sizes_int | nir->info.bit_sizes_float) & 64) {
      nir_shader *soft = glsl_float64_funcs_to_nir(ctx, options);
      NIR_PASS(_, nir, nir_lower_alu_to_scalar, is_64bit, NULL);
      NIR_PASS(_, nir, nir_lower_phis_to_scalar, NULL, NULL);
      NIR_PASS(_, nir, nir_lower_frexp);
      NIR_PASS(_, nir, nir_lower_doubles, soft, options->lower_doubles_options);
      NIR_PASS(_, nir, nir_lower_int64);
      NIR_PASS(_, nir, nir_opt_vectorize, NULL, NULL);
      gl_nir_opts(nir);
      ralloc_free(soft);
   }

   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out, NULL);
   nir_assign_io_var_locations(nir, nir_var_shader_in);
   nir_assign_io_var_locations(nir, nir_var_shader_out);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));

   standalone_destroy_shader_program(prog);
   free(ctx->screen);
   free(ctx);
   _mesa_glsl_builtin_functions_decref();
   glsl_type_singleton_decref();
   return nir;
}
