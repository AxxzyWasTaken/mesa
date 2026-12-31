/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The CPU copies of vertex-pipeline shaders that the TGSI interpreter runs:
 * transform feedback on M5, and every stage of agx_swtnl_draw() in a build
 * without LLVM. The interpreter has 32- and 64-bit operations only, so what
 * agx_swtnl_lower_for_draw() leaves at 16 bits crashes nir_to_tgsi().
 *
 * Shaders run through agx_xfb_cpu_create_vs() and agx_xfb_cpu_draw(), and the
 * captured outputs are compared with the values computed here. */
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/wait.h>

#include "aurora/compiler/agx_compile.h"
#include "compiler/nir/nir_builder.h"
#include "nir/nir_to_tgsi.h"
#include "pipe/p_context.h"
#include "pipe/p_screen.h"
#include "pipe/p_state.h"
#include "tgsi/tgsi_exec.h"
#include "tgsi/tgsi_scan.h"
#include "tgsi/tgsi_ureg.h"
#include "util/driconf.h"
#include "util/half_float.h"
#include "util/u_inlines.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"
#include "swtnl-glsl.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* Capture `nr_outputs` vec4 varyings of `count` vertices. Takes the NIR. */
static uint32_t *
capture(struct pipe_context *pipe, nir_shader *nir, unsigned nr_outputs,
        unsigned count)
{
   struct agx_context *ctx = agx_context(pipe);
   const unsigned size = count * nr_outputs * 16;

   /* The position is output 0; the varyings follow. */
   struct pipe_shader_state cso = {.type = PIPE_SHADER_IR_NIR};
   cso.stream_output.num_outputs = nr_outputs;
   cso.stream_output.stride[0] = nr_outputs * 4;
   for (unsigned i = 0; i < nr_outputs; ++i) {
      cso.stream_output.output[i].register_index = i + 1;
      cso.stream_output.output[i].num_components = 4;
      cso.stream_output.output[i].dst_offset = i * 4;
   }

   struct agx_uncompiled_shader *so =
      rzalloc(NULL, struct agx_uncompiled_shader);
   so->type = MESA_SHADER_VERTEX;
   util_queue_fence_init(&so->ready);
   agx_xfb_cpu_create_vs(ctx, so, &cso, nir);
   ralloc_free(nir);
   CHECK(so->xfb_cpu_eligible);
   CHECK(agx_xfb_cpu_lookup_vs(ctx, so));

   struct pipe_resource *buf = pipe_buffer_create(
      pipe->screen, PIPE_BIND_STREAM_OUTPUT, PIPE_USAGE_DEFAULT, size);
   CHECK(buf);
   struct pipe_stream_output_target *target =
      pipe->create_stream_output_target(pipe, buf, 0, size);
   CHECK(target);
   unsigned offset = 0;
   pipe->set_stream_output_targets(pipe, 1, &target, &offset, MESA_PRIM_POINTS);
   void *elements = pipe->create_vertex_elements_state(pipe, 0, NULL);
   pipe->bind_vertex_elements_state(pipe, elements);

   struct pipe_draw_info info = {.mode = MESA_PRIM_POINTS, .instance_count = 1};
   struct pipe_draw_start_count_bias range = {.count = count};
   ctx->stage[MESA_SHADER_VERTEX].shader = so;
   agx_xfb_cpu_draw(ctx, &info, &range);
   ctx->stage[MESA_SHADER_VERTEX].shader = NULL;

   uint32_t *out = malloc(size);
   pipe_buffer_read(pipe, buf, 0, size, out);

   pipe->set_stream_output_targets(pipe, 0, NULL, NULL, MESA_PRIM_POINTS);
   pipe->bind_vertex_elements_state(pipe, NULL);
   pipe->delete_vertex_elements_state(pipe, elements);
   pipe_so_target_reference(&target, NULL);
   pipe_resource_reference(&buf, NULL);
   agx_xfb_cpu_delete_vs(ctx, so);
   util_queue_fence_destroy(&so->ready);
   ralloc_free(so);
   return out;
}

static nir_shader *
glsl_vs(bool es, const char *source)
{
   return swtnl_test_glsl_to_nir(MESA_SHADER_VERTEX, es, source,
                                 &agx_nir_options);
}

/* inverse() of a double matrix. Software doubles make it one of the largest
 * shaders there is: nir_to_tgsi numbers more than 32768 temporaries. */
static void
test_inverse(struct pipe_context *pipe, unsigned n)
{
   static const char *const source[] = {
      [3] =
         "#version 460\n"
         "layout(location = 0) out vec4 c[3];\n"
         "void main() {\n"
         "   double v = double(gl_VertexID) * 0.1lf;\n"
         "   dmat3 m = dmat3(3.0lf + v, v, 0.3lf, 0.7lf, 5.0lf - v, v,\n"
         "                   v * v, -0.2lf, 2.0lf + v);\n"
         "   dmat3 i = inverse(m);\n"
         "   c[0] = vec4(i[0], 1); c[1] = vec4(i[1], 1); c[2] = vec4(i[2], 1);\n"
         "   gl_Position = vec4(0);\n"
         "}\n",
      [4] = "#version 460\n"
            "layout(location = 0) out vec4 c[4];\n"
            "void main() {\n"
            "   double v = double(gl_VertexID) * 0.1lf;\n"
            "   dmat4 m = dmat4(3.0lf + v, v, 0.3lf, 0.1lf,\n"
            "                   0.7lf, 5.0lf - v, v, -v,\n"
            "                   v * v, -0.2lf, 2.0lf + v, 0.6lf,\n"
            "                   0.4lf, v, -0.9lf, 4.0lf + v);\n"
            "   dmat4 i = inverse(m);\n"
            "   c[0] = vec4(i[0]); c[1] = vec4(i[1]);\n"
            "   c[2] = vec4(i[2]); c[3] = vec4(i[3]);\n"
            "   gl_Position = vec4(0);\n"
            "}\n",
   };
   const unsigned count = 6;
   nir_shader *nir = glsl_vs(false, source[n]);
   float *out = (float *)capture(pipe, nir, n, count);

   for (unsigned vtx = 0; vtx < count; ++vtx) {
      const double v = vtx * 0.1;
      const double m3[9] = {3 + v, v, 0.3, 0.7, 5 - v, v, v * v, -0.2, 2 + v};
      const double m4[16] = {3 + v, v,    0.3,   0.1, 0.7, 5 - v, v,    -v,
                             v * v, -0.2, 2 + v, 0.6, 0.4, v,     -0.9, 4 + v};
      const double *m = n == 3 ? m3 : m4;
      const float *inv = out + vtx * n * 4;
      for (unsigned col = 0; col < n; ++col) {
         for (unsigned row = 0; row < n; ++row) {
            double sum = 0;
            for (unsigned k = 0; k < n; ++k)
               sum += m[k * n + row] * inv[col * 4 + k];
            CHECK(fabs(sum - (row == col)) < 1e-5);
         }
      }
   }
   free(out);
}

/* What a shader does with 16-bit values. `body` computes `vec4 r` from
 * `uint i = uint(gl_VertexID)`. */
static uint32_t *
run_vec4(struct pipe_context *pipe, bool es, const char *body, unsigned count)
{
   char source[4096];
   snprintf(
      source, sizeof(source),
      "#version %s\n"
      "precision highp float;\nprecision highp int;\n"
      "layout(location = 0) out vec4 c;\n"
      "void main() {\n   uint i = uint(gl_VertexID);\n   vec4 r;\n%s\n"
      "   c = r;\n   gl_Position = vec4(0);\n}\n",
      es ? "320 es" : "460\n#extension GL_AMD_gpu_shader_half_float : enable",
      body);
   return capture(pipe, glsl_vs(es, source), 1, count);
}

static bool
same_float(uint32_t got, float want)
{
   return isnan(want) ? isnan(uif(got)) : got == fui(want);
}

/* unpackHalf2x16() of every half: signed zeros, denormals, normals,
 * infinities and NaNs, in either half of the word. */
static void
test_unpack_half(struct pipe_context *pipe)
{
   uint32_t *out =
      run_vec4(pipe, false,
               "   r = vec4(unpackHalf2x16(i | (i << 16) | 0x80000000u),\n"
               "            unpackHalf2x16((i << 16) | 0xfc00u));",
               32768);
   for (unsigned h = 0; h < 32768; ++h) {
      CHECK(same_float(out[h * 4 + 0], _mesa_half_to_float(h)));
      CHECK(same_float(out[h * 4 + 1], _mesa_half_to_float(h | 0x8000)));
      CHECK(same_float(out[h * 4 + 2], -INFINITY));
      CHECK(same_float(out[h * 4 + 3], _mesa_half_to_float(h)));
   }
   free(out);
}

/* The forms unpack_half_2x16 can already have when the shader gets here. */
static void
test_unpack_32_2x16(struct pipe_context *pipe, bool split)
{
   nir_builder b = nir_builder_init_simple_shader(
      MESA_SHADER_VERTEX, &agx_nir_options, "unpack_32_2x16");
   nir_variable *pos = nir_variable_create(b.shader, nir_var_shader_out,
                                           glsl_vec4_type(), "gl_Position");
   pos->data.location = VARYING_SLOT_POS;
   pos->data.driver_location = 0;
   nir_variable *var =
      nir_variable_create(b.shader, nir_var_shader_out, glsl_vec4_type(), "c");
   var->data.location = VARYING_SLOT_VAR0;
   var->data.driver_location = 1;

   nir_def *i = nir_load_vertex_id(&b);
   nir_def *word =
      nir_ior_imm(&b, nir_ior(&b, i, nir_ishl_imm(&b, i, 16)), 0x80000000);
   nir_def *half = split ? nir_vec2(&b, nir_unpack_32_2x16_split_x(&b, word),
                                    nir_unpack_32_2x16_split_y(&b, word))
                         : nir_unpack_32_2x16(&b, word);
   nir_def *f = nir_f2f32(&b, half);
   nir_def *back =
      split ? nir_pack_32_2x16_split(&b, nir_channel(&b, half, 1),
                                     nir_channel(&b, half, 0))
            : nir_pack_32_2x16(&b, nir_vec2(&b, nir_channel(&b, half, 1),
                                            nir_channel(&b, half, 0)));
   nir_store_var(&b, pos, nir_imm_vec4(&b, 0, 0, 0, 0), 0xf);
   nir_store_var(
      &b, var,
      nir_vec4(&b, nir_channel(&b, f, 0), nir_channel(&b, f, 1), back, i), 0xf);
   nir_shader_gather_info(b.shader, nir_shader_get_entrypoint(b.shader));

   uint32_t *out = capture(pipe, b.shader, 1, 32768);
   for (unsigned h = 0; h < 32768; ++h) {
      CHECK(same_float(out[h * 4 + 0], _mesa_half_to_float(h)));
      CHECK(same_float(out[h * 4 + 1], _mesa_half_to_float(h | 0x8000)));
      CHECK(out[h * 4 + 2] == ((h << 16) | h | 0x8000));
   }
   free(out);
}

static void
test_unpack_32_2x16_vec(struct pipe_context *pipe)
{
   test_unpack_32_2x16(pipe, false);
}

static void
test_unpack_32_2x16_split(struct pipe_context *pipe)
{
   test_unpack_32_2x16(pipe, true);
}

static void
test_pack_half(struct pipe_context *pipe)
{
   uint32_t *out =
      run_vec4(pipe, false,
               "   vec2 v = unpackHalf2x16(i | (i << 16) | 0x80000000u);\n"
               "   r = vec4(uintBitsToFloat(packHalf2x16(v)), 0, 0, 0);",
               32768);
   for (unsigned h = 0; h < 32768; ++h) {
      if (h > 0x7c00)
         CHECK((out[h * 4] & 0x7c007c00) == 0x7c007c00 &&
               (out[h * 4] & 0x03ff) && (out[h * 4] & 0x03ff0000));
      else
         CHECK(out[h * 4] == (h | (h << 16) | 0x80000000));
   }
   free(out);
}

/* The other built-in packing functions, there and back. */
static void
test_pack_norm(struct pipe_context *pipe)
{
   uint32_t *out = run_vec4(
      pipe, true,
      "   uint w = (i * 257u) | ((255u - i) << 16);\n"
      "   r = vec4(uintBitsToFloat(packUnorm2x16(unpackUnorm2x16(w))),\n"
      "            uintBitsToFloat(packSnorm2x16(unpackSnorm2x16(w & 0x7fff7fffu))),\n"
      "            uintBitsToFloat(packUnorm4x8(unpackUnorm4x8(w))),\n"
      "            uintBitsToFloat(packSnorm4x8(unpackSnorm4x8(w & 0x7f7f7f7fu))));",
      256);
   for (unsigned i = 0; i < 256; ++i) {
      const uint32_t w = (i * 257) | ((255 - i) << 16);
      CHECK(out[i * 4 + 0] == w);
      CHECK(out[i * 4 + 1] == (w & 0x7fff7fff));
      CHECK(out[i * 4 + 2] == w);
      CHECK(out[i * 4 + 3] == (w & 0x7f7f7f7f));
   }
   free(out);
}

/* Mediump arithmetic runs at 16 bits: a value carried around a loop, a choice
 * between constants, and a dynamically indexed array. */
static void
test_mediump_loop(struct pipe_context *pipe)
{
   uint32_t *out =
      run_vec4(pipe, true,
               "   mediump float s = 0.5;\n"
               "   for (uint k = 0u; k < i; ++k) s = s * 1.5 + 0.25;\n"
               "   r = vec4(s);",
               16);
   float want = 0.5f;
   for (unsigned i = 0; i < 16; ++i) {
      CHECK(fabsf(uif(out[i * 4]) - want) <= want * 0.01f);
      want = want * 1.5f + 0.25f;
   }
   free(out);
}

static void
test_mediump_select(struct pipe_context *pipe)
{
   uint32_t *out =
      run_vec4(pipe, true,
               "   mediump float s = (i & 1u) != 0u ? 0.75 : -2.5;\n"
               "   mediump float t = (i & 2u) != 0u ? s : float(i);\n"
               "   r = vec4(s * s, s + t, t, 0);",
               16);
   for (unsigned i = 0; i < 16; ++i) {
      const float s = i & 1 ? 0.75f : -2.5f, t = i & 2 ? s : i;
      CHECK(uif(out[i * 4 + 0]) == s * s);
      CHECK(uif(out[i * 4 + 1]) == s + t);
      CHECK(uif(out[i * 4 + 2]) == t);
   }
   free(out);
}

static void
test_mediump_array(struct pipe_context *pipe)
{
   uint32_t *out =
      run_vec4(pipe, true,
               "   mediump float a[8];\n"
               "   for (uint k = 0u; k < 8u; ++k) a[k] = float(k * i) * 0.5;\n"
               "   r = vec4(a[i & 7u], a[(i + 1u) & 7u], a[(i >> 1) & 7u], 0);",
               16);
   for (unsigned i = 0; i < 16; ++i) {
      float a[8];
      for (unsigned k = 0; k < 8; ++k)
         a[k] = k * i * 0.5f;
      CHECK(uif(out[i * 4 + 0]) == a[i & 7]);
      CHECK(uif(out[i * 4 + 1]) == a[(i + 1) & 7]);
      CHECK(uif(out[i * 4 + 2]) == a[(i >> 1) & 7]);
   }
   free(out);
}

/* Explicit half floats, and their bits. */
static void
test_float16(struct pipe_context *pipe)
{
   uint32_t *out =
      run_vec4(pipe, false,
               "   f16vec2 h = unpackFloat2x16(i | 0x3c000000u);\n"
               "   f16vec2 g = f16vec2(float(i) * 0.25, -float(i));\n"
               "   r = vec4(float(h.x), float(h.y * h.x),\n"
               "            uintBitsToFloat(packFloat2x16(g)),\n"
               "            uintBitsToFloat(packFloat2x16(h.yx)));",
               32768);
   for (unsigned i = 0; i < 32768; ++i) {
      const float h = _mesa_half_to_float(i);
      CHECK(same_float(out[i * 4 + 0], h));
      if (i >= 0x400 && !isnan(h))
         CHECK(same_float(out[i * 4 + 1], h));
      CHECK(out[i * 4 + 2] ==
            (_mesa_float_to_half(i * 0.25f) |
             ((uint32_t)_mesa_float_to_half(-(float)i) << 16)));
      if (!isnan(h))
         CHECK(out[i * 4 + 3] == (0x3c00 | (i << 16)));
   }
   free(out);
}

static void
expect_xfb_refused(struct pipe_context *pipe, const char *src)
{
   nir_shader *nir = glsl_vs(false, src);
   const struct pipe_shader_state cso = {
      .type = PIPE_SHADER_IR_NIR,
      .stream_output =
         {
            .num_outputs = 1,
            .stride = {4},
            .output[0] = {.register_index = 1, .num_components = 4},
         },
   };
   struct agx_uncompiled_shader *so =
      rzalloc(NULL, struct agx_uncompiled_shader);
   so->type = MESA_SHADER_VERTEX;
   agx_xfb_cpu_create_vs(agx_context(pipe), so, &cso, nir);
   CHECK(!so->xfb_cpu_eligible);
   CHECK(!agx_xfb_cpu_lookup_vs(agx_context(pipe), so));
   ralloc_free(so);
   ralloc_free(nir);
}

/* A half-float varying is stored at 16 bits, which the interpreter cannot do:
 * there is no CPU copy, and no crash. Cover ALU conversion, a direct 16-bit
 * constant store, and a 16-bit struct-array deref load with no ALU op. */
static void
test_float16_varying(struct pipe_context *pipe)
{
   expect_xfb_refused(pipe,
                      "#version 460\n"
                      "#extension GL_AMD_gpu_shader_half_float : enable\n"
                      "layout(location = 0) out f16vec4 c;\n"
                      "void main() {\n"
                      "   c = f16vec4(float(gl_VertexID));\n"
                      "   gl_Position = vec4(0);\n}\n");
}

static void
test_float16_varying_const(struct pipe_context *pipe)
{
   expect_xfb_refused(pipe,
                      "#version 460\n"
                      "#extension GL_AMD_gpu_shader_half_float : enable\n"
                      "layout(location = 0) out f16vec4 c;\n"
                      "void main() {\n"
                      "   c = f16vec4(1.0hf, 2.0hf, 3.0hf, 4.0hf);\n"
                      "   gl_Position = vec4(0);\n}\n");
}

static void
test_float16_struct_array(struct pipe_context *pipe)
{
   expect_xfb_refused(pipe,
                      "#version 460\n"
                      "#extension GL_AMD_gpu_shader_half_float : enable\n"
                      "struct S { f16vec4 a; };\n"
                      "layout(location = 0) out f16vec4 c;\n"
                      "void main() {\n"
                      "   S s[4];\n"
                      "   s[0].a = f16vec4(1.0hf);\n"
                      "   s[1].a = f16vec4(2.0hf);\n"
                      "   s[2].a = f16vec4(3.0hf);\n"
                      "   s[3].a = f16vec4(4.0hf);\n"
                      "   c = s[gl_VertexID & 3].a;\n"
                      "   gl_Position = vec4(0);\n}\n");
}

/* A geometry shader, as agx_swtnl_shader() translates it without LLVM. */
static void
test_geometry(struct pipe_context *pipe)
{
   nir_shader *nir = swtnl_test_glsl_to_nir(
      MESA_SHADER_GEOMETRY, true,
      "#version 320 es\n"
      "layout(points) in;\nlayout(points, max_vertices = 1) out;\n"
      "layout(location = 0) in highp uint u[];\n"
      "layout(location = 0) out mediump vec2 c;\n"
      "void main() {\n"
      "   c = unpackHalf2x16(u[0]);\n"
      "   gl_Position = vec4(0);\n"
      "   EmitVertex();\n}\n",
      &agx_nir_options);
   agx_swtnl_lower_for_draw(nir);
   nir_validate_shader(nir, "after agx_swtnl_lower_for_draw");
   const struct nir_to_tgsi_options options = {0};
   const void *tokens = nir_to_tgsi_options(nir, pipe->screen, &options);
   CHECK(tokens);
   struct tgsi_shader_info info;
   tgsi_scan_shader(tokens, &info);
   CHECK(info.num_instructions > 0);
   ureg_free_tokens(tokens);
}

static void
test_inverse_dmat3(struct pipe_context *pipe)
{
   test_inverse(pipe, 3);
}

static void
test_inverse_dmat4(struct pipe_context *pipe)
{
   test_inverse(pipe, 4);
}

static void
run(void (*test)(struct pipe_context *))
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);
   static const driOptionDescription descriptions[] = {
#include "driinfo_asahi.h"
   };
   driOptionCache info, options;
   driParseOptionInfo(&info, descriptions, ARRAY_SIZE(descriptions));
   struct pipe_screen_config config = {
      .options = &options,
      .options_info = &info,
   };
   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen);
   struct pipe_context *pipe = screen->context_create(screen, NULL, 0);
   CHECK(pipe);

   test(pipe);

   pipe->destroy(pipe);
   screen->destroy(screen);
   close(fd);
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      void (*test)(struct pipe_context *);
   } tests[] = {
#define TEST(name) {#name, test_##name}
      TEST(inverse_dmat3),
      TEST(inverse_dmat4),
      TEST(unpack_half),
      TEST(unpack_32_2x16_vec),
      TEST(unpack_32_2x16_split),
      TEST(pack_half),
      TEST(pack_norm),
      TEST(mediump_loop),
      TEST(mediump_select),
      TEST(mediump_array),
      TEST(float16),
      TEST(float16_varying),
      TEST(float16_varying_const),
      TEST(float16_struct_array),
      TEST(geometry),
#undef TEST
   };
   unsigned failed = 0;

   /* One process each: a crash fails its own test only. */
   for (unsigned i = 0; i < ARRAY_SIZE(tests); ++i) {
      if (argc > 1 && strcmp(argv[1], tests[i].name))
         continue;
      const pid_t pid = fork();
      CHECK(pid >= 0);
      if (!pid) {
         run(tests[i].test);
         exit(0);
      }
      int status;
      CHECK(waitpid(pid, &status, 0) == pid);
      const bool ok = WIFEXITED(status) && WEXITSTATUS(status) == 0;
      if (WIFSIGNALED(status))
         fprintf(stderr, "%s: %s\n", tests[i].name,
                 strsignal(WTERMSIG(status)));
      else
         fprintf(stderr, "%s: %s\n", tests[i].name, ok ? "ok" : "FAILED");
      failed += !ok;
   }
   return failed != 0;
}
