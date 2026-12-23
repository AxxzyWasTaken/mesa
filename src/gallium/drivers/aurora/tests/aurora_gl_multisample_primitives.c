/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-multisample-primitives: draws points and lines into multisampled
 * images with one state after the other, and checks every sample. Needs the
 * GPU, run it by hand. It also builds alone:
 * cc aurora_gl_multisample_primitives.c -lEGL -lm
 *
 * The state decides what a covered sample gets, the primitive decides which
 * samples are covered. So a sample that the points or lines cover must be equal
 * to that of a triangle over the whole image in the same state, and all others
 * must stay as they were. Which ones they cover comes from a white picture of
 * them without any state. It must cover about as many samples as the shapes
 * have area, so shapes that are wrong in every state don't pass.
 *
 * With the name of a case, it draws only that one. "list" prints the names.
 *
 * Exit status: 0 pass, 1 fail, 2 error, 77 skipped (no OpenGL 4.0 with
 * compatibility).
 */
#define GL_GLEXT_PROTOTYPES
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#define SIZE 128

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s failed: EGL 0x%x\n", #cond, eglGetError());       \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define FUNCTIONS(F)                                                           \
   F(AttachShader) F(Begin) F(BindFramebuffer) F(BindTexture)                  \
   F(BlendEquation) F(BlendFunc) F(CheckFramebufferStatus) F(Clear)            \
   F(ClearColor) F(ColorMask) F(CompileShader) F(CreateProgram)                \
   F(CreateShader) F(DeleteFramebuffers) F(DeleteTextures) F(DepthFunc)        \
   F(Disable) F(DrawBuffers) F(Enable) F(End) F(FramebufferTexture2D)          \
   F(GenFramebuffers) F(GenTextures) F(GetError) F(GetIntegerv)                \
   F(GetProgramiv) F(GetString) F(GetStringi) F(GetUniformLocation)            \
   F(LineWidth) F(LinkProgram) F(PointSize) F(ReadBuffer) F(ReadPixels)        \
   F(SampleMaski) F(ShaderSource) F(StencilFunc) F(StencilOp) F(TexImage2D)    \
   F(TexImage2DMultisample) F(Uniform1i) F(UseProgram) F(Vertex2f) F(Vertex3f) \
   F(Viewport)

#define DECLARE(name) __typeof__(gl##name) *name;
static struct {
   FUNCTIONS(DECLARE)
} gl;
static void (*blend_barrier)(void);

enum {
   DEPTH = 1 << 0,
   STENCIL = 1 << 1,
   BLEND = 1 << 2,
   COLOR_MASK = 1 << 3,
   SAMPLE_MASK = 1 << 4,
   ALPHA_TO_COVERAGE = 1 << 5,
   MULTIPLY = 1 << 6,
   /* A second color target. The case checks that one. */
   TWO_TARGETS = 1 << 7,
   WIDE = 1 << 8,
   POINTS_ONLY = 1 << 9,
};

#define DISCARD "if (((int(gl_FragCoord.x) ^ int(gl_FragCoord.y)) & 2) != 0) discard;"

static const struct {
   const char *name;
   unsigned state;
   GLenum color, depth;
   const char *body;
} cases[] = {
   {"depth buffer, no test", 0, GL_RGBA8, GL_DEPTH_COMPONENT32F, ""},
   {"depth test", DEPTH, GL_RGBA8, GL_DEPTH_COMPONENT32F, ""},
   {"depth write in shader", DEPTH, GL_RGBA8, GL_DEPTH_COMPONENT32F,
    "gl_FragDepth = (int(gl_FragCoord.y) & 2) != 0 ? 0.1 : 0.9;"},
   {"depth and stencil test", DEPTH | STENCIL, GL_RGBA8, GL_DEPTH24_STENCIL8,
    ""},
   {"RGBA16F", 0, GL_RGBA16F, 0, ""},
   {"RGB10_A2", 0, GL_RGB10_A2, 0, ""},
   {"blend", BLEND, GL_RGBA8, 0, ""},
   {"blend, depth test", BLEND | DEPTH, GL_RGBA8, GL_DEPTH_COMPONENT32F, ""},
   {"blend, RGBA16F", BLEND, GL_RGBA16F, 0, ""},
   {"color mask", COLOR_MASK, GL_RGBA8, 0, ""},
   {"sample mask", SAMPLE_MASK, GL_RGBA8, 0, ""},
   {"alpha to coverage", ALPHA_TO_COVERAGE, GL_RGBA8, 0, ""},
   {"discard", 0, GL_RGBA8, 0, DISCARD},
   {"discard, depth test", DEPTH, GL_RGBA8, GL_DEPTH_COMPONENT32F, DISCARD},
   {"color per sample", 0, GL_RGBA8, 0, "color.r = gl_SampleID * 0.25;"},
   {"discard per sample", 0, GL_RGBA8, 0,
    "if (((int(gl_FragCoord.x) + gl_SampleID) & 1) != 0) discard;"},
   {"discard by sample id", 0, GL_RGBA8, 0,
    "if ((gl_SampleID & 1) != 0) discard;"},
   {"discard sample in loop", 0, GL_RGBA8, 0,
    "for (int i = 0; i < 2; i++) { if (i == gl_SampleID + (int(gl_FragCoord.x) & 1)) discard; }"},
   {"multiply (advanced blending)", MULTIPLY, GL_RGBA8, 0, ""},
   {"R11F_G11F_B10F", 0, GL_R11F_G11F_B10F, 0, ""},
   {"blend, R11F_G11F_B10F", BLEND, GL_R11F_G11F_B10F, 0, ""},
   {"two color targets", TWO_TARGETS, GL_RGBA8, 0, "second = color.bgra;"},
   {"depth buffer alone", DEPTH, 0, GL_DEPTH_COMPONENT32F, ""},
   {"wide", WIDE, GL_RGBA8, 0, ""},
   /* A point has the value of its center, and a line that of the nearest place
    * on it. So allow 4.5 and 2 pixels. */
   {"varying", 0, GL_RGBA8, 0,
    "vec2 off = abs(place - (gl_FragCoord.xy / 64 - 1));"
    "if (any(greaterThan(off, vec2(points ? 0.0703 : 0.0313))))"
    " color = vec4(1, 0, 0, 1);"},
   {"gl_PointCoord", POINTS_ONLY, GL_RGBA8, 0,
    "vec2 want = (gl_FragCoord.xy - (place + 1) * 64) / 7;"
    "if (points && any(greaterThan(abs(vec2(gl_PointCoord.x - 0.5,"
    " 0.5 - gl_PointCoord.y) - want), vec2(0.03)))) color = vec4(1, 0, 0, 1);"},
};
#define NUM_CASES (sizeof(cases) / sizeof(cases[0]))

enum shape { NOTHING, WHOLE, POINTS, LINES, WIDE_POINTS, WIDE_LINES };

/* No two points touch, and neither do the lines. */
#define ROWS       8
#define NUM_LINES  12
#define LINE_X     (0.14 / 2 * SIZE)
#define LINE_Y     (1.84 / 2 * SIZE)

static unsigned
width(enum shape shape)
{
   return shape == POINTS ? 7 : shape == WIDE_POINTS ? 13
                            : shape == WIDE_LINES    ? 3
                                                     : 1;
}

/* In pixels */
static double
area(enum shape shape)
{
   if (shape == POINTS || shape == WIDE_POINTS)
      return ROWS * ROWS * width(shape) * width(shape);

   return NUM_LINES * sqrt(LINE_X * LINE_X + LINE_Y * LINE_Y) * width(shape);
}

static void
shape(enum shape shape)
{
   switch (shape) {
   case NOTHING:
      return;
   case WHOLE:
      gl.Begin(GL_TRIANGLES);
      gl.Vertex2f(-1, -1);
      gl.Vertex2f(3, -1);
      gl.Vertex2f(-1, 3);
      break;
   case POINTS:
   case WIDE_POINTS:
      gl.PointSize(width(shape));
      gl.Begin(GL_POINTS);
      for (unsigned i = 0; i < ROWS * ROWS; ++i)
         gl.Vertex2f(-0.87 + (i % ROWS) * 0.247, -0.89 + (i / ROWS) * 0.249);
      break;
   case LINES:
   case WIDE_LINES:
      gl.LineWidth(width(shape));
      gl.Begin(GL_LINES);
      for (unsigned i = 0; i < NUM_LINES; ++i) {
         gl.Vertex2f(-0.93 + 0.15 * i, -0.91);
         gl.Vertex2f(-0.79 + 0.15 * i, 0.93);
      }
      break;
   }
   gl.End();
}

static GLuint
create_program(const char *extension, const char *layout, const char *body)
{
   char fs[1024];
   snprintf(fs, sizeof(fs),
            "#version 400 compatibility\n%s\n%s"
            "layout(location = 0) out vec4 color;\n"
            "in vec2 place; uniform bool points;\n"
            "void main() { color = vec4(0.8, 0.6, 0.3, 0.6); %s }\n",
            extension, layout, body);
   const char *sources[] = {
      "#version 400 compatibility\nout vec2 place;\n"
      "void main() { gl_Position = gl_Vertex; place = gl_Vertex.xy; }\n",
      fs,
   };
   GLuint program = gl.CreateProgram();
   for (unsigned i = 0; i < 2; ++i) {
      GLuint s = gl.CreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      gl.ShaderSource(s, 1, &sources[i], NULL);
      gl.CompileShader(s);
      gl.AttachShader(program, s);
   }
   gl.LinkProgram(program);
   GLint ok;
   gl.GetProgramiv(program, GL_LINK_STATUS, &ok);
   CHECK(ok);
   return program;
}

struct programs {
   GLuint fetch, white, dark, cases[NUM_CASES];
};

typedef uint8_t picture[4][SIZE][SIZE][4];

/* The shape in the state of a case, or in white without any (case -1), sample
 * by sample. A dark background covers the left half, nearer than the shape. */
static void
render(const struct programs *programs, int i, enum shape what,
       unsigned samples, picture out)
{
   const unsigned state = i < 0 ? 0 : cases[i].state;
   const GLenum formats[] = {
      i < 0 ? GL_RGBA8 : cases[i].color,
      i < 0 ? 0 : cases[i].depth,
      state & TWO_TARGETS ? GL_RGBA8 : 0,
   };
   GLuint fbo[2], texture[4];
   gl.GenFramebuffers(2, fbo);
   gl.GenTextures(4, texture);
   gl.BindFramebuffer(GL_FRAMEBUFFER, fbo[0]);
   for (unsigned t = 0; t < 3; ++t) {
      if (!formats[t])
         continue;
      gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, texture[t]);
      gl.TexImage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, samples, formats[t],
                               SIZE, SIZE, GL_TRUE);
      gl.FramebufferTexture2D(GL_FRAMEBUFFER,
                              !t       ? GL_COLOR_ATTACHMENT0
                              : t == 2 ? GL_COLOR_ATTACHMENT1
                              : formats[t] == GL_DEPTH24_STENCIL8
                                 ? GL_DEPTH_STENCIL_ATTACHMENT
                                 : GL_DEPTH_ATTACHMENT,
                              GL_TEXTURE_2D_MULTISAMPLE, texture[t], 0);
   }
   const GLenum buffers[] = {formats[0] ? GL_COLOR_ATTACHMENT0 : GL_NONE,
                             formats[2] ? GL_COLOR_ATTACHMENT1 : GL_NONE};
   gl.DrawBuffers(2, buffers);
   gl.ReadBuffer(buffers[0]);
   CHECK(gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);

   gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
   if (i >= 0) {
      if (state & DEPTH)
         gl.Enable(GL_DEPTH_TEST);
      if (state & STENCIL) {
         gl.Enable(GL_STENCIL_TEST);
         gl.StencilFunc(GL_EQUAL, 0, 0xff);
      }
      gl.UseProgram(programs->dark);
      gl.StencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
      gl.Begin(GL_TRIANGLES);
      gl.Vertex3f(-1, -1, -0.5);
      gl.Vertex3f(0.1, -1, -0.5);
      gl.Vertex3f(-1, 3, -0.5);
      gl.End();
      gl.StencilOp(GL_KEEP, GL_KEEP, GL_INCR);
   }

   if (state & BLEND) {
      gl.Enable(GL_BLEND);
      gl.BlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
   }
   if (state & MULTIPLY) {
      gl.Enable(GL_BLEND);
      gl.BlendEquation(GL_MULTIPLY_KHR);
      blend_barrier();
   }
   if (state & COLOR_MASK)
      gl.ColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_TRUE);
   if (state & SAMPLE_MASK) {
      gl.Enable(GL_SAMPLE_MASK);
      gl.SampleMaski(0, 0x5);
   }
   if (state & ALPHA_TO_COVERAGE)
      gl.Enable(GL_SAMPLE_ALPHA_TO_COVERAGE);

   const GLuint program = i < 0 ? programs->white : programs->cases[i];
   gl.UseProgram(program);
   gl.Uniform1i(gl.GetUniformLocation(program, "points"), what == POINTS);
   shape(what);
   if (state & STENCIL) {
      /* The stencil value is 1 now where it was drawn, so this must not. */
      gl.UseProgram(programs->white);
      if (what != NOTHING)
         shape(what);
   }

   gl.Disable(GL_DEPTH_TEST);
   gl.Disable(GL_STENCIL_TEST);
   gl.Disable(GL_BLEND);
   gl.BlendEquation(GL_FUNC_ADD);
   gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
   gl.Disable(GL_SAMPLE_MASK);
   gl.Disable(GL_SAMPLE_ALPHA_TO_COVERAGE);

   gl.BindFramebuffer(GL_FRAMEBUFFER, fbo[1]);
   gl.BindTexture(GL_TEXTURE_2D, texture[3]);
   gl.TexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIZE, SIZE, 0, GL_RGBA,
                 GL_UNSIGNED_BYTE, NULL);
   gl.FramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                           texture[3], 0);
   gl.BindTexture(GL_TEXTURE_2D, 0);
   gl.UseProgram(programs->fetch);
   gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE,
                  texture[formats[2] ? 2 : formats[0] ? 0 : 1]);
   for (unsigned s = 0; s < samples; ++s) {
      gl.Uniform1i(gl.GetUniformLocation(programs->fetch, "number"), s);
      shape(WHOLE);
      gl.ReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, out[s]);
   }
   gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
   gl.DeleteFramebuffers(2, fbo);
   gl.DeleteTextures(4, texture);
}

static bool
same(const uint8_t *a, const uint8_t *b)
{
   for (unsigned c = 0; c < 4; ++c) {
      if (abs(a[c] - b[c]) > 1)
         return false;
   }
   return true;
}

static bool
has_extension(const char *name)
{
   GLint count;
   gl.GetIntegerv(GL_NUM_EXTENSIONS, &count);
   for (GLint i = 0; i < count; ++i) {
      if (!strcmp((const char *)gl.GetStringi(GL_EXTENSIONS, i), name))
         return true;
   }
   return false;
}

int
main(int argc, char **argv)
{
   const char *only = argc > 1 ? argv[1] : NULL;
   if (only && !strcmp(only, "list")) {
      puts("area");
      for (unsigned i = 0; i < NUM_CASES; ++i)
         puts(cases[i].name);
      return 0;
   }

   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                          EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(dpy, NULL, NULL) && eglBindAPI(EGL_OPENGL_API));
   const EGLint attribs[] = {
      EGL_CONTEXT_MAJOR_VERSION,
      4,
      EGL_CONTEXT_MINOR_VERSION,
      0,
      EGL_CONTEXT_OPENGL_PROFILE_MASK,
      EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
      EGL_NONE,
   };
   EGLContext ctx =
      eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attribs);
   if (ctx == EGL_NO_CONTEXT) {
      puts("SKIP: no OpenGL 4.0 with compatibility");
      return 77;
   }
   CHECK(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
#define LOAD(name)                                                             \
   gl.name = (__typeof__(gl.name))eglGetProcAddress("gl" #name);               \
   CHECK(gl.name);
   FUNCTIONS(LOAD)
   blend_barrier =
      (__typeof__(blend_barrier))eglGetProcAddress("glBlendBarrierKHR");
   printf("%s, %s\n", gl.GetString(GL_RENDERER), gl.GetString(GL_VERSION));

   gl.Viewport(0, 0, SIZE, SIZE);
   gl.ClearColor(0.2, 0.4, 0.9, 1);
   gl.DepthFunc(GL_LEQUAL);
   gl.Disable(GL_DITHER);
   gl.Enable(GL_POINT_SPRITE);
   const bool advanced =
      blend_barrier && has_extension("GL_KHR_blend_equation_advanced");
   struct programs programs = {
      .fetch = create_program("uniform sampler2DMS image; uniform int number;",
                              "",
                              "color = texelFetch(image, "
                              "ivec2(gl_FragCoord.xy), number);"),
      .white = create_program("", "", "color = vec4(1);"),
      .dark = create_program("", "layout(location = 1) out vec4 second;\n",
                             "color = second = vec4(0.1, 0.1, 0.3, 1);"),
   };
   for (unsigned i = 0; i < NUM_CASES; ++i) {
      const bool multiply = cases[i].state & MULTIPLY;
      if ((multiply && !advanced) || (only && strcmp(only, cases[i].name)))
         continue;
      programs.cases[i] = create_program(
         multiply ? "#extension GL_KHR_blend_equation_advanced : require" : "",
         multiply ? "layout(blend_support_multiply) out;\n"
         : cases[i].state & TWO_TARGETS
            ? "layout(location = 1) out vec4 second;\n"
            : "",
         cases[i].body);
   }

   GLint max_samples;
   gl.GetIntegerv(GL_MAX_SAMPLES, &max_samples);
   unsigned failed = 0, count = 0;
   for (unsigned samples = 2; samples <= 4 && samples <= max_samples;
        samples *= 2) {
      static picture none, covered[4], before, whole, got;
      static const char *names[] = {"points", "lines"};
      render(&programs, -1, NOTHING, samples, none);
      for (unsigned p = 0; p < 4; ++p) {
         render(&programs, -1, POINTS + p, samples, covered[p]);
         if (only && strcmp(only, "area"))
            continue;

         unsigned drawn = 0;
         for (unsigned s = 0; s < samples * SIZE * SIZE; ++s) {
            drawn += !same((const uint8_t *)covered[p] + 4 * s,
                           (const uint8_t *)none + 4 * s);
         }
         const double want = area(POINTS + p) * samples;
         const bool ok = fabs(drawn - want) < want * 0.04;
         printf("%s %ux %-6s %2u pixels wide %14s %5u samples drawn, about "
                "%.0f expected\n",
                ok ? "PASS" : "FAIL", samples, names[p % 2], width(POINTS + p),
                "", drawn, want);
         failed += !ok;
         ++count;
      }

      for (unsigned i = 0; i < NUM_CASES; ++i) {
         if (only && strcmp(only, cases[i].name))
            continue;
         if (!programs.cases[i]) {
            printf("SKIP %ux %s\n", samples, cases[i].name);
            continue;
         }
         render(&programs, i, NOTHING, samples, before);
         render(&programs, i, WHOLE, samples, whole);
         for (unsigned p = 0; p < 2; ++p) {
            if (p && (cases[i].state & POINTS_ONLY))
               continue;
            const unsigned c = p + (cases[i].state & WIDE ? 2 : 0);
            render(&programs, i, POINTS + c, samples, got);
            unsigned drawn = 0, wrong = 0, lost = 0;
            for (unsigned s = 0; s < samples * SIZE * SIZE; ++s) {
               const uint8_t *was = (const uint8_t *)before + 4 * s;
               const uint8_t *now = (const uint8_t *)got + 4 * s;
               const uint8_t *want = was;
               if (!same((const uint8_t *)covered[c] + 4 * s,
                         (const uint8_t *)none + 4 * s))
                  want = (const uint8_t *)whole + 4 * s;
               const bool changes = !same(want, was), ok = same(now, want);
               drawn += changes;
               wrong += !ok;
               lost += changes && !ok && same(now, was);
            }
            /* If nothing should change, the case shows nothing. */
            const bool ok = drawn && !wrong;
            printf("%s %ux %-6s %-28s %5u samples drawn, %5u wrong, %5u of "
                   "them lost\n",
                   ok ? "PASS" : "FAIL", samples, names[p], cases[i].name,
                   drawn, wrong, lost);
            fflush(stdout);
            failed += !ok;
            ++count;
         }
      }
   }
   CHECK(gl.GetError() == GL_NO_ERROR);
   printf("%s: %u of %u cases failed\n", failed || !count ? "FAIL" : "PASS",
          failed, count);
   return failed || !count;
}
