/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-viewport-range: aurora-viewport-range for OpenGL. It draws
 * triangles, lines and points with corners far outside of the framebuffer, in
 * viewports that are larger than it or start far left of or below it. Needs the
 * GPU, run it by hand.
 *
 * Each render has three draws of the same primitive, each in its own third of
 * the target: in an ordinary viewport, in the one to test, and in an ordinary
 * one again. The vertices are placed so that they are at the same pixels each
 * time, so the target has to show one primitive.
 *
 * Exit status: 0 pass, 1 fail, 2 error.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>

/* After gl32.h, as it uses its types. */
#include <GLES2/gl2ext.h>

#include "aurora/lib/tests/viewport_range.h"

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s failed: EGL 0x%x, GL 0x%x\n", #cond,              \
                 eglGetError(), glGetError());                                 \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

enum need {
   NEED_INDEX = 1 << 0,
   NEED_CLIP = 1 << 1,
   NEED_CLIP_CONTROL = 1 << 2,
};

static const struct mode {
   const char *name;
   GLenum primitive;
   bool tess, geom, index, xfb, upper_left;
   unsigned need;
} modes[] = {
   {"vertex shader", .primitive = GL_TRIANGLES},
   {"clip distance", GL_TRIANGLES, .need = NEED_CLIP},
   {"origin at the top", GL_TRIANGLES, .upper_left = true,
    .need = NEED_CLIP_CONTROL},
   {"transform feedback", GL_TRIANGLES, .xfb = true},
   {"tessellation", GL_PATCHES, .tess = true},
   {"geometry shader", GL_TRIANGLES, .geom = true},
   {"geometry shader, viewport index", GL_TRIANGLES, .geom = true,
    .index = true, .need = NEED_INDEX},
   {"tessellation and geometry shader", GL_PATCHES, .tess = true, .geom = true},
   {"lines", .primitive = GL_LINES},
   {"points", .primitive = GL_POINTS},
};

/* Corners as x, y and w, with x and y in pixels, and the viewport as x, y,
 * width and height. z_from: the depth in clip space that is zero in the
 * window. up: -1 if the origin is at the top, so that the corners stay at the
 * same pixels. */
static const char *vs_source =
   "uniform highp vec4 corner[3];\n"
   "uniform highp vec4 viewport;\n"
   "uniform highp float z_from, up, point_size;\n"
   "out highp vec2 VS_OUT;\n"
   "#ifdef CLIP\n"
   "out highp float gl_ClipDistance[1];\n"
   "#endif\n"
   "void main() {\n"
   "   vec4 c = corner[gl_VertexID % 3];\n"
   "   vec2 ndc = (c.xy - viewport.xy) / viewport.zw * 2.0 - 1.0;\n"
   "   ndc.y *= up;\n"
   "   float z = 0.5 + c.x * 1e-6;\n"
   "   gl_Position = vec4(ndc, z_from + z * (1.0 - z_from), 1.0) * c.z;\n"
   "   gl_PointSize = point_size;\n"
   "#ifdef CLIP\n"
   "   gl_ClipDistance[0] = (c.x - 100.0) * c.z;\n"
   "#endif\n"
   "   VS_OUT = c.xy;\n"
   "}\n";

static const char *tcs_source =
   "layout(vertices = 3) out;\n"
   "in highp vec2 at_vs[];\n"
   "out highp vec2 at_tcs[];\n"
   "void main() {\n"
   "   gl_out[gl_InvocationID].gl_Position =\n"
   "      gl_in[gl_InvocationID].gl_Position;\n"
   "   at_tcs[gl_InvocationID] = at_vs[gl_InvocationID];\n"
   "   gl_TessLevelOuter[0] = 2.0;\n"
   "   gl_TessLevelOuter[1] = 2.0;\n"
   "   gl_TessLevelOuter[2] = 2.0;\n"
   "   gl_TessLevelInner[0] = 2.0;\n"
   "}\n";

/* In the plane of the triangle, also with perspective. */
static const char *tes_source =
   "layout(triangles, equal_spacing) in;\n"
   "in highp vec2 at_tcs[];\n"
   "out highp vec2 TES_OUT;\n"
   "void main() {\n"
   "   vec4 p = vec4(0.0);\n"
   "   vec2 a = vec2(0.0);\n"
   "   for (int i = 0; i < 3; ++i) {\n"
   "      p += gl_TessCoord[i] * gl_in[i].gl_Position;\n"
   "      a += gl_TessCoord[i] * at_tcs[i];\n"
   "   }\n"
   "   gl_Position = p;\n"
   "   TES_OUT = a;\n"
   "}\n";

/* clang-format off */
static const char *gs_source =
   "layout(triangles) in;\n"
   "layout(triangle_strip, max_vertices = 3) out;\n"
   "in highp vec2 GS_IN[];\n"
   "out highp vec2 at;\n"
   "void main() {\n"
   "   for (int i = 0; i < 3; ++i) {\n"
   "      gl_Position = gl_in[i].gl_Position;\n"
   "#ifdef INDEX\n"
   "      gl_ViewportIndex = 2;\n"
   "#endif\n"
   "      at = GS_IN[i];\n"
   "      EmitVertex();\n"
   "   }\n"
   "}\n";
/* clang-format on */

static const char *fs_source =
   "in highp vec2 at;\n"
   "layout(location = 0) out highp vec4 color;\n"
   "void main() { color = vec4(at, gl_FragCoord.z, 1.0); }\n";

static PFNGLVIEWPORTINDEXEDFOESPROC viewport_indexed;
static PFNGLCLIPCONTROLEXTPROC clip_control;
static const struct viewport ordinary = {0, 0, SIZE, SIZE};
static float pixels[SIZE * SIZE][4];

static bool
has_extension(const char *name)
{
   GLint count = 0;
   glGetIntegerv(GL_NUM_EXTENSIONS, &count);
   for (GLint i = 0; i < count; ++i) {
      if (!strcmp((const char *)glGetStringi(GL_EXTENSIONS, i), name))
         return true;
   }
   return false;
}

static void
attach(GLuint program, GLenum type, const char *source, const struct mode *mode)
{
   const char *parts[] = {
      "#version 320 es\n",
      mode->need & NEED_CLIP
         ? "#extension GL_EXT_clip_cull_distance : require\n"
           "#define CLIP\n"
         : "",
      mode->index ? "#extension GL_OES_viewport_array : require\n"
                    "#define INDEX\n"
                  : "",
      "precision highp float;\n",
      /* What each stage calls the output for the next one. */
      mode->tess   ? "#define VS_OUT at_vs\n"
      : mode->geom ? "#define VS_OUT at_geom\n"
                   : "#define VS_OUT at\n",
      mode->geom ? "#define TES_OUT at_geom\n" : "#define TES_OUT at\n",
      "#define GS_IN at_geom\n",
      source,
   };
   GLuint s = glCreateShader(type);
   glShaderSource(s, ARRAY_SIZE(parts), parts, NULL);
   glCompileShader(s);
   GLint ok;
   glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[1024];
      glGetShaderInfoLog(s, sizeof(log), NULL, log);
      fprintf(stderr, "%s: %s\n", mode->name, log);
      exit(2);
   }
   glAttachShader(program, s);
   glDeleteShader(s);
}

static GLuint
create_program(const struct mode *mode)
{
   GLuint program = glCreateProgram();
   attach(program, GL_VERTEX_SHADER, vs_source, mode);
   if (mode->tess) {
      attach(program, GL_TESS_CONTROL_SHADER, tcs_source, mode);
      attach(program, GL_TESS_EVALUATION_SHADER, tes_source, mode);
   }
   if (mode->geom)
      attach(program, GL_GEOMETRY_SHADER, gs_source, mode);
   attach(program, GL_FRAGMENT_SHADER, fs_source, mode);
   if (mode->xfb) {
      static const char *varyings[] = {"gl_Position"};
      glTransformFeedbackVaryings(program, 1, varyings, GL_INTERLEAVED_ATTRIBS);
   }
   glLinkProgram(program);
   GLint ok;
   glGetProgramiv(program, GL_LINK_STATUS, &ok);
   if (!ok) {
      char log[1024];
      glGetProgramInfoLog(program, sizeof(log), NULL, log);
      fprintf(stderr, "%s: %s\n", mode->name, log);
      exit(2);
   }
   return program;
}

/* A shader that writes an index uses viewport 2. The others are then tiny, so
 * that a draw in the wrong one cannot look right. */
static void
set_viewport(const struct mode *mode, const struct viewport *vp)
{
   glViewport(vp->x, vp->y, vp->width, vp->height);
   if (mode->index) {
      glViewport(0, 0, 1, 1);
      viewport_indexed(2, vp->x, vp->y, vp->width, vp->height);
   }
}

static void
render(const struct mode *mode, GLuint program, const struct viewport *vp,
       const double corner[3][3])
{
   float corners[3][4] = {{0}};
   for (unsigned i = 0; i < 3; ++i) {
      for (unsigned c = 0; c < 3; ++c)
         corners[i][c] = corner[i][c];
   }

   glDisable(GL_SCISSOR_TEST);
   glClear(GL_COLOR_BUFFER_BIT);
   glEnable(GL_SCISSOR_TEST);
   glUniform4fv(glGetUniformLocation(program, "corner"), 3, &corners[0][0]);
   for (unsigned band = 0; band < 3; ++band) {
      const struct viewport *v = band == 1 ? vp : &ordinary;
      set_viewport(mode, v);
      glScissor(0, band * BAND, SIZE, BAND);
      glUniform4f(glGetUniformLocation(program, "viewport"), v->x, v->y,
                  v->width, v->height);
      if (mode->xfb) {
         glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 1, band * 9 * 16,
                           9 * 16);
         glBeginTransformFeedback(GL_TRIANGLES);
      }
      /* More than two triangles, so that no driver takes a shortcut. */
      if (mode->primitive == GL_LINES) {
         for (unsigned i = 0; i < 3; ++i)
            glDrawArrays(GL_LINES, i, 2);
      } else {
         glDrawArrays(mode->primitive, 0, 9);
      }
      if (mode->xfb)
         glEndTransformFeedback();
   }
   glReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_FLOAT, pixels);
   CHECK(glGetError() == GL_NO_ERROR);
}

/* The positions that all three draws have captured. */
static unsigned
check_bands(const struct viewport *vp, const double corner[3][3], double z_from)
{
   const float (*positions)[4] = glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER,
                                                  0, 27 * 16, GL_MAP_READ_BIT);
   CHECK(positions);
   unsigned wrong = 0;
   for (unsigned band = 0; band < 3; ++band)
      wrong += check_captured(positions + band * 9, 9,
                              band == 1 ? vp : &ordinary, corner, z_from);
   glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER);
   return wrong;
}

int
main(int argc, char **argv)
{
   static const struct {
      const char *name;
      struct viewport vp;
   } viewports[] = {
      {"all of the largest framebuffer", {0, 0, 16384, 16384}},
      {"4K, 3 times, the middle", {-3840, -2160, 11520, 6480}},
      {"4K, 4 times, a corner", {-11520, -6480, 15360, 8640}},
      {"4K, 4 times, the other corner", {0, 0, 15360, 8640}},
      {"wide", {-15900, -20, 16384, 420}},
      {"high", {-20, -15900, 420, 16384}},
      {"far left and below", {-15900, -15900, 16384, 16384}},
      /* Like the ordinary one, so that only x changes between them. */
      {"wide, as high as the framebuffer", {-15900, 0, 16384, SIZE}},
   };
   unsigned wrong = 0, draws = 0, have = 0;

   setvbuf(stdout, NULL, _IOLBF, 0);
   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                          EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(dpy, NULL, NULL) && eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3,
                             EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
   EGLContext ctx =
      eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attribs);
   CHECK(ctx && eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
   printf("%s, %s\n", glGetString(GL_RENDERER), glGetString(GL_VERSION));
   CHECK(has_extension("GL_EXT_color_buffer_float"));

   if (has_extension("GL_OES_viewport_array")) {
      viewport_indexed = (PFNGLVIEWPORTINDEXEDFOESPROC)eglGetProcAddress(
         "glViewportIndexedfOES");
      have |= NEED_INDEX;
   }
   if (has_extension("GL_EXT_clip_cull_distance"))
      have |= NEED_CLIP;
   if (has_extension("GL_EXT_clip_control")) {
      clip_control =
         (PFNGLCLIPCONTROLEXTPROC)eglGetProcAddress("glClipControlEXT");
      have |= NEED_CLIP_CONTROL;
   }

   GLuint tex, fb, buffer;
   glGenTextures(1, &tex);
   glBindTexture(GL_TEXTURE_2D, tex);
   glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, SIZE, SIZE);
   glGenFramebuffers(1, &fb);
   glBindFramebuffer(GL_FRAMEBUFFER, fb);
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                          tex, 0);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   glGenBuffers(1, &buffer);
   glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buffer);
   glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, 27 * 16, NULL, GL_DYNAMIC_READ);
   glPatchParameteri(GL_PATCH_VERTICES, 3);

   for (unsigned m = 0; m < ARRAY_SIZE(modes); ++m) {
      const struct mode *mode = &modes[m];
      if (mode->need & ~have) {
         printf("%s: skipped, not supported\n", mode->name);
         continue;
      }

      const struct look look = {
         .primitive = mode->primitive == GL_POINTS  ? POINTS
                      : mode->primitive == GL_LINES ? LINES
                                                    : TRIANGLES,
         .clip = mode->need & NEED_CLIP,
         .samples = 1,
         .list = argc > 1 && !strcmp(argv[1], "list"),
      };
      GLuint program = create_program(mode);
      glUseProgram(program);
      glUniform1f(glGetUniformLocation(program, "point_size"), POINT_SIZE);
      glUniform1f(glGetUniformLocation(program, "z_from"),
                  mode->upper_left ? 0.0f : -1.0f);
      glUniform1f(glGetUniformLocation(program, "up"),
                  mode->upper_left ? -1.0f : 1.0f);
      if (look.clip)
         glEnable(GL_CLIP_DISTANCE0_EXT);
      if (mode->upper_left)
         clip_control(GL_UPPER_LEFT_EXT, GL_ZERO_TO_ONE_EXT);

      unsigned mode_wrong = 0;
      double worst = 0;
      for (unsigned v = 0; v < ARRAY_SIZE(viewports); ++v) {
         const struct viewport *vp = &viewports[v].vp;
         unsigned viewport_wrong = 0, sum_captured = 0;
         struct result sum = {0};
         for (unsigned i = 0; i < SHAPES; ++i) {
            double corner[3][3];
            shape(look.primitive, vp, i, corner);
            render(mode, program, vp, corner);
            const struct result r = check_pixels(&look, pixels, corner);
            const unsigned captured =
               mode->xfb ? check_bands(vp, corner, -1) : 0;
            ++draws;
            viewport_wrong +=
               r.missing || r.extra || r.moved || r.depth || captured;
            sum.missing += r.missing;
            sum.extra += r.extra;
            sum.moved += r.moved;
            sum.depth += r.depth;
            sum.ordinary += r.ordinary;
            sum_captured += captured;
            worst = fmax(worst, r.worst);
         }
         if (viewport_wrong)
            printf("%s, %s: %u of %u wrong: %u pixels missing, %u too many, %u "
                   "with a wrong position, %u with a wrong depth (%u of all "
                   "these in the ordinary viewports), %u captured vertices\n",
                   mode->name, viewports[v].name, viewport_wrong, SHAPES,
                   sum.missing, sum.extra, sum.moved, sum.depth, sum.ordinary,
                   sum_captured);
         mode_wrong += viewport_wrong;
      }
      printf("%s: %u of %u wrong, positions at most %.3f pixels off\n",
             mode->name, mode_wrong, (unsigned)(SHAPES * ARRAY_SIZE(viewports)),
             worst);
      wrong += mode_wrong;

      if (look.clip)
         glDisable(GL_CLIP_DISTANCE0_EXT);
      if (mode->upper_left)
         clip_control(GL_LOWER_LEFT_EXT, GL_NEGATIVE_ONE_TO_ONE_EXT);
      glDeleteProgram(program);
   }

   printf("%s: %u of %u wrong\n", wrong ? "FAIL" : "PASS", wrong, draws);
   return wrong ? 1 : 0;
}
