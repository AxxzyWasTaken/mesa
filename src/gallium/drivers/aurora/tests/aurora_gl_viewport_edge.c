/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-viewport-edge: draws in viewports that have an edge between two
 * pixels, checked pixel by pixel. Needs the GPU, run it by hand.
 *
 * A triangle that goes past the viewport on all sides must draw the samples in
 * the viewport, and no others. With one sample, that is the center of a pixel.
 * With four, an edge can be between the samples of a pixel, and the resolved
 * image tells how many of them the triangle has drawn. To see which ones, it is
 * also drawn with a mask for one sample at a time. A line must still draw the
 * pixels at the edges, also between two such triangles in the same render.
 *
 * Exit status: 0 pass, 1 fail, 2 error, 77 skipped (no viewport arrays).
 */
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>

/* After gl31.h, as it uses its types. */
#include <GLES2/gl2ext.h>

#define SIZE        128
#define MAX_SAMPLES 4
#define ALL_SAMPLES UINT32_MAX

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s failed: EGL 0x%x\n", #cond, eglGetError());       \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

static const char *vs_source =
   "#version 310 es\n"
   "layout(location = 0) uniform highp vec2 pos[3];\n"
   "void main() { gl_Position = vec4(pos[gl_VertexID], 0.0, 1.0); }\n";

static const char *fs_source = "#version 310 es\n"
                               "uniform lowp vec4 color;\n"
                               "layout(location = 0) out lowp vec4 result;\n"
                               "void main() { result = color; }\n";

static PFNGLVIEWPORTINDEXEDFOESPROC viewport_indexed;
static uint8_t pixels[SIZE][SIZE][4];

struct viewport {
   float x, y, width, height;
};

struct target {
   GLuint fb;
   int samples;
   /* In 1/256 pixel. */
   int positions[MAX_SAMPLES][2];
};

static GLuint
shader(GLenum type, const char *source)
{
   GLuint s = glCreateShader(type);
   glShaderSource(s, 1, &source, NULL);
   glCompileShader(s);
   GLint ok;
   glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
   CHECK(ok);
   return s;
}

/* The positions are in pixels. */
static void
draw(const struct viewport *vp, GLenum mode, unsigned count,
     const float pos[3][2])
{
   float ndc[3][2] = {0};
   for (unsigned i = 0; i < count; ++i) {
      ndc[i][0] = (pos[i][0] - vp->x) / vp->width * 2 - 1;
      ndc[i][1] = (pos[i][1] - vp->y) / vp->height * 2 - 1;
   }
   glUniform2fv(0, 3, &ndc[0][0]);
   glDrawArrays(mode, 0, count);
}

static bool
inside(unsigned p, int position, float start, float size)
{
   /* The hardware rounds to 1/256 pixel. */
   const int a = floorf(start * 256.0f + 0.5f);
   const int b = floorf((start + size) * 256.0f + 0.5f);
   const int at = p * 256 + position;
   return at >= a && at < b;
}

/* Draws to @target, and resolves it to @single if they are not the same. */
static bool
test(const struct target *target, const struct target *single,
     const struct viewport *vp, GLbitfield mask, bool with_line)
{
   static const float triangle[3][2] = {{-160, -160}, {480, -160}, {-160, 480}};
   static const float line[3][2] = {{-20, 50.5f}, {150, 50.5f}};
   const unsigned first = floorf(vp->x), end = floorf(vp->x + vp->width);
   const int samples = target->samples;

   glBindFramebuffer(GL_FRAMEBUFFER, target->fb);
   glClear(GL_COLOR_BUFFER_BIT);
   glSampleMaski(0, mask);
   viewport_indexed(0, vp->x, vp->y, vp->width, vp->height);
   draw(vp, GL_TRIANGLES, 3, triangle);
   if (with_line)
      draw(vp, GL_LINES, 2, line);
   draw(vp, GL_TRIANGLES, 3, triangle);
   if (target != single) {
      glBindFramebuffer(GL_DRAW_FRAMEBUFFER, single->fb);
      glBlitFramebuffer(0, 0, SIZE, SIZE, 0, 0, SIZE, SIZE, GL_COLOR_BUFFER_BIT,
                        GL_NEAREST);
      glBindFramebuffer(GL_READ_FRAMEBUFFER, single->fb);
   }
   glReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
   CHECK(glGetError() == GL_NO_ERROR);

   unsigned bad = 0, too_many = 0, x0 = 0, y0 = 0;
   int want0 = 0;
   for (unsigned y = 0; y < SIZE; ++y) {
      for (unsigned x = 0; x < SIZE; ++x) {
         int count = 0;
         for (int s = 0; s < samples; ++s) {
            count += (mask >> s & 1) &&
                     inside(x, target->positions[s][0], vp->x, vp->width) &&
                     inside(y, target->positions[s][1], vp->y, vp->height);
         }
         /* The line can also draw the pixel that it leaves the viewport in. */
         if (with_line && y == 50) {
            if (x == end)
               continue;
            if (x >= first && x < end)
               count = samples;
         }
         /* The resolve can round the average of some of the samples. */
         const int want = count * 255 / samples, got = pixels[y][x][0];
         if (abs(got - want) <= (count % samples ? 2 : 0))
            continue;
         too_many += got > want;
         if (!bad++) {
            x0 = x;
            y0 = y;
            want0 = want;
         }
      }
   }
   printf("%s %dx triangles%s", bad ? "FAIL" : "ok  ", samples,
          with_line ? " and a line" : "");
   if (mask != ALL_SAMPLES)
      printf(", sample mask %#x", mask);
   printf(", viewport {%g, %g, %g, %g}: %u wrong pixels", vp->x, vp->y,
          vp->width, vp->height, bad);
   if (bad)
      printf(", %u with too many samples, the first is (%u, %u) = %u, not %d",
             too_many, x0, y0, pixels[y0][x0][0], want0);
   printf("\n");
   return !bad;
}

static struct target
create_target(int samples)
{
   struct target t = {.samples = samples, .positions = {{128, 128}}};
   GLuint rb;
   GLint got;

   glGenRenderbuffers(1, &rb);
   glBindRenderbuffer(GL_RENDERBUFFER, rb);
   glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples > 1 ? samples : 0,
                                    GL_RGBA8, SIZE, SIZE);
   glGenFramebuffers(1, &t.fb);
   glBindFramebuffer(GL_FRAMEBUFFER, t.fb);
   glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                             GL_RENDERBUFFER, rb);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   glGetIntegerv(GL_SAMPLES, &got);
   CHECK(got == (samples > 1 ? samples : 0));

   for (int s = 0; samples > 1 && s < samples; ++s) {
      GLfloat position[2];
      glGetMultisamplefv(GL_SAMPLE_POSITION, s, position);
      for (unsigned c = 0; c < 2; ++c)
         t.positions[s][c] = floorf(position[c] * 256.0f + 0.5f);
   }
   CHECK(glGetError() == GL_NO_ERROR);
   return t;
}

int
main(void)
{
   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                          EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(dpy, NULL, NULL) && eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint attribs[] = {EGL_CONTEXT_MAJOR_VERSION, 3,
                             EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
   EGLContext ctx =
      eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attribs);
   CHECK(ctx && eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
   printf("%s\n", glGetString(GL_RENDERER));

   /* glViewport() only takes whole pixels. */
   if (!strstr((const char *)glGetString(GL_EXTENSIONS),
               "GL_OES_viewport_array")) {
      printf("SKIP no GL_OES_viewport_array\n");
      return 77;
   }
   viewport_indexed =
      (PFNGLVIEWPORTINDEXEDFOESPROC)eglGetProcAddress("glViewportIndexedfOES");
   CHECK(viewport_indexed);

   GLuint program = glCreateProgram();
   glAttachShader(program, shader(GL_VERTEX_SHADER, vs_source));
   glAttachShader(program, shader(GL_FRAGMENT_SHADER, fs_source));
   glLinkProgram(program);
   GLint ok;
   glGetProgramiv(program, GL_LINK_STATUS, &ok);
   CHECK(ok);
   glUseProgram(program);
   glUniform4f(glGetUniformLocation(program, "color"), 1, 1, 1, 1);

   const struct target single = create_target(1);
   const struct target multi = create_target(MAX_SAMPLES);
   glEnable(GL_SAMPLE_MASK);

   static const struct viewport viewports[] = {
      /* From the bug report, to the center of a pixel, past the target, and
       * whole edges. */
      {10.7f, 10.7f, 89.5f, 89.5f},
      {10.3f, 10.3f, 90.2f, 90.2f},
      {-20.4f, 20.6f, 200, 90.7f},
      {10, 20, 90, 70},
   };
   unsigned failures = 0;
   for (unsigned i = 0; i < sizeof(viewports) / sizeof(viewports[0]); ++i) {
      const struct viewport *vp = &viewports[i];
      for (unsigned m = 0; m < 2; ++m) {
         const struct target *target = m ? &multi : &single;
         failures += !test(target, &single, vp, ALL_SAMPLES, false);
         if (i < 2)
            failures += !test(target, &single, vp, ALL_SAMPLES, true);
      }
      for (unsigned s = 0; s < MAX_SAMPLES; ++s)
         failures += !test(&multi, &single, vp, 1u << s, false);
   }
   printf("%s\n", failures ? "FAIL" : "PASS");
   return failures ? 1 : 0;
}
