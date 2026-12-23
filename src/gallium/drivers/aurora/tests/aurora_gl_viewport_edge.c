/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-viewport-edge: draws in viewports that have an edge between two
 * pixels, checked pixel by pixel. Needs the GPU, run it by hand.
 *
 * A triangle that goes past the viewport on all sides must draw a pixel if and
 * only if its center is in the viewport. A line must still draw the pixels at
 * the edges, also between two such triangles in the same render.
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

#define SIZE 128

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
inside(unsigned p, float start, float size)
{
   /* The hardware rounds to 1/256 pixel. */
   const int a = floorf(start * 256.0f + 0.5f);
   const int b = floorf((start + size) * 256.0f + 0.5f);
   const int center = p * 256 + 128;
   return center >= a && center < b;
}

static unsigned
test(const struct viewport *vp, bool with_line)
{
   static const float triangle[3][2] = {{-160, -160}, {480, -160}, {-160, 480}};
   static const float line[3][2] = {{-20, 50.5f}, {150, 50.5f}};
   const unsigned first = floorf(vp->x), end = floorf(vp->x + vp->width);

   glClear(GL_COLOR_BUFFER_BIT);
   viewport_indexed(0, vp->x, vp->y, vp->width, vp->height);
   draw(vp, GL_TRIANGLES, 3, triangle);
   if (with_line)
      draw(vp, GL_LINES, 2, line);
   draw(vp, GL_TRIANGLES, 3, triangle);
   glReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
   CHECK(glGetError() == GL_NO_ERROR);

   unsigned bad = 0, x0 = 0, y0 = 0;
   for (unsigned y = 0; y < SIZE; ++y) {
      for (unsigned x = 0; x < SIZE; ++x) {
         bool want =
            inside(x, vp->x, vp->width) && inside(y, vp->y, vp->height);
         /* The line can also draw the pixel that it leaves the viewport in. */
         if (with_line && y == 50) {
            if (x == end)
               continue;
            want |= x >= first && x < end;
         }
         if ((pixels[y][x][0] == 255) != want && !bad++) {
            x0 = x;
            y0 = y;
         }
      }
   }
   printf("%s triangles%s, viewport {%g, %g, %g, %g}: %u wrong pixels",
          bad ? "FAIL" : "ok  ", with_line ? " and a line" : "", vp->x, vp->y,
          vp->width, vp->height, bad);
   if (bad)
      printf(", the first is (%u, %u)", x0, y0);
   printf("\n");
   return bad;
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

   GLuint tex, fb;
   glGenTextures(1, &tex);
   glBindTexture(GL_TEXTURE_2D, tex);
   glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, SIZE, SIZE);
   glGenFramebuffers(1, &fb);
   glBindFramebuffer(GL_FRAMEBUFFER, fb);
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                          tex, 0);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);

   static const struct viewport viewports[] = {
      /* From the bug report, to the center of a pixel, and whole edges. */
      {10.7f, 10.7f, 89.5f, 89.5f},
      {10.3f, 10.3f, 90.2f, 90.2f},
      {-20.4f, 20.6f, 200, 90.7f},
      {10, 20, 90, 70},
   };
   unsigned failures = 0;
   for (unsigned i = 0; i < sizeof(viewports) / sizeof(viewports[0]); ++i) {
      failures += test(&viewports[i], false) > 0;
      if (i < 2)
         failures += test(&viewports[i], true) > 0;
   }
   printf("%s\n", failures ? "FAIL" : "PASS");
   return failures ? 1 : 0;
}
