/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* glClear covers all layers of each attachment, also if depth and stencil have
 * fewer layers than the colours. With a scissor or a colour mask, the state
 * tracker clears with a draw, and a render with depth or stencil only has the
 * layers of that attachment. Check the layers of the renders that the driver
 * submits. (asahi-*-zs-layers checks the other clears.)
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <xf86drm.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>
#include "drm-uapi/asahi_drm.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

#define EGL_FUNCTIONS(F)                                                       \
   F(PFNEGLGETPROCADDRESSPROC, eglGetProcAddress)                              \
   F(PFNEGLGETPLATFORMDISPLAYPROC, eglGetPlatformDisplay)                      \
   F(PFNEGLINITIALIZEPROC, eglInitialize)                                      \
   F(PFNEGLBINDAPIPROC, eglBindAPI)                                            \
   F(PFNEGLCREATECONTEXTPROC, eglCreateContext)                                \
   F(PFNEGLMAKECURRENTPROC, eglMakeCurrent)                                    \
   F(PFNEGLTERMINATEPROC, eglTerminate)

#define GL_FUNCTIONS(F)                                                        \
   F(PFNGLATTACHSHADERPROC, glAttachShader)                                    \
   F(PFNGLBINDFRAMEBUFFERPROC, glBindFramebuffer)                              \
   F(PFNGLBINDTEXTUREPROC, glBindTexture)                                      \
   F(PFNGLBINDVERTEXARRAYPROC, glBindVertexArray)                              \
   F(PFNGLCHECKFRAMEBUFFERSTATUSPROC, glCheckFramebufferStatus)                \
   F(PFNGLCLEARPROC, glClear)                                                  \
   F(PFNGLCOLORMASKPROC, glColorMask)                                          \
   F(PFNGLCOMPILESHADERPROC, glCompileShader)                                  \
   F(PFNGLCREATEPROGRAMPROC, glCreateProgram)                                  \
   F(PFNGLCREATESHADERPROC, glCreateShader)                                    \
   F(PFNGLDISABLEPROC, glDisable)                                              \
   F(PFNGLDRAWARRAYSPROC, glDrawArrays)                                        \
   F(PFNGLENABLEPROC, glEnable)                                                \
   F(PFNGLFINISHPROC, glFinish)                                                \
   F(PFNGLFRAMEBUFFERTEXTUREPROC, glFramebufferTexture)                        \
   F(PFNGLGENFRAMEBUFFERSPROC, glGenFramebuffers)                              \
   F(PFNGLGENTEXTURESPROC, glGenTextures)                                      \
   F(PFNGLGENVERTEXARRAYSPROC, glGenVertexArrays)                              \
   F(PFNGLGETERRORPROC, glGetError)                                            \
   F(PFNGLGETPROGRAMIVPROC, glGetProgramiv)                                    \
   F(PFNGLLINKPROGRAMPROC, glLinkProgram)                                      \
   F(PFNGLSCISSORPROC, glScissor)                                              \
   F(PFNGLSHADERSOURCEPROC, glShaderSource)                                    \
   F(PFNGLTEXSTORAGE3DPROC, glTexStorage3D)                                    \
   F(PFNGLUSEPROGRAMPROC, glUseProgram)                                        \
   F(PFNGLVIEWPORTPROC, glViewport)

#define DECLARE(type, name) static type p_##name;
EGL_FUNCTIONS(DECLARE)
GL_FUNCTIONS(DECLARE)

#define SIZE   128
#define COLORS 6

/* The layers of the renders without and with depth or stencil: of the largest
 * one, or of all of them if the driver renders each layer on its own (M5) */
static unsigned num_renders, color_layers, zs_layers;
static bool one_layer_renders;

/* The driver calls this one, not that of libdrm. */
__attribute__((visibility("default"))) int
drmIoctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));

   if (request != DRM_IOCTL_ASAHI_SUBMIT || ret)
      return ret;

   const struct drm_asahi_submit *submit = arg;
   const uint8_t *data = (const uint8_t *)(uintptr_t)submit->cmdbuf;
   struct drm_asahi_cmd_header h;
   for (size_t i = 0; i + sizeof(h) <= submit->cmdbuf_size;
        i += sizeof(h) + h.size) {
      memcpy(&h, data + i, sizeof(h));
      CHECK(h.size <= submit->cmdbuf_size - i - sizeof(h));
      if (h.cmd_type != DRM_ASAHI_CMD_RENDER)
         continue;

      struct drm_asahi_cmd_render r = {0};
      memcpy(&r, data + i + sizeof(h), h.size < sizeof(r) ? h.size : sizeof(r));
      unsigned *layers =
         r.depth.base || r.stencil.base ? &zs_layers : &color_layers;
      if (one_layer_renders)
         *layers += r.layers;
      else if (r.layers > *layers)
         *layers = r.layers;
      num_renders++;
   }
   return ret;
}

static GLuint
create_texture(GLenum format, unsigned layers)
{
   GLuint texture;
   p_glGenTextures(1, &texture);
   p_glBindTexture(GL_TEXTURE_2D_ARRAY, texture);
   p_glTexStorage3D(GL_TEXTURE_2D_ARRAY, 1, format, SIZE, SIZE, layers);
   return texture;
}

static void
use_program(void)
{
   static const char *const sources[] = {
      "#version 410 core\n"
      "void main() { gl_Position = vec4(gl_VertexID & 1, gl_VertexID >> 1, "
      "0.0, 1.0); }\n",
      "#version 410 core\n"
      "out vec4 color;\n"
      "void main() { color = vec4(1.0); }\n",
   };
   const GLuint program = p_glCreateProgram();
   for (unsigned i = 0; i < 2; ++i) {
      GLuint shader =
         p_glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      p_glShaderSource(shader, 1, &sources[i], NULL);
      p_glCompileShader(shader);
      p_glAttachShader(program, shader);
   }
   p_glLinkProgram(program);
   GLint linked = GL_FALSE;
   p_glGetProgramiv(program, GL_LINK_STATUS, &linked);
   CHECK(linked);
   p_glUseProgram(program);

   GLuint array;
   p_glGenVertexArrays(1, &array);
   p_glBindVertexArray(array);
}

static bool
test(const char *name, GLbitfield buffers, bool scissor, bool mask, bool draw,
     unsigned zs)
{
   GLuint framebuffer;
   p_glGenFramebuffers(1, &framebuffer);
   p_glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   p_glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0,
                          create_texture(GL_RGBA8, COLORS), 0);
   p_glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT,
                          create_texture(GL_DEPTH32F_STENCIL8, zs), 0);
   CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   p_glFinish();
   num_renders = color_layers = zs_layers = 0;

   /* The clear must not lose layers to a draw before it or after it. */
   if (draw)
      p_glDrawArrays(GL_TRIANGLES, 0, 3);

   (scissor ? p_glEnable : p_glDisable)(GL_SCISSOR_TEST);
   p_glColorMask(GL_TRUE, !mask, GL_TRUE, GL_TRUE);
   p_glClear(buffers);
   p_glDisable(GL_SCISSOR_TEST);
   p_glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

   if (draw)
      p_glDrawArrays(GL_TRIANGLES, 0, 3);
   p_glFinish();
   CHECK(p_glGetError() == GL_NO_ERROR);

   /* A colour mask leaves depth and stencil to the driver, which may clear them
    * without a render. With as many layers, everything may be in one render. */
   const bool color = buffers & GL_COLOR_BUFFER_BIT;
   unsigned depth = 0;
   if (scissor && (buffers & ~GL_COLOR_BUFFER_BIT))
      depth = zs;
   else if (draw)
      depth = one_layer_renders ? 1 : zs;
   unsigned most = color_layers;
   if (zs == COLORS && one_layer_renders)
      most += zs_layers;
   else if (zs == COLORS && zs_layers > most)
      most = zs_layers;
   const bool ok = num_renders && (!color || most >= COLORS) &&
                   zs_layers >= depth &&
                   (one_layer_renders || (most <= COLORS && zs_layers <= zs));
   printf("%s: %s%s, %u depth layers: %u renders, %u layers without depth and "
          "%u with it\n",
          ok ? "ok" : "FAIL", name, draw ? " between draws" : "", zs,
          num_renders, color_layers, zs_layers);
   return ok;
}

int
main(int argc, char **argv)
{
   one_layer_renders = argc > 1 && !strcmp(argv[1], "one-layer-renders");

   void *egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
   CHECK(egl);
#define LOAD_EGL(type, name)                                                   \
   p_##name = (type)dlsym(egl, #name);                                         \
   CHECK(p_##name);
   EGL_FUNCTIONS(LOAD_EGL)

   EGLDisplay display = p_eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                                EGL_DEFAULT_DISPLAY, NULL);
   CHECK(p_eglInitialize(display, NULL, NULL));
   CHECK(p_eglBindAPI(EGL_OPENGL_API));
   const EGLint attribs[] = {
      EGL_CONTEXT_MAJOR_VERSION, 4, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE,
   };
   EGLContext context =
      p_eglCreateContext(display, NULL, EGL_NO_CONTEXT, attribs);
   CHECK(context != EGL_NO_CONTEXT);
   CHECK(p_eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context));

#define LOAD_GL(type, name)                                                    \
   p_##name = (type)p_eglGetProcAddress(#name);                                \
   CHECK(p_##name);
   GL_FUNCTIONS(LOAD_GL)

   use_program();
   p_glViewport(0, 0, SIZE, SIZE);
   p_glScissor(8, 8, 64, 64);
   p_glEnable(GL_DEPTH_TEST);

   const GLbitfield c = GL_COLOR_BUFFER_BIT;
   const GLbitfield zs = GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT;
   bool ok = true;
   static const unsigned zs_layer_counts[] = {1, 2, COLORS};
   for (unsigned i = 0; i < 3; ++i) {
      const unsigned layers = zs_layer_counts[i];
      for (unsigned draw = 0; draw < 2; ++draw) {
         ok &= test("scissor", c | zs, true, false, draw, layers);
         ok &= test("scissor, only colour", c, true, false, draw, layers);
         ok &= test("scissor, only depth", zs, true, false, draw, layers);
         ok &= test("colour mask", c | zs, false, true, draw, layers);
         ok &= test("colour mask, only colour", c, false, true, draw, layers);
      }
   }

   CHECK(p_eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                          EGL_NO_CONTEXT));
   CHECK(p_eglTerminate(display));
   return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
