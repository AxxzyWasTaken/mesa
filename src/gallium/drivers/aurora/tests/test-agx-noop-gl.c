/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* GALLIUM_NOOP=1 wraps the driver's screen. Optional screen callbacks that the
 * driver leaves NULL have to stay NULL in the wrapper, because the state
 * tracker checks the wrapper's pointer. Link and draw through EGL, then query
 * the device LUID, which reach two of them (finalize_nir, get_device_luid).
 */
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <GLES2/gl2ext.h>
#include <GLES3/gl31.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%u: %s\n", __FILE__, __LINE__, #x);               \
         exit(EXIT_FAILURE);                                                   \
      }                                                                        \
   } while (0)

#define EGL_FUNC(type, name)                                                   \
   type name = (type)dlsym(egl, #name);                                        \
   CHECK(name)

#define GL_FUNC(type, name)                                                    \
   type name = (type)eglGetProcAddress(#name);                                 \
   CHECK(name)

int
main(void)
{
   void *egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
   CHECK(egl);
   EGL_FUNC(PFNEGLGETPROCADDRESSPROC, eglGetProcAddress);
   EGL_FUNC(PFNEGLGETPLATFORMDISPLAYPROC, eglGetPlatformDisplay);
   EGL_FUNC(PFNEGLINITIALIZEPROC, eglInitialize);
   EGL_FUNC(PFNEGLBINDAPIPROC, eglBindAPI);
   EGL_FUNC(PFNEGLCREATECONTEXTPROC, eglCreateContext);
   EGL_FUNC(PFNEGLMAKECURRENTPROC, eglMakeCurrent);
   EGL_FUNC(PFNEGLDESTROYCONTEXTPROC, eglDestroyContext);
   EGL_FUNC(PFNEGLTERMINATEPROC, eglTerminate);

   EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                              EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(display, NULL, NULL));
   CHECK(eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint attribs[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
   EGLContext context =
      eglCreateContext(display, NULL, EGL_NO_CONTEXT, attribs);
   CHECK(context != EGL_NO_CONTEXT);
   CHECK(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context));

   GL_FUNC(PFNGLGETSTRINGPROC, glGetString);
   GL_FUNC(PFNGLGETERRORPROC, glGetError);
   GL_FUNC(PFNGLGETINTEGERVPROC, glGetIntegerv);
   GL_FUNC(PFNGLGETINTEGERI_VPROC, glGetIntegeri_v);
   GL_FUNC(PFNGLCREATESHADERPROC, glCreateShader);
   GL_FUNC(PFNGLSHADERSOURCEPROC, glShaderSource);
   GL_FUNC(PFNGLCOMPILESHADERPROC, glCompileShader);
   GL_FUNC(PFNGLCREATEPROGRAMPROC, glCreateProgram);
   GL_FUNC(PFNGLATTACHSHADERPROC, glAttachShader);
   GL_FUNC(PFNGLLINKPROGRAMPROC, glLinkProgram);
   GL_FUNC(PFNGLGETPROGRAMIVPROC, glGetProgramiv);
   GL_FUNC(PFNGLUSEPROGRAMPROC, glUseProgram);
   GL_FUNC(PFNGLGENTEXTURESPROC, glGenTextures);
   GL_FUNC(PFNGLBINDTEXTUREPROC, glBindTexture);
   GL_FUNC(PFNGLTEXIMAGE2DPROC, glTexImage2D);
   GL_FUNC(PFNGLGENFRAMEBUFFERSPROC, glGenFramebuffers);
   GL_FUNC(PFNGLBINDFRAMEBUFFERPROC, glBindFramebuffer);
   GL_FUNC(PFNGLFRAMEBUFFERTEXTURE2DPROC, glFramebufferTexture2D);
   GL_FUNC(PFNGLCHECKFRAMEBUFFERSTATUSPROC, glCheckFramebufferStatus);
   GL_FUNC(PFNGLVIEWPORTPROC, glViewport);
   GL_FUNC(PFNGLCLEARPROC, glClear);
   GL_FUNC(PFNGLENABLEVERTEXATTRIBARRAYPROC, glEnableVertexAttribArray);
   GL_FUNC(PFNGLVERTEXATTRIBPOINTERPROC, glVertexAttribPointer);
   GL_FUNC(PFNGLDRAWARRAYSPROC, glDrawArrays);
   GL_FUNC(PFNGLFLUSHPROC, glFlush);
   GL_FUNC(PFNGLFINISHPROC, glFinish);

   /* The test proves nothing if the wrapper is not in use. */
   const char *renderer = (const char *)glGetString(GL_RENDERER);
   CHECK(renderer && !strncmp(renderer, "NOOP", 4));

   const char *source[] = {
      "attribute vec4 pos; void main() { gl_Position = pos; }",
      "precision mediump float; void main() { gl_FragColor = vec4(1.0); }",
   };
   GLuint program = glCreateProgram();
   for (unsigned i = 0; i < 2; ++i) {
      GLuint shader =
         glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      glShaderSource(shader, 1, &source[i], NULL);
      glCompileShader(shader);
      glAttachShader(program, shader);
   }
   glLinkProgram(program);
   GLint linked = GL_FALSE;
   glGetProgramiv(program, GL_LINK_STATUS, &linked);
   CHECK(linked);
   glUseProgram(program);

   GLuint texture, framebuffer;
   glGenTextures(1, &texture);
   glBindTexture(GL_TEXTURE_2D, texture);
   glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 16, 16, 0, GL_RGBA,
                GL_UNSIGNED_BYTE, NULL);
   glGenFramebuffers(1, &framebuffer);
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                          texture, 0);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);

   static const GLfloat triangle[] = {-1, -1, 3, -1, -1, 3};
   glViewport(0, 0, 16, 16);
   glClear(GL_COLOR_BUFFER_BIT);
   glEnableVertexAttribArray(0);
   glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, triangle);
   glDrawArrays(GL_TRIANGLES, 0, 3);
   glFlush();
   glFinish();
   CHECK(glGetError() == GL_NO_ERROR);

   GLint luid[2] = {-1, -1};
   glGetIntegerv(GL_DEVICE_LUID_EXT, luid);
   CHECK(glGetError() == GL_NO_ERROR);
   CHECK(luid[0] == 0 && luid[1] == 0);

   /* The node mask needs one of the win32 extensions, which are not offered. */
   GLint node_mask = -1;
   glGetIntegerv(GL_DEVICE_NODE_MASK_EXT, &node_mask);
   CHECK(glGetError() == GL_INVALID_ENUM);
   glGetIntegeri_v(GL_DEVICE_NODE_MASK_EXT, 0, &node_mask);
   CHECK(glGetError() == GL_INVALID_ENUM);
   CHECK(node_mask == -1);

   CHECK(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                        EGL_NO_CONTEXT));
   CHECK(eglDestroyContext(display, context));
   CHECK(eglTerminate(display));
   printf("PASS linked and drew on the no-op driver\n");
   return EXIT_SUCCESS;
}
