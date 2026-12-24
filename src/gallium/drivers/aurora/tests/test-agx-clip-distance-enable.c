/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* The hardware clips with every clip distance that a shader writes, and the
 * driver has no clip planes of its own. So the state tracker has to take away
 * the distances whose GL_CLIP_DISTANCEi is disabled, in a shader variant. Its
 * messages to a debug context name each variant that it compiles, and why.
 *
 * GALLIUM_NOOP=1 keeps the draws away from the simulated GPU.
 */
#include <dlfcn.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/glcorearb.h>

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
   F(PFNEGLDESTROYCONTEXTPROC, eglDestroyContext)                              \
   F(PFNEGLTERMINATEPROC, eglTerminate)

#define GL_FUNCTIONS(F)                                                        \
   F(PFNGLATTACHSHADERPROC, glAttachShader)                                    \
   F(PFNGLBINDFRAMEBUFFERPROC, glBindFramebuffer)                              \
   F(PFNGLBINDPROGRAMPIPELINEPROC, glBindProgramPipeline)                      \
   F(PFNGLBINDTEXTUREPROC, glBindTexture)                                      \
   F(PFNGLBINDVERTEXARRAYPROC, glBindVertexArray)                              \
   F(PFNGLCHECKFRAMEBUFFERSTATUSPROC, glCheckFramebufferStatus)                \
   F(PFNGLCOMPILESHADERPROC, glCompileShader)                                  \
   F(PFNGLCREATEPROGRAMPROC, glCreateProgram)                                  \
   F(PFNGLCREATESHADERPROC, glCreateShader)                                    \
   F(PFNGLDEBUGMESSAGECALLBACKPROC, glDebugMessageCallback)                    \
   F(PFNGLDELETESHADERPROC, glDeleteShader)                                    \
   F(PFNGLDISABLEPROC, glDisable)                                              \
   F(PFNGLDRAWARRAYSPROC, glDrawArrays)                                        \
   F(PFNGLENABLEPROC, glEnable)                                                \
   F(PFNGLFINISHPROC, glFinish)                                                \
   F(PFNGLFRAMEBUFFERTEXTURE2DPROC, glFramebufferTexture2D)                    \
   F(PFNGLGENFRAMEBUFFERSPROC, glGenFramebuffers)                              \
   F(PFNGLGENPROGRAMPIPELINESPROC, glGenProgramPipelines)                      \
   F(PFNGLGENTEXTURESPROC, glGenTextures)                                      \
   F(PFNGLGENVERTEXARRAYSPROC, glGenVertexArrays)                              \
   F(PFNGLGETERRORPROC, glGetError)                                            \
   F(PFNGLGETPROGRAMINFOLOGPROC, glGetProgramInfoLog)                          \
   F(PFNGLGETPROGRAMIVPROC, glGetProgramiv)                                    \
   F(PFNGLGETSTRINGPROC, glGetString)                                          \
   F(PFNGLLINKPROGRAMPROC, glLinkProgram)                                      \
   F(PFNGLPATCHPARAMETERIPROC, glPatchParameteri)                              \
   F(PFNGLPROGRAMPARAMETERIPROC, glProgramParameteri)                          \
   F(PFNGLSHADERSOURCEPROC, glShaderSource)                                    \
   F(PFNGLTEXIMAGE2DPROC, glTexImage2D)                                        \
   F(PFNGLTRANSFORMFEEDBACKVARYINGSPROC, glTransformFeedbackVaryings)          \
   F(PFNGLUSEPROGRAMPROC, glUseProgram)                                        \
   F(PFNGLUSEPROGRAMSTAGESPROC, glUseProgramStages)

#define DECLARE(type, name) static type p_##name;
EGL_FUNCTIONS(DECLARE)
GL_FUNCTIONS(DECLARE)

#define GLSL_CORE   "#version 410 core\n"
#define GLSL_COMPAT "#version 410 compatibility\n"
#define GLSL_ES                                                                \
   "#version 320 es\n"                                                         \
   "#extension GL_EXT_clip_cull_distance : require\n"                          \
   "precision highp float;\n"

#define VERTEX                                                                 \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   gl_Position = vec4(gl_VertexID);\n"                                     \
   "}\n"

/* A last stage before rasterization with two clip distances */
#define TWO_CLIP                                                               \
   "out float gl_ClipDistance[2];\n"                                           \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   gl_Position = vec4(gl_VertexID);\n"                                     \
   "   gl_ClipDistance[0] = gl_Position.x + 0.5;\n"                            \
   "   gl_ClipDistance[1] = gl_Position.y + 0.5;\n"                            \
   "}\n"

#define TWO_CLIP_ONE_CULL                                                      \
   "#extension GL_ARB_cull_distance : require\n"                               \
   "out float gl_ClipDistance[2];\n"                                           \
   "out float gl_CullDistance[1];\n"                                           \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   gl_Position = vec4(gl_VertexID);\n"                                     \
   "   gl_ClipDistance[0] = gl_Position.x + 0.5;\n"                            \
   "   gl_ClipDistance[1] = gl_Position.y + 0.5;\n"                            \
   "   gl_CullDistance[0] = gl_Position.z + 0.5;\n"                            \
   "}\n"

#define TWO_CLIP_SEPARATE                                                      \
   "out gl_PerVertex {\n"                                                      \
   "   vec4 gl_Position;\n"                                                    \
   "   float gl_ClipDistance[2];\n"                                            \
   "};\n"                                                                      \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   gl_Position = vec4(gl_VertexID);\n"                                     \
   "   gl_ClipDistance[0] = gl_Position.x + 0.5;\n"                            \
   "   gl_ClipDistance[1] = gl_Position.y + 0.5;\n"                            \
   "}\n"

#define GEOMETRY(declare, write)                                               \
   "layout(triangles) in;\n"                                                   \
   "layout(triangle_strip, max_vertices = 3) out;\n" declare                   \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   for (int i = 0; i < 3; ++i) {\n"                                        \
   "      gl_Position = gl_in[i].gl_Position;\n" write                         \
   "      EmitVertex();\n"                                                     \
   "   }\n"                                                                    \
   "}\n"

#define TESS_EVAL                                                              \
   "layout(triangles) in;\n"                                                   \
   "out float gl_ClipDistance[2];\n"                                           \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   gl_Position = gl_in[0].gl_Position + vec4(gl_TessCoord, 0.0);\n"        \
   "   gl_ClipDistance[0] = gl_Position.x + 0.5;\n"                            \
   "   gl_ClipDistance[1] = gl_Position.y + 0.5;\n"                            \
   "}\n"

#define FRAGMENT                                                               \
   "out vec4 color;\n"                                                         \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   color = vec4(1.0);\n"                                                   \
   "}\n"

#define FRAGMENT_READS                                                         \
   "in float gl_ClipDistance[2];\n"                                            \
   "out vec4 color;\n"                                                         \
   "void main()\n"                                                             \
   "{\n"                                                                       \
   "   color = vec4(gl_ClipDistance[0], gl_ClipDistance[1], 0.0, 1.0);\n"      \
   "}\n"

static unsigned nr_messages;
static char last_message[256];

static void APIENTRY
on_message(GLenum source, GLenum type, GLuint id, GLenum severity,
           GLsizei length, const GLchar *message, const void *data)
{
   /* Only variants for clip planes count, whatever else they are for. */
   if (!strstr(message, "shader variant") ||
       (!strstr(message, "clip_dist") && !strstr(message, "ucp,")))
      return;

   nr_messages++;
   snprintf(last_message, sizeof(last_message), "%s", message);
}

/* Draw with a mask of enabled planes. The draw has to compile one variant of
 * the named stage for the named reason, or none without a stage.
 */
static void
draw_mode(const char *name, GLenum mode, unsigned planes, const char *stage,
          const char *reason)
{
   for (unsigned i = 0; i < 8; ++i) {
      if (planes & (1u << i))
         p_glEnable(GL_CLIP_DISTANCE0 + i);
      else
         p_glDisable(GL_CLIP_DISTANCE0 + i);
   }

   nr_messages = 0;
   last_message[0] = '\0';
   p_glDrawArrays(mode, 0, 3);
   p_glFinish();
   CHECK(p_glGetError() == GL_NO_ERROR);

   char start[64] = "";
   if (stage)
      snprintf(start, sizeof(start), "Compiling %s shader variant (", stage);

   if (nr_messages != (stage ? 1 : 0) ||
       strncmp(last_message, start, strlen(start)) ||
       (reason && !strstr(last_message, reason))) {
      fprintf(stderr, "%s, planes %#x: want %s %s, got %u variants: %s\n", name,
              planes, stage ? stage : "no variant", reason ? reason : "",
              nr_messages, last_message);
      exit(EXIT_FAILURE);
   }
}

static void
draw(const char *name, unsigned planes, const char *stage, const char *reason)
{
   draw_mode(name, GL_TRIANGLES, planes, stage, reason);
}

struct stage {
   GLenum type;
   const char *source;
};

static GLuint
link_program(const struct stage *stages, unsigned count, bool separable,
             const char *captured)
{
   GLuint program = p_glCreateProgram();
   for (unsigned i = 0; i < count; ++i) {
      GLuint shader = p_glCreateShader(stages[i].type);
      p_glShaderSource(shader, 1, &stages[i].source, NULL);
      p_glCompileShader(shader);
      p_glAttachShader(program, shader);
      p_glDeleteShader(shader);
   }
   if (captured)
      p_glTransformFeedbackVaryings(program, 1, &captured,
                                    GL_INTERLEAVED_ATTRIBS);
   p_glProgramParameteri(program, GL_PROGRAM_SEPARABLE, separable);
   p_glLinkProgram(program);

   GLint linked = GL_FALSE;
   p_glGetProgramiv(program, GL_LINK_STATUS, &linked);
   if (!linked) {
      char log[1024] = "";
      p_glGetProgramInfoLog(program, sizeof(log), NULL, log);
      fprintf(stderr, "%s\n", log);
   }
   CHECK(linked);
   return program;
}

static void
use_two(const char *vertex, const char *fragment, const char *captured)
{
   const struct stage stages[] = {
      {GL_VERTEX_SHADER, vertex},
      {GL_FRAGMENT_SHADER, fragment},
   };
   p_glUseProgram(link_program(stages, 2, false, captured));
}

static void
use_three(const char *vertex, GLenum type, const char *source,
          const char *fragment)
{
   const struct stage stages[] = {
      {GL_VERTEX_SHADER, vertex},
      {type, source},
      {GL_FRAGMENT_SHADER, fragment},
   };
   p_glUseProgram(link_program(stages, 3, false, NULL));
}

/* Each set of disabled distances takes one variant, and only once. */
static void
two_distances(const char *name, GLenum mode, const char *stage)
{
   draw_mode(name, mode, 0x3, NULL, NULL);
   draw_mode(name, mode, 0x1, stage, "disable_clip_dist,");
   draw_mode(name, mode, 0x2, stage, "disable_clip_dist,");
   draw_mode(name, mode, 0x0, stage, "drop_clip_dist,");

   for (unsigned i = 0; i < 12; ++i)
      draw_mode(name, mode, i & 3, NULL, NULL);

   /* Planes without a distance do not matter. */
   draw_mode(name, mode, 0x81, NULL, NULL);
   draw_mode(name, mode, 0x83, NULL, NULL);
}

static void
test_core(void)
{
   use_two(GLSL_CORE TWO_CLIP, GLSL_CORE FRAGMENT, NULL);
   two_distances("vertex shader", GL_TRIANGLES, "vertex");

   use_three(GLSL_CORE VERTEX, GL_GEOMETRY_SHADER,
             GLSL_CORE GEOMETRY("out float gl_ClipDistance[2];\n",
                                "      gl_ClipDistance[0] = 0.5 - i;\n"
                                "      gl_ClipDistance[1] = 1.5 - i;\n"),
             GLSL_CORE FRAGMENT);
   two_distances("geometry shader", GL_TRIANGLES, "geometry");

   p_glPatchParameteri(GL_PATCH_VERTICES, 3);
   use_three(GLSL_CORE VERTEX, GL_TESS_EVALUATION_SHADER, GLSL_CORE TESS_EVAL,
             GLSL_CORE FRAGMENT);
   two_distances("evaluation shader", GL_PATCHES, "tessellation evaluation");

   /* Without an enabled plane, the outputs cannot go if something else needs
    * them. */
   use_two(GLSL_CORE TWO_CLIP_ONE_CULL, GLSL_CORE FRAGMENT, NULL);
   draw("cull distance", 0x3, NULL, NULL);
   draw("cull distance", 0x0, "vertex", "disable_clip_dist,");
   draw("cull distance", 0x1, "vertex", "disable_clip_dist,");

   use_two(GLSL_CORE TWO_CLIP, GLSL_CORE FRAGMENT_READS, NULL);
   draw("read by the fragment shader", 0x0, "vertex", "disable_clip_dist,");

   use_two(GLSL_CORE TWO_CLIP, GLSL_CORE FRAGMENT, "gl_Position");
   draw("captured position", 0x0, "vertex", "disable_clip_dist,");

   /* What transform feedback captures has to keep its value. */
   use_two(GLSL_CORE TWO_CLIP, GLSL_CORE FRAGMENT, "gl_ClipDistance[1]");
   draw("captured distance", 0x1, NULL, NULL);
   draw("captured distance", 0x2, "vertex", "disable_clip_dist,");
   draw("captured distance", 0x0, NULL, NULL);

   use_two(GLSL_CORE TWO_CLIP, GLSL_CORE FRAGMENT, "gl_ClipDistance");
   draw("captured distances", 0x1, NULL, NULL);
}

/* A vertex, a geometry and a fragment shader, each in a program of its own */
static GLuint
use_separate(const struct stage *stages)
{
   static const GLbitfield bits[] = {
      GL_VERTEX_SHADER_BIT, GL_GEOMETRY_SHADER_BIT, GL_FRAGMENT_SHADER_BIT,
   };
   GLuint pipeline;

   p_glUseProgram(0);
   p_glGenProgramPipelines(1, &pipeline);
   p_glBindProgramPipeline(pipeline);
   for (unsigned i = 0; i < 3; ++i)
      p_glUseProgramStages(pipeline, bits[i],
                           link_program(&stages[i], 1, true, NULL));
   return pipeline;
}

/* The vertex shader needs its variant once the geometry shader is gone. */
static void
test_separate(void)
{
   static const struct stage stages[] = {
      {GL_VERTEX_SHADER, GLSL_CORE TWO_CLIP_SEPARATE},
      {GL_GEOMETRY_SHADER,
       GLSL_CORE GEOMETRY("in gl_PerVertex {\n"
                          "   vec4 gl_Position;\n"
                          "   float gl_ClipDistance[2];\n"
                          "} gl_in[];\n"
                          "out gl_PerVertex {\n"
                          "   vec4 gl_Position;\n"
                          "};\n",
                          "")},
      {GL_FRAGMENT_SHADER, GLSL_CORE FRAGMENT},
   };
   const GLuint pipeline = use_separate(stages);

   draw("separate, with a geometry shader", 0x1, NULL, NULL);
   p_glUseProgramStages(pipeline, GL_GEOMETRY_SHADER_BIT, 0);
   draw("separate, without it", 0x1, "vertex", "disable_clip_dist,");
}

static void
test_es(void)
{
   use_two(GLSL_ES TWO_CLIP, GLSL_ES FRAGMENT, NULL);
   two_distances("GLES", GL_TRIANGLES, "vertex");
}

/* The compatibility profile has another way for user clip planes. */
static void
test_compat(void)
{
   use_two(GLSL_COMPAT TWO_CLIP, GLSL_COMPAT FRAGMENT, NULL);
   draw("compatibility profile", 0x1, "vertex", "ucp,");
   draw("compatibility profile", 0x0, "vertex", "drop_clip_dist,");

   /* It puts the planes into the last stage, even if that has no distances. */
   static const struct stage stages[] = {
      {GL_VERTEX_SHADER,
       GLSL_COMPAT "out gl_PerVertex { vec4 gl_Position; };\n" VERTEX},
      {GL_GEOMETRY_SHADER,
       GLSL_COMPAT GEOMETRY("in gl_PerVertex { vec4 gl_Position; } gl_in[];\n"
                            "out gl_PerVertex { vec4 gl_Position; };\n",
                            "")},
      {GL_FRAGMENT_SHADER, GLSL_COMPAT FRAGMENT},
   };
   const GLuint pipeline = use_separate(stages);

   draw("compatibility, separate, geometry", 0x1, "geometry", "ucp,");
   p_glUseProgramStages(pipeline, GL_GEOMETRY_SHADER_BIT, 0);
   draw("compatibility, separate, without it", 0x1, "vertex", "ucp,");
}

static void
run(EGLDisplay display, EGLenum api, EGLint profile, void (*test)(void))
{
   const EGLint attribs[] = {
      EGL_CONTEXT_MAJOR_VERSION, api == EGL_OPENGL_API ? 4 : 3,
      EGL_CONTEXT_MINOR_VERSION, api == EGL_OPENGL_API ? 1 : 2,
      EGL_CONTEXT_OPENGL_DEBUG, EGL_TRUE,
      /* Only for OpenGL, which is why it is last. */
      api == EGL_OPENGL_API ? EGL_CONTEXT_OPENGL_PROFILE_MASK : EGL_NONE,
      profile, EGL_NONE,
   };
   CHECK(p_eglBindAPI(api));
   EGLContext context =
      p_eglCreateContext(display, NULL, EGL_NO_CONTEXT, attribs);
   CHECK(context != EGL_NO_CONTEXT);
   CHECK(p_eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, context));

#define LOAD_GL(type, name)                                                    \
   p_##name = (type)p_eglGetProcAddress(#name);                                \
   CHECK(p_##name);
   GL_FUNCTIONS(LOAD_GL)

   const char *renderer = (const char *)p_glGetString(GL_RENDERER);
   CHECK(renderer && !strncmp(renderer, "NOOP", 4));

   p_glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
   p_glDebugMessageCallback(on_message, NULL);

   GLuint texture, framebuffer, array;
   p_glGenTextures(1, &texture);
   p_glBindTexture(GL_TEXTURE_2D, texture);
   p_glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA,
                  GL_UNSIGNED_BYTE, NULL);
   p_glGenFramebuffers(1, &framebuffer);
   p_glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   p_glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                            texture, 0);
   CHECK(p_glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   p_glGenVertexArrays(1, &array);
   p_glBindVertexArray(array);

   test();
   CHECK(p_glGetError() == GL_NO_ERROR);

   CHECK(p_eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE,
                          EGL_NO_CONTEXT));
   CHECK(p_eglDestroyContext(display, context));
}

int
main(void)
{
   void *egl = dlopen("libEGL.so.1", RTLD_NOW | RTLD_GLOBAL);
   CHECK(egl);
#define LOAD_EGL(type, name)                                                   \
   p_##name = (type)dlsym(egl, #name);                                         \
   CHECK(p_##name);
   EGL_FUNCTIONS(LOAD_EGL)

   EGLDisplay display = p_eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                                EGL_DEFAULT_DISPLAY, NULL);
   CHECK(p_eglInitialize(display, NULL, NULL));

   run(display, EGL_OPENGL_API, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, test_core);
   run(display, EGL_OPENGL_API, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
       test_separate);
   run(display, EGL_OPENGL_ES_API, 0, test_es);
   run(display, EGL_OPENGL_API, EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
       test_compat);

   CHECK(p_eglTerminate(display));
   printf("PASS only enabled planes clip\n");
   return EXIT_SUCCESS;
}
