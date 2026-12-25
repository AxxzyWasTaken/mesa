/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-polygon-mode: draws triangles as lines and as points
 * (glPolygonMode), and compares them with the same edges drawn with GL_LINES
 * and the same corners drawn with GL_POINTS while the mode is GL_FILL. Corners
 * have the point size, not the line width, and each its own if the shader sets
 * it (gl_PointSize). Four more cases check that the mode
 * doesn't change lines and points. Needs the GPU, run it by hand. It also builds
 * alone: cc aurora_gl_polygon_mode.c -lEGL
 *
 * OpenGL doesn't say from which end an edge is drawn, and that decides about
 * single pixels. So a pixel is right if the other picture has one there or next
 * to it.
 *
 * With the name of a case, it draws only that one. "list" prints the names. If
 * a directory comes after the name, it saves the pictures there if they are
 * wrong.
 *
 * Exit status: 0 pass, 1 fail, 2 error, 77 skipped (no OpenGL 3.2 with
 * compatibility).
 */
#define GL_GLEXT_PROTOTYPES
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#define SIZE 256

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s failed: EGL 0x%x\n", #cond, eglGetError());       \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

#define FUNCTIONS(F)                                                           \
   F(AttachShader) F(Begin) F(BindFramebuffer) F(BindRenderbuffer)             \
   F(BlitFramebuffer) F(CheckFramebufferStatus) F(Clear) F(ClearColor)         \
   F(Color3f) F(ColorMask) F(CompileShader) F(CreateProgram) F(CreateShader)   \
   F(CullFace) F(DeleteFramebuffers) F(DeleteProgram) F(DeleteRenderbuffers)   \
   F(DeleteShader) F(DepthFunc) F(DepthMask) F(Disable) F(EdgeFlag) F(Enable)  \
   F(End) F(FramebufferRenderbuffer) F(GenFramebuffers) F(GenRenderbuffers)    \
   F(GetError) F(GetIntegerv) F(GetProgramiv) F(GetRenderbufferParameteriv)    \
   F(GetString) F(LineWidth) F(LinkProgram) F(PointSize) F(PolygonMode)        \
   F(PolygonOffset) F(ReadPixels) F(RenderbufferStorageMultisample)            \
   F(ShadeModel) F(ShaderSource) F(UseProgram) F(Vertex3f) F(Viewport)

#define DECLARE(name) __typeof__(gl##name) *name;
static struct {
   FUNCTIONS(DECLARE)
} gl;

/* The first two run counterclockwise and are tilted, the third one is the other
 * way round. */
static const float corners[9][3] = {
   {-0.91, -0.83, -0.2}, {0.13, -0.71, 0.1}, {-0.52, 0.17, 0.2},
   {0.21, 0.07, 0.3},    {0.87, -0.31, 0.0}, {0.73, 0.89, -0.3},
   {-0.83, 0.33, 0.1},   {-0.61, 0.91, 0.1}, {0.07, 0.61, 0.1},
};

static void
vertex(unsigned i, float z)
{
   gl.Vertex3f(corners[i][0], corners[i][1], corners[i][2] + z);
}

static void
triangles(void)
{
   gl.Begin(GL_TRIANGLES);
   for (unsigned i = 0; i < 9; ++i)
      vertex(i, 0);
   gl.End();
}

/* The edges of the first @count triangles without those in @skip */
static void
lines(unsigned count, unsigned skip, float z)
{
   gl.Begin(GL_LINES);
   for (unsigned i = 0; i < 3 * count; ++i) {
      if (skip & (1 << i))
         continue;
      vertex(i, z);
      vertex(i % 3 == 2 ? i - 2 : i + 1, z);
   }
   gl.End();
}

static void
edges(bool plain)
{
   if (plain)
      lines(3, 0, 0);
   else
      triangles();
}

static void
wide_edges(bool plain)
{
   gl.LineWidth(5);
   edges(plain);
   gl.LineWidth(1);
}

static void
strip(bool plain)
{
   /* Zigzag. Each corner has an edge to the next one and the one after that. */
   float at[9][2];
   for (unsigned i = 0; i < 9; ++i) {
      at[i][0] = -0.87 + 0.21 * i;
      at[i][1] = i & 1 ? 0.71 : -0.63;
   }
   gl.Begin(plain ? GL_LINES : GL_TRIANGLE_STRIP);
   for (unsigned i = 0; i < 9; ++i) {
      if (!plain)
         gl.Vertex3f(at[i][0], at[i][1], 0);
      for (unsigned next = i + 1; plain && next <= i + 2 && next < 9; ++next) {
         gl.Vertex3f(at[i][0], at[i][1], 0);
         gl.Vertex3f(at[next][0], at[next][1], 0);
      }
   }
   gl.End();
}

static void
culled(bool plain)
{
   gl.Enable(GL_CULL_FACE);
   gl.CullFace(GL_BACK);
   if (plain)
      lines(2, 0, 0);
   else
      triangles();
   gl.Disable(GL_CULL_FACE);
}

static void
edge_flags(bool plain)
{
   if (plain) {
      lines(3, 1 << 1 | 1 << 3 | 1 << 8, 0);
      return;
   }
   gl.Begin(GL_TRIANGLES);
   for (unsigned i = 0; i < 9; ++i) {
      gl.EdgeFlag(i != 1 && i != 3 && i != 8);
      vertex(i, 0);
   }
   gl.End();
   gl.EdgeFlag(GL_TRUE);
}

static void
filled(bool plain)
{
   gl.PolygonMode(GL_FRONT_AND_BACK, GL_FILL);
   gl.Color3f(0, 0, 1);
   triangles();
   gl.PolygonMode(GL_FRONT_AND_BACK, plain ? GL_FILL : GL_LINE);
   gl.Color3f(1, 1, 0);
}

/* The usual way to show edges on top of the triangles */
static void
edges_on_top(bool plain)
{
   gl.Enable(GL_POLYGON_OFFSET_FILL);
   gl.PolygonOffset(4, 64);
   filled(plain);
   gl.Disable(GL_POLYGON_OFFSET_FILL);
   edges(plain);
}

/* Without the offset, no edge is nearer than what is there already. */
static void
offset_edges(bool plain)
{
   filled(plain);
   gl.DepthFunc(GL_LESS);
   gl.Enable(GL_POLYGON_OFFSET_LINE);
   gl.PolygonOffset(-4, -1000000);
   if (plain)
      lines(3, 0, -0.06);
   else
      triangles();
   gl.Disable(GL_POLYGON_OFFSET_LINE);
   gl.DepthFunc(GL_LEQUAL);
}

#define GLSL "#version 150 compatibility\n"

static const char yellow[] =
   GLSL "void main() { gl_FragColor = vec4(1, 1, 0, 1); }\n";

/* The geometry shader may be NULL. */
static GLuint
create_program(const char *vs, const char *gs, const char *fs)
{
   const struct {
      GLenum stage;
      const char *source;
   } shaders[] = {
      {GL_VERTEX_SHADER, vs},
      {GL_GEOMETRY_SHADER, gs},
      {GL_FRAGMENT_SHADER, fs},
   };
   const GLuint program = gl.CreateProgram();
   for (unsigned i = 0; i < 3; ++i) {
      if (!shaders[i].source)
         continue;
      const GLuint shader = gl.CreateShader(shaders[i].stage);
      gl.ShaderSource(shader, 1, &shaders[i].source, NULL);
      gl.CompileShader(shader);
      gl.AttachShader(program, shader);
      gl.DeleteShader(shader);
   }
   gl.LinkProgram(program);
   GLint ok;
   gl.GetProgramiv(program, GL_LINK_STATUS, &ok);
   CHECK(ok);
   return program;
}

/* The triangles through a geometry shader that writes no point size */
static void
geometry_shader(void)
{
   const GLuint program =
      create_program(GLSL "void main() { gl_Position = gl_Vertex; }\n",
                     GLSL "layout(triangles) in;\n"
                          "layout(triangle_strip, max_vertices = 3) out;\n"
                          "void main() {\n"
                          "   for (int i = 0; i < 3; ++i) {\n"
                          "      gl_Position = gl_in[i].gl_Position;\n"
                          "      EmitVertex();\n"
                          "   }\n"
                          "}\n",
                     yellow);
   gl.UseProgram(program);
   triangles();
   gl.UseProgram(0);
   gl.DeleteProgram(program);
}

static void
edges_geometry_shader(bool plain)
{
   if (plain)
      lines(3, 0, 0);
   else
      geometry_shader();
}

static void
draw_points(void)
{
   gl.Begin(GL_POINTS);
   for (unsigned i = 0; i < 9; ++i)
      vertex(i, 0);
   gl.End();
}

static void
points(bool plain)
{
   if (plain)
      draw_points();
   else
      triangles();
}

static void
big_points(bool plain)
{
   gl.PointSize(9);
   points(plain);
   gl.PointSize(1);
}

/* The width of lines says nothing about corners. */
static void
points_wide_lines(bool plain)
{
   gl.LineWidth(5);
   points(plain);
   gl.LineWidth(1);
}

static void
points_then_lines(bool plain)
{
   gl.PointSize(9);
   gl.LineWidth(3);
   points(plain);
   lines(3, 0, 0);
   gl.LineWidth(1);
   gl.PointSize(1);
}

/* The same shader fills the triangles first. */
static void
points_geometry_shader(bool plain)
{
   gl.PointSize(9);
   if (plain) {
      draw_points();
   } else {
      gl.ColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
      gl.DepthMask(GL_FALSE);
      gl.PolygonMode(GL_FRONT_AND_BACK, GL_FILL);
      geometry_shader();
      gl.PolygonMode(GL_FRONT_AND_BACK, GL_POINT);
      gl.ColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
      gl.DepthMask(GL_TRUE);
      geometry_shader();
   }
   gl.PointSize(1);
}

/* The shader gives each corner a size that depends on its place: 3, 7, 9 or 13
 * pixels. glPointSize doesn't count then. */
#define VERTEX_WITH_SIZE                                                       \
   "void main() {\n"                                                           \
   "   gl_Position = gl_Vertex;\n"                                             \
   "   gl_FrontColor = gl_Color;\n"                                            \
   "   gl_PointSize = 3.0 + (gl_Vertex.x > 0.0 ? 4.0 : 0.0) +\n"               \
   "                  (gl_Vertex.y > 0.0 ? 6.0 : 0.0);\n"                      \
   "}\n"

static void
begin_sizes(const char *geometry_shader)
{
   const GLuint program = create_program(
      GLSL VERTEX_WITH_SIZE, geometry_shader,
      geometry_shader ? yellow
                      : GLSL "void main() { gl_FragColor = gl_Color; }\n");
   gl.UseProgram(program);
   /* It stays until it is not in use any more. */
   gl.DeleteProgram(program);
   gl.Enable(GL_PROGRAM_POINT_SIZE);
   gl.PointSize(5);
}

static void
end_sizes(void)
{
   gl.PointSize(1);
   gl.Disable(GL_PROGRAM_POINT_SIZE);
   gl.UseProgram(0);
}

static void
sizes(bool plain)
{
   begin_sizes(NULL);
   points(plain);
   end_sizes();
}

static void
sizes_front_faces(bool plain)
{
   begin_sizes(NULL);
   if (plain) {
      gl.Begin(GL_POINTS);
      for (unsigned i = 0; i < 6; ++i)
         vertex(i, 0);
      gl.End();
   } else {
      culled(false);
   }
   end_sizes();
}

static void
sizes_edge_flags(bool plain)
{
   begin_sizes(NULL);
   if (plain) {
      gl.Begin(GL_POINTS);
      for (unsigned i = 0; i < 9; ++i) {
         if (i != 1 && i != 3 && i != 8)
            vertex(i, 0);
      }
      gl.End();
   } else {
      edge_flags(false);
   }
   end_sizes();
}

/* All corners of a triangle have the colour of its last vertex. The second one
 * is blue, which counts as not drawn. */
static void
sizes_flat_color(bool plain)
{
   begin_sizes(NULL);
   gl.ShadeModel(GL_FLAT);
   gl.Begin(plain ? GL_POINTS : GL_TRIANGLES);
   for (unsigned i = 0; i < 9; ++i) {
      const bool blue = (i / 3 == 1) != (!plain && i % 3 != 2);
      if (blue)
         gl.Color3f(0, 0, 1);
      else
         gl.Color3f(1, 1, 0);
      vertex(i, 0);
   }
   gl.End();
   gl.ShadeModel(GL_SMOOTH);
   end_sizes();
}

/* The size comes from the geometry shader, which outputs a strip. */
static void
sizes_geometry_shader(bool plain)
{
   begin_sizes(plain ? NULL
                     : GLSL "layout(triangles) in;\n"
                            "layout(triangle_strip, max_vertices = 3) out;\n"
                            "void main() {\n"
                            "   for (int i = 0; i < 3; ++i) {\n"
                            "      gl_Position = gl_in[i].gl_Position;\n"
                            "      gl_PointSize = gl_in[i].gl_PointSize;\n"
                            "      EmitVertex();\n"
                            "   }\n"
                            "}\n");
   points(plain);
   end_sizes();
}

/* The mode is only for polygons. */
static void
real_lines(bool plain)
{
   (void)plain;
   gl.LineWidth(5);
   lines(3, 0, 0);
   gl.LineWidth(1);
}

static void
real_points(bool plain)
{
   (void)plain;
   gl.PointSize(9);
   draw_points();
   gl.PointSize(1);
}

static const struct {
   const char *name;
   GLenum mode;
   void (*draw)(bool plain);
} cases[] = {
   {"edges", GL_LINE, edges},
   {"wide edges", GL_LINE, wide_edges},
   {"edges of a strip", GL_LINE, strip},
   {"edges of front faces", GL_LINE, culled},
   {"edges with glEdgeFlag", GL_LINE, edge_flags},
   {"edges on triangles", GL_LINE, edges_on_top},
   {"edges with an offset", GL_LINE, offset_edges},
   {"edges, geometry shader", GL_LINE, edges_geometry_shader},
   {"corners", GL_POINT, points},
   {"big corners", GL_POINT, big_points},
   {"corners while lines are wide", GL_POINT, points_wide_lines},
   {"big corners, then lines", GL_POINT, points_then_lines},
   {"big corners, geometry shader", GL_POINT, points_geometry_shader},
   {"sizes from the shader", GL_POINT, sizes},
   {"sizes, front faces", GL_POINT, sizes_front_faces},
   {"sizes with glEdgeFlag", GL_POINT, sizes_edge_flags},
   {"sizes, flat colour", GL_POINT, sizes_flat_color},
   {"sizes, geometry shader", GL_POINT, sizes_geometry_shader},
   {"lines in mode GL_LINE", GL_LINE, real_lines},
   {"lines in mode GL_POINT", GL_POINT, real_lines},
   {"points in mode GL_LINE", GL_LINE, real_points},
   {"points in mode GL_POINT", GL_POINT, real_points},
};

typedef uint8_t picture[SIZE][SIZE][4];

/* A 1 here gives an image with 2 samples in Mesa, only 0 gives one. */
static void
allocate(GLenum format, unsigned samples)
{
   gl.RenderbufferStorageMultisample(
      GL_RENDERBUFFER, samples > 1 ? samples : 0, format, SIZE, SIZE);
}

/* A driver may give more samples than it is asked for. */
static bool
has_samples(unsigned samples)
{
   GLuint buffer;
   GLint got;
   gl.GenRenderbuffers(1, &buffer);
   gl.BindRenderbuffer(GL_RENDERBUFFER, buffer);
   allocate(GL_RGBA8, samples);
   gl.GetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES,
                                 &got);
   gl.DeleteRenderbuffers(1, &buffer);
   return got == (samples > 1 ? samples : 0);
}

static GLuint
create_image(unsigned samples, GLuint buffers[2])
{
   GLuint fbo;
   gl.GenFramebuffers(1, &fbo);
   gl.BindFramebuffer(GL_FRAMEBUFFER, fbo);
   gl.GenRenderbuffers(2, buffers);
   for (unsigned i = 0; i < 2; ++i) {
      gl.BindRenderbuffer(GL_RENDERBUFFER, buffers[i]);
      allocate(i ? GL_DEPTH_COMPONENT32F : GL_RGBA8, samples);
      gl.FramebufferRenderbuffer(GL_FRAMEBUFFER,
                                 i ? GL_DEPTH_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                                 GL_RENDERBUFFER, buffers[i]);
   }
   CHECK(gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   return fbo;
}

static void
draw(unsigned i, unsigned samples, bool plain, picture out)
{
   GLuint buffers[4];
   const GLuint one = create_image(1, buffers);
   const GLuint many = create_image(samples, buffers + 2);
   gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
   gl.PolygonMode(GL_FRONT_AND_BACK, plain ? GL_FILL : cases[i].mode);
   gl.Color3f(1, 1, 0);
   cases[i].draw(plain);
   gl.PolygonMode(GL_FRONT_AND_BACK, GL_FILL);

   gl.BindFramebuffer(GL_READ_FRAMEBUFFER, many);
   gl.BindFramebuffer(GL_DRAW_FRAMEBUFFER, one);
   gl.BlitFramebuffer(0, 0, SIZE, SIZE, 0, 0, SIZE, SIZE, GL_COLOR_BUFFER_BIT,
                      GL_NEAREST);
   gl.BindFramebuffer(GL_FRAMEBUFFER, one);
   gl.ReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, out);
   gl.DeleteFramebuffers(1, &one);
   gl.DeleteFramebuffers(1, &many);
   gl.DeleteRenderbuffers(4, buffers);
}

/* The clearly drawn pixels of @a, and how many of them have nothing nearby in
 * @b. With several samples, a pixel may be covered only in part. */
static unsigned
compare(picture a, picture b, unsigned *count)
{
   unsigned alone = 0;
   *count = 0;
   for (int y = 0; y < SIZE; ++y) {
      for (int x = 0; x < SIZE; ++x) {
         if (a[y][x][0] < 100)
            continue;
         bool near = false;
         for (int v = y - 1; v <= y + 1; ++v) {
            for (int u = x - 1; u <= x + 1; ++u)
               near |= u >= 0 && v >= 0 && u < SIZE && v < SIZE && b[v][u][0];
         }
         ++*count;
         alone += !near;
      }
   }
   return alone;
}

static void
save(const char *directory, unsigned samples, const char *name,
     const char *which, picture pixels)
{
   char path[4096], file[64];
   snprintf(file, sizeof(file), "%ux-%s-%s", samples, name, which);
   for (char *c = file; *c; ++c) {
      if (*c == ' ' || *c == ',')
         *c = '_';
   }
   snprintf(path, sizeof(path), "%s/%s.ppm", directory, file);
   FILE *f = fopen(path, "wb");
   if (!f) {
      perror(path);
      return;
   }
   fprintf(f, "P6 %u %u 255\n", SIZE, SIZE);
   for (int y = SIZE - 1; y >= 0; --y) {
      for (unsigned x = 0; x < SIZE; ++x)
         fwrite(pixels[y][x], 1, 3, f);
   }
   fclose(f);
}

static bool
test(unsigned i, unsigned samples, const char *directory)
{
   static picture want, got;
   draw(i, samples, true, want);
   draw(i, samples, false, got);
   CHECK(gl.GetError() == GL_NO_ERROR);

   unsigned expected, drawn;
   const unsigned missing = compare(want, got, &expected);
   const unsigned extra = compare(got, want, &drawn);
   /* Filled triangles would cover far more than their edges. */
   const bool ok = expected && !missing && !extra &&
                   abs((int)drawn - (int)expected) <= 8 + (int)expected / 10;
   printf("%s %ux %-28s %5u pixels, expected %5u, %5u missing, %5u extra\n",
          ok ? "PASS" : "FAIL", samples, cases[i].name, drawn, expected,
          missing, extra);
   fflush(stdout);
   if (!ok && directory) {
      save(directory, samples, cases[i].name, "expected", want);
      save(directory, samples, cases[i].name, "drawn", got);
   }
   return ok;
}

int
main(int argc, char **argv)
{
   const unsigned num_cases = sizeof(cases) / sizeof(cases[0]);
   const char *only = argc > 1 ? argv[1] : NULL;
   if (only && !strcmp(only, "list")) {
      for (unsigned i = 0; i < num_cases; ++i)
         puts(cases[i].name);
      return 0;
   }

   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                          EGL_DEFAULT_DISPLAY, NULL);
   CHECK(eglInitialize(dpy, NULL, NULL) && eglBindAPI(EGL_OPENGL_API));
   const EGLint attribs[] = {
      EGL_CONTEXT_MAJOR_VERSION,
      3,
      EGL_CONTEXT_MINOR_VERSION,
      2,
      EGL_CONTEXT_OPENGL_PROFILE_MASK,
      EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT,
      EGL_NONE,
   };
   EGLContext ctx =
      eglCreateContext(dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, attribs);
   if (ctx == EGL_NO_CONTEXT) {
      puts("SKIP: no OpenGL 3.2 with compatibility");
      return 77;
   }
   CHECK(eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx));
#define LOAD(name)                                                             \
   gl.name = (__typeof__(gl.name))eglGetProcAddress("gl" #name);               \
   CHECK(gl.name);
   FUNCTIONS(LOAD)
   printf("%s, %s\n", gl.GetString(GL_RENDERER), gl.GetString(GL_VERSION));

   gl.Viewport(0, 0, SIZE, SIZE);
   gl.ClearColor(0, 0, 0, 1);
   gl.Disable(GL_DITHER);
   gl.Enable(GL_DEPTH_TEST);
   gl.DepthFunc(GL_LEQUAL);

   GLint max_samples;
   gl.GetIntegerv(GL_MAX_SAMPLES, &max_samples);
   unsigned failed = 0, count = 0;
   for (int samples = 1; samples <= 4 && samples <= max_samples; samples *= 2) {
      if (!has_samples(samples)) {
         printf("SKIP %dx: the driver has no such images\n", samples);
         continue;
      }
      for (unsigned i = 0; i < num_cases; ++i) {
         if (only && strcmp(only, cases[i].name))
            continue;
         failed += !test(i, samples, argc > 2 ? argv[2] : NULL);
         ++count;
      }
   }
   printf("%s: %u of %u cases failed\n", failed || !count ? "FAIL" : "PASS",
          failed, count);
   return failed || !count;
}
