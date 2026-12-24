/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * aurora-gl-multisample-off: draws into multisampled images with GL_MULTISAMPLE
 * off, checked sample by sample. Needs the GPU, run it by hand. It also builds
 * alone: cc aurora_gl_multisample_off.c -lEGL
 *
 * OpenGL 4.6, 14.3.1: "If MULTISAMPLE is disabled, multisample rasterization of
 * all primitives is equivalent to single-sample (fragment-center)
 * rasterization, except that the fragment coverage value is set to full
 * coverage." So every sample must be equal to the pixel of the same picture in
 * an image with one sample. glDrawPixels and glBitmap cover whole pixels, so
 * for them that is also true with GL_MULTISAMPLE on. The last case checks that
 * triangles then still have smooth edges.
 *
 * Lines may differ a little. 14.5.1 wants the diamond-exit rule for them, but
 * since its "initial and final conditions [...] may be difficult to implement",
 * a line may have one pixel more or less. So as many pixels as there are lines
 * may differ, all of them next to the end of a line.
 *
 * Triangles that cross in depth may differ along the line where they cross.
 * 14.3.1 goes on: "The color and depth values and the sets of texture
 * coordinates may all be set to the values that would have been assigned by
 * single-sample rasterization, or they may be assigned as described below for
 * multisample rasterization." In the second case each sample has its own depth,
 * so another triangle can be in front there. The output says how many samples
 * that are. If the fragment shader writes the depth, all samples get the same
 * one, and nothing may differ.
 *
 * A shader doesn't notice the samples either: gl_SampleID is zero,
 * gl_SampleMaskIn has only bit 0, gl_SampleMask is ignored, and inputs are
 * those at the center of the pixel, just as in an image with one sample.
 *
 * M5 and M6 don't draw triangles as lines yet, so that case fails there
 * (mesa#4128).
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
   F(AttachShader) F(Begin) F(BindFramebuffer) F(BindTexture) F(Bitmap)        \
   F(CheckFramebufferStatus) F(Clear) F(ClearColor) F(Color3f)                 \
   F(CompileShader) F(CreateProgram) F(CreateShader) F(DeleteFramebuffers)     \
   F(DeleteProgram) F(DeleteShader) F(DeleteTextures) F(Disable)               \
   F(DrawPixels) F(Enable) F(End)                                              \
   F(DepthFunc)                                                                \
   F(FramebufferTexture2D) F(GenFramebuffers) F(GenTextures) F(GetError)       \
   F(GetIntegerv) F(GetProgramiv) F(GetString) F(GetUniformLocation)           \
   F(LineWidth) F(LinkProgram) F(PixelStorei) F(PointSize) F(PolygonMode)      \
   F(ReadPixels)                                                               \
   F(ShaderSource) F(StencilFunc) F(StencilOp) F(TexImage2D)                   \
   F(TexImage2DMultisample) F(Uniform1i)                                       \
   F(UseProgram) F(Vertex2f) F(Vertex3f) F(Viewport) F(WindowPos2i)

#define DECLARE(name) __typeof__(gl##name) *name;
static struct {
   FUNCTIONS(DECLARE)
} gl;

struct image {
   GLuint fbo, color, depth;
   unsigned samples;
};

static struct image
create_image(unsigned samples, GLenum depth)
{
   struct image image = {.samples = samples};
   const GLenum target = samples ? GL_TEXTURE_2D_MULTISAMPLE : GL_TEXTURE_2D;
   gl.GenFramebuffers(1, &image.fbo);
   gl.BindFramebuffer(GL_FRAMEBUFFER, image.fbo);
   const bool stencil = depth == GL_DEPTH32F_STENCIL8;
   for (unsigned i = 0; i < 1 + !!depth; ++i) {
      GLuint *texture = i ? &image.depth : &image.color;
      const GLenum format = i ? depth : GL_RGBA8;
      gl.GenTextures(1, texture);
      gl.BindTexture(target, *texture);
      if (samples) {
         gl.TexImage2DMultisample(target, samples, format, SIZE, SIZE, GL_TRUE);
      } else {
         gl.TexImage2D(target, 0, format, SIZE, SIZE, 0,
                       !i        ? GL_RGBA
                       : stencil ? GL_DEPTH_STENCIL
                                 : GL_DEPTH_COMPONENT,
                       !i        ? GL_UNSIGNED_BYTE
                       : stencil ? GL_FLOAT_32_UNSIGNED_INT_24_8_REV
                                 : GL_FLOAT,
                       NULL);
      }
      gl.FramebufferTexture2D(GL_FRAMEBUFFER,
                              !i        ? GL_COLOR_ATTACHMENT0
                              : stencil ? GL_DEPTH_STENCIL_ATTACHMENT
                                        : GL_DEPTH_ATTACHMENT,
                              target, *texture, 0);
      gl.BindTexture(target, 0);
   }
   CHECK(gl.CheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   return image;
}

static void
delete_image(struct image *image)
{
   gl.DeleteFramebuffers(1, &image->fbo);
   gl.DeleteTextures(1, &image->color);
   gl.DeleteTextures(1, &image->depth);
}

static GLuint
create_program(const char *vertex, const char *head, const char *body)
{
   GLuint program = gl.CreateProgram();
   for (unsigned i = 0; i < 2; ++i) {
      const char *source[] = {i ? head : vertex, i ? body : ""};
      GLuint s = gl.CreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
      gl.ShaderSource(s, 2, source, NULL);
      gl.CompileShader(s);
      gl.AttachShader(program, s);
      gl.DeleteShader(s);
   }
   gl.LinkProgram(program);
   GLint ok;
   gl.GetProgramiv(program, GL_LINK_STATUS, &ok);
   CHECK(ok);
   return program;
}

/* Where the lines of the current case may end */
static float ends[64][2];
static unsigned num_ends;

static void
vertex(float r, float g, float b, float x, float y, float z)
{
   CHECK(num_ends < 64);
   ends[num_ends][0] = (x + 1) * SIZE / 2;
   ends[num_ends++][1] = (y + 1) * SIZE / 2;
   gl.Color3f(r, g, b);
   gl.Vertex3f(x, y, z);
}

/* A near triangle, and then a far one that it covers in part */
static void
triangles(void)
{
   gl.Begin(GL_TRIANGLES);
   vertex(1, 0, 0, -0.71, -0.63, -0.5);
   vertex(1, 1, 0, 0.52, -0.37, -0.5);
   vertex(1, 0, 1, -0.23, 0.81, -0.5);
   vertex(0, 1, 0, 0.87, 0.77, 0.5);
   vertex(0, 1, 1, -0.93, 0.29, 0.5);
   vertex(0, 0, 1, 0.31, -0.89, 0.5);
   gl.End();
}

static void
lines(void)
{
   gl.Begin(GL_LINES);
   for (unsigned i = 0; i < 12; ++i) {
      vertex(1, 1, 0, -0.9 + 0.15 * i, -0.87, 0);
      vertex(0, 1, 1, 0.83 - 0.11 * i, 0.91, 0);
   }
   gl.End();
}

static void
wide_lines(void)
{
   gl.LineWidth(4);
   lines();
   gl.LineWidth(1);
}

static void
edges(void)
{
   gl.PolygonMode(GL_FRONT_AND_BACK, GL_LINE);
   triangles();
   gl.PolygonMode(GL_FRONT_AND_BACK, GL_FILL);
}

static void
points(void)
{
   gl.PointSize(7);
   gl.Begin(GL_POINTS);
   for (unsigned i = 0; i < 40; ++i)
      vertex(1, 0.5, 0, -0.9 + 0.0453 * i, -0.8 + 0.0391 * i, 0);
   gl.End();
}

static void
pixels(void)
{
   static uint8_t image[64][64][4];
   for (unsigned y = 0; y < 64; ++y) {
      for (unsigned x = 0; x < 64; ++x) {
         const uint8_t rgba[4] = {4 * x, 4 * y, 255, 255};
         memcpy(image[y][x], rgba, 4);
      }
   }
   gl.WindowPos2i(33, 47);
   gl.DrawPixels(64, 64, GL_RGBA, GL_UNSIGNED_BYTE, image);
}

static void
bitmap(void)
{
   static uint8_t image[64][8];
   for (unsigned y = 0; y < 64; ++y)
      memset(image[y], y & 4 ? 0xcc : 0x33, sizeof(image[y]));
   gl.Color3f(1, 1, 1);
   gl.WindowPos2i(131, 119);
   gl.Bitmap(64, 64, 0, 0, 0, 0, &image[0][0]);
}

static void
triangles_with(const char *body)
{
   const GLuint program = create_program(
      "#version 150 compatibility\n"
      "out vec3 color;\n"
      "void main() { gl_Position = gl_Vertex; color = gl_Color.rgb; }\n",
      "#version 150 compatibility\n"
      "#extension GL_ARB_gpu_shader5 : require\n"
      "#extension GL_ARB_sample_shading : require\n"
      "in vec3 color; out vec4 result;\n",
      body);
   gl.UseProgram(program);
   triangles();
   gl.UseProgram(0);
   gl.DeleteProgram(program);
}

static void
sample_id(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(color * (1.0 - 0.25 * gl_SampleID), 1);\n"
                  "}\n");
}

static void
sample_mask_in(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(gl_SampleMaskIn[0] == 1 ? color\n"
                  "                                         : 1 - color, 1);\n"
                  "}\n");
}

static void
sample_mask(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(color, 1);\n"
                  "   gl_SampleMask[0] = 1;\n"
                  "}\n");
}

/* gl_SampleID makes the shader run once per sample, and that changes what the
 * other two are. */
static void
all_variables(void)
{
   triangles_with("void main() {\n"
                  "   if ((int(gl_FragCoord.x) / 4 + gl_SampleID) % 4 == 0)\n"
                  "      discard;\n"
                  "   result = vec4(color * (1.0 - 0.25 * gl_SampleID), 1);\n"
                  "   if (gl_SampleMaskIn[0] != 1)\n"
                  "      result.rgb = 1 - result.rgb;\n"
                  "   gl_SampleMask[0] = 1;\n"
                  "}\n");
}

/* The difference to the input at the center of the pixel, which is zero */
static void
input_positions(void)
{
   triangles_with("void main() {\n"
                  "   float at_sample = interpolateAtSample(color, 1).g;\n"
                  "   float middle = interpolateAtCentroid(color).g;\n"
                  "   result.r = 0.5 + 99 * (at_sample - color.g);\n"
                  "   result.g = 0.5 + 99 * (middle - color.g);\n"
                  "   result.ba = vec2(1);\n"
                  "}\n");
}

static void
sample_position(void)
{
   triangles_with("void main() {\n"
                  "   result = vec4(gl_SamplePosition, 1, 1);\n"
                  "}\n");
}

/* Two triangles in the same place, but sloped the other way around */
static void
cross(void)
{
   for (unsigned i = 0; i < 2; ++i) {
      const float slope = i ? -1 : 1;
      const float r = i ? 0 : 1, g = 0.5, b = i ? 1 : 0;
      gl.StencilFunc(GL_ALWAYS, 1 + i, 0xff);
      gl.Begin(GL_TRIANGLES);
      vertex(r, g, b, -0.83, -0.71, -0.61 * slope);
      vertex(r, g, b, 0.79, -0.43, 0.67 * slope);
      vertex(r, g, b, -0.17, 0.87, 0.23 * slope);
      gl.End();
   }
}

static void
square(float r, float g, float b, float z)
{
   gl.Color3f(r, g, b);
   gl.Begin(GL_TRIANGLES);
   gl.Vertex3f(-1, -1, z);
   gl.Vertex3f(3, -1, z);
   gl.Vertex3f(-1, 3, z);
   gl.End();
}

/* What they leave in the depth buffer decides where the square is visible. It
 * goes for all samples at once, so only the depth they have stored counts. */
static void
cross_stored_depth(void)
{
   cross();
   gl.DepthFunc(GL_GREATER);
   square(1, 1, 1, -0.29);
   gl.DepthFunc(GL_LESS);
}

/* Colors only from what they leave in the stencil buffer */
static void
cross_stencil(void)
{
   gl.Enable(GL_STENCIL_TEST);
   gl.StencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
   cross();
   gl.StencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
   gl.DepthFunc(GL_ALWAYS);
   for (unsigned i = 1; i <= 2; ++i) {
      gl.StencilFunc(GL_EQUAL, i, 0xff);
      square(1, 1, i - 1, 0);
   }
   gl.DepthFunc(GL_LESS);
   gl.Disable(GL_STENCIL_TEST);
}

static void
cross_shader_depth(void)
{
   const GLuint program = create_program(
      "#version 150 compatibility\n"
      "out vec3 color; out float depth;\n"
      "void main() {\n"
      "   gl_Position = vec4(gl_Vertex.xy, 0, 1);\n"
      "   color = gl_Color.rgb;\n"
      "   depth = 0.5 + 0.5 * gl_Vertex.z;\n"
      "}\n",
      "#version 150 compatibility\n",
      "in vec3 color; in float depth; out vec4 result;\n"
      "void main() { result = vec4(color, 1); gl_FragDepth = depth; }\n");
   gl.UseProgram(program);
   cross();
   gl.UseProgram(0);
   gl.DeleteProgram(program);
}

/* The triangles between two draws with GL_MULTISAMPLE on, in one pass. Those
 * cover whole pixels, so they are right in both kinds of image. */
static void
between(void)
{
   const bool on = true, off = false;
   for (unsigned i = 0; i < 3; ++i) {
      const bool multisample = i == 1 ? off : on;
      (multisample ? gl.Enable : gl.Disable)(GL_MULTISAMPLE);
      if (i == 1) {
         triangles();
         continue;
      }
      const float x = i ? 0.75 : -1.0;
      gl.Color3f(0.5, 0.5, i);
      gl.Begin(GL_TRIANGLE_STRIP);
      gl.Vertex2f(x, -1);
      gl.Vertex2f(x + 0.25, -1);
      gl.Vertex2f(x, 1);
      gl.Vertex2f(x + 0.25, 1);
      gl.End();
   }
}

static const struct {
   const char *name;
   void (*draw)(void);
   bool multisample;
   GLenum depth;
   /* Edges must differ from the picture with one sample. */
   bool smooth;
   /* Triangles cross where the samples may have different depths. */
   bool crossing;
   /* How many lines that are one pixel wide */
   unsigned lines;
} cases[] = {
   {"triangles, off", triangles, .depth = GL_DEPTH_COMPONENT32F},
   {"lines, off", lines, .lines = 12},
   {"wide lines, off", wide_lines},
   {"triangles as lines, off", edges, .depth = GL_DEPTH_COMPONENT32F,
    .lines = 6},
   {"points, off", points},
   {"glDrawPixels, off", pixels},
   {"glDrawPixels, on", pixels, .multisample = true},
   {"glBitmap, off", bitmap},
   {"glBitmap, on", bitmap, .multisample = true},
   {"triangles, off between on", between, .multisample = true,
    .depth = GL_DEPTH_COMPONENT32F},
   {"gl_SampleID, off", sample_id, .depth = GL_DEPTH_COMPONENT32F},
   {"gl_SamplePosition, off", sample_position, .depth = GL_DEPTH_COMPONENT32F},
   {"gl_SampleMaskIn, off", sample_mask_in, .depth = GL_DEPTH_COMPONENT32F},
   {"gl_SampleMask, off", sample_mask, .depth = GL_DEPTH_COMPONENT32F},
   {"all three and discard, off", all_variables,
    .depth = GL_DEPTH_COMPONENT32F},
   {"input at a sample, off", input_positions, .depth = GL_DEPTH_COMPONENT32F},
   {"crossing, off", cross, .depth = GL_DEPTH_COMPONENT32F, .crossing = true},
   {"crossing, depth, off", cross_stored_depth, .depth = GL_DEPTH_COMPONENT32F,
    .crossing = true},
   {"crossing, stencil, off", cross_stencil, .depth = GL_DEPTH32F_STENCIL8,
    .crossing = true},
   {"crossing, shader depth, off", cross_shader_depth,
    .depth = GL_DEPTH_COMPONENT32F},
   {"triangles, on", triangles, .multisample = true,
    .depth = GL_DEPTH_COMPONENT32F, .smooth = true},
};

typedef uint8_t picture[SIZE][SIZE][4];

static void
draw(const struct image *image, unsigned i)
{
   gl.BindFramebuffer(GL_FRAMEBUFFER, image->fbo);
   gl.Enable(GL_DEPTH_TEST);
   gl.Clear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
   (cases[i].multisample ? gl.Enable : gl.Disable)(GL_MULTISAMPLE);
   num_ends = 0;
   cases[i].draw();
   gl.Disable(GL_DEPTH_TEST);
}

static void
read(const struct image *image, picture out)
{
   gl.BindFramebuffer(GL_FRAMEBUFFER, image->fbo);
   gl.ReadPixels(0, 0, SIZE, SIZE, GL_RGBA, GL_UNSIGNED_BYTE, out);
}

/* Whether the pixel has the end of a line inside or next to it */
static bool
at_line_end(unsigned x, unsigned y)
{
   for (unsigned i = 0; i < num_ends; ++i) {
      const float dx = x + 0.5 - ends[i][0], dy = y + 0.5 - ends[i][1];
      if (dx >= -1.5 && dx <= 1.5 && dy >= -1.5 && dy <= 1.5)
         return true;
   }
   return false;
}

static bool
same(const uint8_t a[4], const uint8_t b[4])
{
   for (unsigned c = 0; c < 4; ++c) {
      if (abs(a[c] - b[c]) > 1)
         return false;
   }
   return true;
}

/* Whether a sample shows what a pixel next to it does, and neither the sample
 * nor its own pixel is empty. So this is where the triangles cross, and not at
 * their edges. The crossing ends at an edge, so a pixel next to it may be
 * empty. */
static bool
at_crossing(picture want, unsigned x, unsigned y, const uint8_t color[4])
{
   static const uint8_t empty[4] = {0, 0, 0, 255};
   if (!x || !y || x == SIZE - 1 || y == SIZE - 1)
      return false;
   if (same(want[y][x], empty) || same(color, empty))
      return false;
   for (unsigned j = y - 1; j <= y + 1; ++j) {
      for (unsigned i = x - 1; i <= x + 1; ++i) {
         if (same(want[j][i], color))
            return true;
      }
   }
   return false;
}

static void
save(const char *directory, unsigned samples, const char *name, int sample,
     picture pixels)
{
   char path[4096], file[64];
   snprintf(file, sizeof(file), "%ux-%s-", samples, name);
   for (char *c = file; *c; ++c) {
      if (*c == ' ' || *c == ',')
         *c = '_';
   }
   if (sample < 0)
      snprintf(path, sizeof(path), "%s/%sone.ppm", directory, file);
   else
      snprintf(path, sizeof(path), "%s/%s%d.ppm", directory, file, sample);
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
test(unsigned i, unsigned samples, GLuint fetch, const char *directory)
{
   static const uint8_t empty[4] = {0, 0, 0, 255};
   static picture want, got[4];
   const GLenum depth = cases[i].depth;
   struct image one = create_image(0, depth), copy = create_image(0, 0);
   struct image many = create_image(samples, depth);
   draw(&one, i);
   draw(&many, i);
   read(&one, want);

   unsigned drawn = 0, wrong = 0, at_ends = 0, crossing = 0, uneven = 0;
   for (unsigned s = 0; s < samples; ++s) {
      gl.BindFramebuffer(GL_FRAMEBUFFER, copy.fbo);
      gl.UseProgram(fetch);
      gl.Uniform1i(gl.GetUniformLocation(fetch, "number"), s);
      gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, many.color);
      gl.Begin(GL_TRIANGLES);
      gl.Vertex2f(-1, -1);
      gl.Vertex2f(3, -1);
      gl.Vertex2f(-1, 3);
      gl.End();
      gl.BindTexture(GL_TEXTURE_2D_MULTISAMPLE, 0);
      gl.UseProgram(0);
      read(&copy, got[s]);

      for (unsigned p = 0; p < SIZE * SIZE; ++p) {
         const unsigned x = p % SIZE, y = p / SIZE;
         drawn += !!memcmp(want[y][x], empty, 4);
         uneven += !same(got[0][y][x], got[s][y][x]);
         if (same(want[y][x], got[s][y][x]))
            continue;
         if (cases[i].lines && at_line_end(x, y))
            ++at_ends;
         else if (cases[i].crossing && at_crossing(want, x, y, got[s][y][x]))
            ++crossing;
         else
            ++wrong;
      }
   }
   CHECK(gl.GetError() == GL_NO_ERROR);
   /* Each case draws on a part of the image and leaves the rest as it was
    * cleared. Without both parts in the image with one sample, nothing has
    * arrived there, and then an equal picture proves nothing. */
   const bool usable = drawn && drawn < samples * SIZE * SIZE;
   const bool ok =
      usable &&
      (cases[i].smooth
          ? wrong && wrong < drawn / 10
          : !wrong && (!uneven || cases[i].crossing) &&
               at_ends <= samples * cases[i].lines);
   printf("%s %ux %-27s %6u samples drawn, %6u different", ok ? "PASS" : "FAIL",
          samples, cases[i].name, drawn, wrong);
   if (cases[i].lines)
      printf(", %u at the ends of lines", at_ends);
   if (cases[i].crossing)
      printf(", %u where triangles cross", crossing);
   if (uneven && !cases[i].smooth)
      printf(", %u not like the first sample", uneven);
   puts(usable ? "" : ", nothing to compare with");
   for (unsigned s = 0; s < samples && !ok && directory; ++s) {
      save(directory, samples, cases[i].name, -1, want);
      save(directory, samples, cases[i].name, s, got[s]);
   }
   fflush(stdout);
   delete_image(&one);
   delete_image(&copy);
   delete_image(&many);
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
   gl.PixelStorei(GL_UNPACK_ALIGNMENT, 1);
   gl.LineWidth(1);
   const GLuint fetch = create_program(
      "#version 150 compatibility\n"
      "void main() { gl_Position = gl_Vertex; }\n",
      "#version 150 compatibility\n",
      "uniform sampler2DMS image; uniform int number; out vec4 color;\n"
      "void main() {\n"
      "   color = texelFetch(image, ivec2(gl_FragCoord.xy), number);\n"
      "}\n");

   GLint max_samples;
   gl.GetIntegerv(GL_MAX_SAMPLES, &max_samples);
   unsigned failed = 0, count = 0;
   for (unsigned samples = 2; samples <= 4; samples *= 2) {
      if (samples > max_samples)
         continue;
      for (unsigned i = 0; i < num_cases; ++i) {
         if (only && strcmp(only, cases[i].name))
            continue;
         failed += !test(i, samples, fetch, argc > 2 ? argv[2] : NULL);
         ++count;
      }
   }
   printf("%s: %u of %u cases failed\n", failed || !count ? "FAIL" : "PASS",
          failed, count);
   return failed || !count;
}
