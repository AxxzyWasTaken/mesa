#version 460
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_image_load_formatted : require
/* The vertex shader of hk_vulkan_vertex_storage_image.c, after the one of
 * dEQP-VK.robustness.image_robustness.*.unroll.nonvolatile.storage_image.*.vert.
 * meson.build compiles it for each type of image, with and without a format. */

layout(r32f, set = 0, binding = 0) uniform image2D result;
#ifdef FORMAT
layout(r32f, set = 0, binding = 1) uniform IMAGE image;
#else
layout(set = 0, binding = 1) uniform IMAGE image;
#endif

/* The size of the image along each axis. The faces of a cube are square. */
const int size[3] = {5, HEIGHT, 6};

#if AXES == 1
#define AT(axis, c) (c)
#elif AXES == 2
#define AT(axis, c) ivec2((axis) == 0 ? (c) : 0, (axis) == 1 ? (c) : 0)
#else
#define AT(axis, c)                                                            \
   ivec3((axis) == 0 ? (c) : 0, (axis) == 1 ? (c) : 0, (axis) == 2 ? (c) : 0)
#endif

void main()
{
   vec4 wrong = vec4(0);

   [[unroll]] for (int c = -10; c <= 10; ++c) {
      /* All of these stores are outside the image. */
      [[unroll]] for (int axis = 0; axis < AXES; ++axis) {
         if (c < 0 || c >= size[axis])
            imageStore(image, AT(axis, c), vec4(123));
      }

      [[unroll]] for (int axis = 0; axis < AXES; ++axis) {
         vec4 texel = imageLoad(image, AT(axis, c));
         if (c >= 0 && c < size[axis]) {
            texel = vec4(texel == vec4(3, 0, 0, 1) ? 0 : 1);
         } else {
            texel = vec4(texel == vec4(0) || texel == vec4(0, 0, 0, 1) ||
                         texel == vec4(123) ? 0 : 1);
         }
         wrong += abs(texel);
      }
   }

   imageStore(result, ivec2(gl_VertexIndex % 8, gl_VertexIndex / 8),
              wrong != vec4(0) ? vec4(0) : vec4(1, 0, 0, 1));
   gl_PointSize = 1.0;
   gl_Position = vec4(0, 0, 0, 1);
}
