#version 460
/* The stages of test-hk-empty-draw-waits-device.c. meson.build compiles each
 * with defines of its own. */
#ifdef VERT
#ifdef READS
#extension GL_EXT_samplerless_texture_functions : require
layout(set = 0, binding = 0) uniform texture2D image;
layout(set = 0, binding = 1, std430) buffer Data {
   float data[];
};
#endif

void main()
{
#ifdef READS
   data[gl_VertexIndex] = texelFetch(image, ivec2(gl_VertexIndex, 0), 0).x;
#endif
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
}
#endif

#ifdef GEOM
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

void main()
{
#ifndef EMPTY
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position * vec4(0.5, 0.5, 1, 1);
      EmitVertex();
   }
   EndPrimitive();
#endif
}
#endif

#ifdef FRAG
layout(location = 0) out vec4 color;

void main()
{
   color = vec4(1);
}
#endif
