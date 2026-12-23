#version 460
#extension GL_EXT_fragment_shader_barycentric : enable
/* Shaders of test-hk-local-read-per-vertex-device.c: a fragment shader with
 * PerVertexKHR inputs that may read the color attachment it writes, and the
 * stages before it. */
#if defined(VERT)
layout(location = 0) out vec4 value;
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
   value = vec4(gl_VertexIndex + 2);
}
#elif defined(XFB)
layout(location = 0, xfb_buffer = 0, xfb_offset = 0) out vec4 value;
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
   value = vec4(gl_VertexIndex + 2);
}
#elif defined(GEOM)
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in vec4 value_in[];
layout(location = 0) out vec4 value;
void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      value = value_in[i] * 2;
      EmitVertex();
   }
}
#elif defined(FRAG)
#ifdef LOCAL_READ
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput prior;
#endif
#ifdef FLAT
layout(location = 0) flat pervertexEXT in vec4 value[];
#else
layout(location = 0) pervertexEXT in vec4 value[];
#endif
layout(location = 0) out vec4 color;
void main()
{
#ifdef DISCARD
   if (gl_FragCoord.x < 8)
      discard;
#endif
#ifdef WEIGHTS
   color = value[0] * gl_BaryCoordEXT.x + value[1] * gl_BaryCoordEXT.y +
           value[2] * gl_BaryCoordEXT.z;
#else
   color = value[1];
#endif
#ifdef LOCAL_READ
   color += subpassLoad(prior);
#endif
}
#endif
