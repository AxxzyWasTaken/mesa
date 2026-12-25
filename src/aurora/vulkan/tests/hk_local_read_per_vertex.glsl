#version 460
#extension GL_EXT_fragment_shader_barycentric : enable
/* Shaders of test-hk-local-read-per-vertex-device.c: a fragment shader with
 * PerVertexKHR inputs that may read the color attachment it writes, and the
 * stages before it. With SHARED, an input that is not PerVertexKHR has the other
 * half of the location. With SAMPLED, only samples other than the first read
 * that one, or gl_PrimitiveID if there is none. */
#ifdef FLAT
#define INTERPOLATION flat
#else
#define INTERPOLATION
#endif
#if defined(VERT)
#ifdef SHARED
layout(location = 0) out vec2 value;
layout(location = 0, component = 2) out vec2 other;
#else
layout(location = 0) out vec4 value;
#endif
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
#ifdef SHARED
   value = vec2(gl_VertexIndex + 2);
   other = vec2(gl_VertexIndex + 5);
#else
   value = vec4(gl_VertexIndex + 2);
#endif
}
#elif defined(XFB)
#ifdef SHARED
layout(location = 0, xfb_buffer = 0, xfb_offset = 0) out vec2 value;
layout(location = 0, component = 2, xfb_buffer = 0, xfb_offset = 8) out vec2 other;
#else
layout(location = 0, xfb_buffer = 0, xfb_offset = 0) out vec4 value;
#endif
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
#ifdef SHARED
   value = vec2(gl_VertexIndex + 2);
   other = vec2(gl_VertexIndex + 5);
#else
   value = vec4(gl_VertexIndex + 2);
#endif
}
#elif defined(GEOM)
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
#ifdef SHARED
layout(location = 0) in vec2 value_in[];
layout(location = 0, component = 2) in vec2 other_in[];
layout(location = 0) out vec2 value;
layout(location = 0, component = 2) out vec2 other;
#else
layout(location = 0) in vec4 value_in[];
layout(location = 0) out vec4 value;
#endif
void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      value = value_in[i] * 2;
#ifdef SHARED
      other = other_in[i] * 2;
#endif
      EmitVertex();
   }
}
#elif defined(FRAG)
#ifdef LOCAL_READ
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput prior;
#endif
#ifdef SHARED
layout(location = 0) INTERPOLATION pervertexEXT in vec2 value[];
layout(location = 0, component = 2) INTERPOLATION in vec2 other;
#else
layout(location = 0) INTERPOLATION pervertexEXT in vec4 value[];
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
#elif defined(SHARED) && defined(SAMPLED)
   color = vec4(value[1], gl_SampleID > 0 ? other : vec2(0));
#elif defined(SHARED)
   color = vec4(value[1], other);
#elif defined(SAMPLED)
   color = value[1] + (gl_SampleID > 0 ? gl_PrimitiveID : 0);
#else
   color = value[1];
#endif
#ifdef LOCAL_READ
   color += subpassLoad(prior);
#endif
}
#endif
