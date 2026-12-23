#version 460
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#ifdef PER_VERTEX
#extension GL_EXT_fragment_shader_barycentric : require
#endif
/* The stages of hk_vulkan_vertex_output16.c. meson.build compiles each with
 * defines of its own. A 16-bit number goes from stage to stage. The vertices of
 * a triangle in column n have n + 1, n + 9 and n + 17, counted from 0. */

#ifdef INTEGER
#define NUMBER uint16_t
#else
#define NUMBER float16_t
#endif

/* n + 1 again, if all three are right. */
float combine(float16_t a, float16_t b, float16_t c)
{
   return float(b) + float(c) - float(a) - 24.0;
}

#ifdef VERT
layout(location = 0) flat out NUMBER number;
#ifdef CAPTURE
/* Vulkan captures no 16-bit numbers. */
layout(xfb_buffer = 0, xfb_offset = 0, xfb_stride = 4,
       location = 1) out float captured;
#endif

/* Eight columns side by side, 8 pixels wide. Vertices 0 to 47 are two triangles
 * for each column, those behind them a line from top to bottom. */
void main()
{
   const uint i = uint(gl_VertexIndex);
   uint column, vertex;
   vec2 at; /* In pixels, from the upper left corner of the column. */
   if (i < 48u) {
      /* Corners 0, 1, 2 and 3, 2, 1. */
      const uint corner = i % 6u < 3u ? i % 6u : 6u - i % 6u;
      column = i / 6u;
      vertex = i % 3u;
      at = vec2((corner & 1u) == 0u ? 1.75 : 6.25, corner < 2u ? 0.0 : 64.0);
   } else {
      column = (i - 48u) / 2u;
      vertex = i % 2u;
      at = vec2(4.5, vertex == 0u ? 2.25 : 61.25);
   }
   const float value = float(column + 1u + 8u * vertex);
   gl_Position = vec4((at.x + 8.0 * float(column)) / 32.0 - 1.0,
                      at.y / 32.0 - 1.0, 0, 1);
   number = NUMBER(value);
#ifdef CAPTURE
   captured = value;
#endif
}
#endif

#ifdef TESC
layout(vertices = 3) out;
layout(location = 0) in float16_t number_in[];
layout(location = 0) out float16_t number[];

void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   number[gl_InvocationID] = number_in[gl_InvocationID];
   gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = gl_TessLevelOuter[2] = 1.0;
   gl_TessLevelInner[0] = 1.0;
}
#endif

#ifdef TESE
layout(triangles, equal_spacing, ccw) in;
layout(location = 0) in float16_t number_in[];
layout(location = 0) flat out float16_t number;

void main()
{
   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +
                 gl_TessCoord.y * gl_in[1].gl_Position +
                 gl_TessCoord.z * gl_in[2].gl_Position;
   number = float16_t(combine(number_in[0], number_in[1], number_in[2]));
}
#endif

#ifdef GEOM
/* Each vertex needs the numbers of all three, so the driver cannot fold this
 * into the vertex shader. */
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in float16_t number_in[];
layout(location = 0) flat out float16_t number;

void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      number = float16_t(combine(number_in[0], number_in[1], number_in[2]));
      EmitVertex();
   }
   EndPrimitive();
}
#endif

#ifdef FRAG
#ifdef PER_VERTEX
layout(location = 0) pervertexEXT in float16_t number[];
#else
layout(location = 0) flat in NUMBER number;
#endif
layout(location = 0) out float color;

void main()
{
#ifdef PER_VERTEX
   color = combine(number[0], number[1], number[2]);
#else
   color = float(number);
#endif
}
#endif
