#version 460
#extension GL_EXT_ray_query : require
/* The stages of hk_vulkan_vertex_ray_query.c. meson.build compiles each with
 * defines of its own. With QUERY a stage traces rays along z, and the scene is
 * above the left half of the target. */
layout(push_constant) uniform Push {
   uvec2 scene;
   uint rows; /* That the target has: one for each instance. */
};

#ifdef QUERY
#define MISS 0.03125

/* 1 for a hit, MISS for a miss. */
float probe(vec2 at)
{
   rayQueryEXT query;
   rayQueryInitializeEXT(query, accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, vec3(at, 0), 0.001,
                         vec3(0, 0, 1), 100.0);
   while (rayQueryProceedEXT(query)) {
   }
   return rayQueryGetIntersectionTypeEXT(query, true) ==
                gl_RayQueryCommittedIntersectionTriangleEXT
             ? 1.0
             : MISS;
}
#endif

#ifdef VERT
#ifdef CAPTURE
layout(xfb_buffer = 0, xfb_offset = 0, xfb_stride = 4,
       location = 0) flat out float value;
#else
layout(location = 0) flat out float value;
#endif

#ifdef TEXTURE
/* A texel for each column, with the number of the column, from 1 on. */
layout(set = 0, binding = 0) uniform sampler2D numbers;
#endif

/* Sixteen columns side by side, of two triangles each, in every row. */
vec2 place(uint column, uint row, uint corner)
{
   return vec2(float(column + (corner & 1u)) / 8.0 - 1.0,
               float(row + (corner >> 1)) / float(rows) * 2.0 - 1.0);
}

void main()
{
   /* Corners 0, 1, 2 and 3, 2, 1. */
   const uint i = uint(gl_VertexIndex) % 6u;
   const uint column = uint(gl_VertexIndex) / 6u;
   const uint row = uint(gl_InstanceIndex);
   uint corner = i < 3u ? i : 6u - i;
   float result = 1.0;

#ifdef QUERY
   /* Each vertex has a ray of its own, halfway to the middle of the column. */
   const vec2 middle = vec2((float(column) + 0.5) / 8.0 - 1.0, 0);
   result = probe(mix(place(column, row, corner), middle, 0.5));
   float wanted = column < 8u ? 1.0 : MISS;
#ifdef TEXTURE
   result *=
      textureLod(numbers, vec2((float(column) + 0.5) / 16.0, 0.5), 0.0).r;
   wanted *= float(column + 1u);
#endif
   /* The first vertex gives a triangle its value. Another one with a wrong
    * result moves onto the first, and the triangle is gone. */
   if (result != wanted)
      corner = i < 3u ? 0u : 3u;
#endif

   gl_Position = vec4(place(column, row, corner), 0, 1);
   value = result + float(row) * 32.0;
}
#endif

#ifdef TESC
layout(vertices = 3) out;
layout(location = 0) in float value[];
layout(location = 0) out float corner_value[];

void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   corner_value[gl_InvocationID] = value[gl_InvocationID];
   gl_TessLevelOuter[0] = 1.0;
   gl_TessLevelOuter[1] = 1.0;
   gl_TessLevelOuter[2] = 1.0;
   gl_TessLevelInner[0] = 1.0;
}
#endif

#ifdef TESE
/* At level 1 the patch stays one triangle. */
layout(triangles, equal_spacing, ccw) in;
layout(location = 0) in float corner_value[];
layout(location = 0) flat out float value;

void main()
{
   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +
                 gl_TessCoord.y * gl_in[1].gl_Position +
                 gl_TessCoord.z * gl_in[2].gl_Position;
   value = corner_value[0];
}
#endif

#ifdef GEOM
/* The driver folds a geometry shader that only copies one triangle into the
 * vertex shader. It keeps one that could emit more vertices (VERTICES). */
layout(triangles) in;
layout(triangle_strip, max_vertices = VERTICES) out;
layout(location = 0) in float value_in[];
layout(location = 0) flat out float value;

void emit(int i, float result)
{
   gl_Position = gl_in[i].gl_Position;
   value = result;
   EmitVertex();
}

void main()
{
#ifdef QUERY
   /* Only a hit completes the triangle, so that the kernel that writes the
    * index buffer needs the ray too. Otherwise that kernel has no query. */
   const float traced = probe((gl_in[0].gl_Position.xy +
                               gl_in[1].gl_Position.xy +
                               gl_in[2].gl_Position.xy) / 3.0);
   emit(0, value_in[0] * traced);
   emit(1, value_in[1] * traced);
   if (traced != 1.0)
      EndPrimitive();
   emit(2, value_in[2] * traced);
#else
   emit(0, value_in[0]);
   emit(1, value_in[1]);
   emit(2, value_in[2]);
#endif
   EndPrimitive();
}
#endif

#ifdef FRAG
layout(location = 0) flat in float value;
layout(location = 0) out float color;

void main()
{
   color = value;
}
#endif
