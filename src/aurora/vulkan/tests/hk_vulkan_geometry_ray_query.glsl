#version 460
#extension GL_EXT_ray_query : require
/* The stages of hk_vulkan_geometry_ray_query.c. meson.build compiles each with
 * a define of its own. With QUERY the stage traces a ray along z from the
 * middle of its column, patch or triangle, and multiplies the value it got from
 * the stage ahead, if any, by 1 for a hit and by MISS for a miss. With QUERIES
 * it has an array of that many queries, and multiplies by the sum of their
 * results. */
layout(push_constant) uniform Push {
   uvec2 scene;
   uint corners;
};

#ifdef QUERY
/* A power of two of its own for each stage: the product tells which missed. */
#if defined(VERT)
#define MISS 0.00390625
#elif defined(TESC)
#define MISS 0.5
#elif defined(TESE)
#define MISS 0.25
#else
#define MISS 0.0625
#endif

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
#define wanted(at) 1.0
#elif defined(QUERIES)
uint column_of(vec2 at)
{
   return uint((at.x + 1.0) * 16.0);
}

/* 1 if ray i hits in this column. Every ray hits in some columns and misses in
 * others, and no two do so in the same ones. */
uint result(uint i, uint column)
{
   return ((i + 1u) >> (column % 5u)) & 1u;
}

/* All queries start before the first one is traced, and all are traced before
 * the first result is read. Bit i of the sum is the result of q[i], so a query
 * that was mistaken for another one shows. The index depends on the column: the
 * compiler cannot make it a constant, and threads that run together use
 * different queries. The last loop has another order, so that a thread with the
 * index of another one does not read back what it wrote. */
float probe(vec2 at)
{
   const uint column = column_of(at);
   rayQueryEXT q[QUERIES];
   for (uint n = 0u; n < QUERIES; ++n) {
      const uint i = (n + column) % QUERIES;
      const float x = result(i, column) != 0u ? -abs(at.x) : abs(at.x);
      rayQueryInitializeEXT(q[i], accelerationStructureEXT(scene),
                            gl_RayFlagsOpaqueEXT, 0xff, vec3(x, at.y, 0), 0.001,
                            vec3(0, 0, 1), 100.0);
   }
   for (uint n = 0u; n < QUERIES; ++n) {
      const uint i = (n + column) % QUERIES;
      while (rayQueryProceedEXT(q[i])) {
      }
   }
   uint sum = 0u;
   for (uint n = 0u; n < QUERIES; ++n) {
      const uint i = (n + 2u * column) % QUERIES;
      sum += rayQueryGetIntersectionTypeEXT(q[i], true) << i;
   }
   return float(sum);
}

float wanted(vec2 at)
{
   uint sum = 0u;
   for (uint i = 0u; i < QUERIES; ++i)
      sum += result(i, column_of(at)) << i;
   return float(sum);
}
#else
#define probe(at) 1.0
#define wanted(at) 1.0
#endif

#ifdef VERT
/* 32 columns side by side: patches or strips of four corners, or two triangles
 * each. */
layout(location = 0) flat out float value;

void main()
{
   const uint order[6] = uint[](0u, 1u, 2u, 3u, 2u, 1u);
   const uint corner = order[uint(gl_VertexIndex) % corners];
   const uint column = uint(gl_VertexIndex) / corners;
   gl_Position = vec4(float(column + (corner & 1u)) / 16.0 - 1.0,
                      float(corner >> 1) * 2.0 - 1.0, 0, 1);
   value = probe(vec2((float(column) + 0.5) / 16.0 - 1.0, 0));
}
#endif

#ifdef TESC
layout(vertices = 4) out;
layout(location = 0) in float value_in[];
layout(location = 0) out float corner_value[];

void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = 2.0;
   gl_TessLevelOuter[2] = gl_TessLevelOuter[3] = 2.0;
   gl_TessLevelInner[0] = gl_TessLevelInner[1] = 2.0;
   corner_value[gl_InvocationID] =
      value_in[gl_InvocationID] *
      probe((gl_in[0].gl_Position.xy + gl_in[3].gl_Position.xy) / 2.0);
}
#endif

#ifdef TESE
layout(quads, equal_spacing, ccw) in;
layout(location = 0) in float corner_value[];
layout(location = 0) flat out float value;

void main()
{
   const vec2 lo = gl_in[0].gl_Position.xy, hi = gl_in[3].gl_Position.xy;
   gl_Position = vec4(mix(lo, hi, gl_TessCoord.xy), 0, 1);
   /* The mean, so that each thread of the vertex and control shader counts. */
   value = (corner_value[0] + corner_value[1] + corner_value[2] +
            corner_value[3]) / 4.0 * probe((lo + hi) / 2.0);
}
#endif

#ifdef GEOM
/* enum emit in hk_vulkan_geometry_ray_query.c */
#define EMIT_ALWAYS 0u
#define EMIT_ON_HIT 1u
layout(constant_id = 0) const uint EMIT = EMIT_ALWAYS;

layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in float value_in[];
layout(location = 0) flat out float value;

void main()
{
   const vec2 middle = (gl_in[0].gl_Position.xy + gl_in[1].gl_Position.xy +
                        gl_in[2].gl_Position.xy) / 3.0;
   /* Not const. Without a query drawn would then be a specialization constant,
    * and glslang before 16.7 writes invalid SPIR-V for one with this "||". */
   float traced = probe(middle);
   const bool drawn = EMIT == EMIT_ALWAYS ||
                      (traced == wanted(middle)) == (EMIT == EMIT_ON_HIT);
   /* The same as each of the three, unless they differ. A plain copy of each
    * vertex would not do: the driver folds such a shader into the vertex
    * shader, which then does not run as a kernel. */
   const float ahead =
      value_in[0] * 0.5 + value_in[1] * 0.25 + value_in[2] * 0.25;
   for (int i = 0; i < 3; ++i) {
      /* A strip of two vertices and one of a single vertex draw nothing. Only
       * the geometry kernel turns strips into an index buffer. The replay
       * finds its vertex by number, and all three are always emitted, so that
       * a wrong ray there cannot hide the triangle. */
      if (i == 2 && !drawn)
         EndPrimitive();
      gl_Position = gl_in[i].gl_Position;
      value = ahead * traced;
      EmitVertex();
   }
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
