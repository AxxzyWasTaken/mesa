#version 460
#extension GL_EXT_ray_query : require

/* Shaders for hk_vulkan_ray_query_aoa.c (issue #3986).
 *
 * The scene has 5 opaque triangles at x-bands 0..4 with distinct depths
 * z = 1..5, and band 5 is empty (miss). A ray from (band + 0.5, 0, 0) along
 * +Z hits at t = band + 1 for band < 5 and misses for band == 5.
 */
layout(push_constant) uniform Push {
   uvec2 scene;
   uint seed;
};

vec3
band_origin(uint band)
{
   return vec3(float(band) + 0.5, 0.0, 0.0);
}

uint
encode_hit(uint type, float t)
{
   if (type != gl_RayQueryCommittedIntersectionTriangleEXT)
      return 0u;
   return (type << 16) | uint(t + 0.5);
}

uint
encode_nibble(uint type, float t)
{
   if (type != gl_RayQueryCommittedIntersectionTriangleEXT)
      return 0u;
   return uint(t + 0.5) & 0xfu;
}

#if defined(COMP_CONST)
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) writeonly buffer Out {
   uint out_data[];
};

void
main()
{
   uint tid = gl_GlobalInvocationID.x;
   rayQueryEXT q[2][2];

   rayQueryInitializeEXT(q[0][0], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(0u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);
   rayQueryInitializeEXT(q[0][1], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(5u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);
   rayQueryInitializeEXT(q[1][0], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(2u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);
   rayQueryInitializeEXT(q[1][1], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(4u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);

   while (rayQueryProceedEXT(q[0][0])) {}
   while (rayQueryProceedEXT(q[0][1])) {}
   while (rayQueryProceedEXT(q[1][0])) {}
   while (rayQueryProceedEXT(q[1][1])) {}

   out_data[tid * 4u + 3u] =
      encode_hit(rayQueryGetIntersectionTypeEXT(q[1][1], true),
                 rayQueryGetIntersectionTEXT(q[1][1], true));
   out_data[tid * 4u + 2u] =
      encode_hit(rayQueryGetIntersectionTypeEXT(q[1][0], true),
                 rayQueryGetIntersectionTEXT(q[1][0], true));
   out_data[tid * 4u + 1u] =
      encode_hit(rayQueryGetIntersectionTypeEXT(q[0][1], true),
                 rayQueryGetIntersectionTEXT(q[0][1], true));
   out_data[tid * 4u + 0u] =
      encode_hit(rayQueryGetIntersectionTypeEXT(q[0][0], true),
                 rayQueryGetIntersectionTEXT(q[0][0], true));
}

#elif defined(COMP_DYN)
layout(local_size_x = 32) in;
layout(set = 0, binding = 0, std430) writeonly buffer Out {
   uint out_data[];
};

void
main()
{
   uint tid = gl_GlobalInvocationID.x;
   rayQueryEXT q[2][3];

   for (uint ri = 0u; ri < 2u; ++ri) {
      uint r = (ri + tid + seed) % 2u;
      for (uint ci = 0u; ci < 3u; ++ci) {
         uint c = (ci + tid + seed) % 3u;
         uint band = (r * 3u + c + tid) % 6u;
         rayQueryInitializeEXT(q[r][c], accelerationStructureEXT(scene),
                               gl_RayFlagsOpaqueEXT, 0xff, band_origin(band),
                               0.001, vec3(0.0, 0.0, 1.0), 100.0);
      }
   }

   for (uint ri = 0u; ri < 2u; ++ri) {
      uint r = (ri + tid + 1u) % 2u;
      for (uint ci = 0u; ci < 3u; ++ci) {
         uint c = (ci + tid) % 3u;
         while (rayQueryProceedEXT(q[r][c])) {}
      }
   }

   for (uint ri = 0u; ri < 2u; ++ri) {
      uint r = (ri + tid) % 2u;
      for (uint ci = 0u; ci < 3u; ++ci) {
         uint c = (ci + 2u * tid + 1u) % 3u;
         uint type = rayQueryGetIntersectionTypeEXT(q[r][c], true);
         float t = rayQueryGetIntersectionTEXT(q[r][c], true);
         out_data[tid * 6u + r * 3u + c] = encode_hit(type, t);
      }
   }
}

#elif defined(VERT)
void
main()
{
   const vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
   gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
}

#elif defined(TESC)
layout(vertices = 3) out;

void
main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   if (gl_InvocationID == 0) {
      gl_TessLevelOuter[0] = 1.0;
      gl_TessLevelOuter[1] = 1.0;
      gl_TessLevelOuter[2] = 1.0;
      gl_TessLevelInner[0] = 1.0;
   }
}

#elif defined(TESE_AOA)
layout(triangles, equal_spacing, ccw) in;
layout(location = 0) out uint tes_packed;

void
main()
{
   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +
                 gl_TessCoord.y * gl_in[1].gl_Position +
                 gl_TessCoord.z * gl_in[2].gl_Position;

   rayQueryEXT q[2][2];
   rayQueryInitializeEXT(q[0][0], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(0u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);
   rayQueryInitializeEXT(q[0][1], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(5u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);
   rayQueryInitializeEXT(q[1][0], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(2u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);
   rayQueryInitializeEXT(q[1][1], accelerationStructureEXT(scene),
                         gl_RayFlagsOpaqueEXT, 0xff, band_origin(4u), 0.001,
                         vec3(0.0, 0.0, 1.0), 100.0);

   while (rayQueryProceedEXT(q[0][0])) {}
   while (rayQueryProceedEXT(q[0][1])) {}
   while (rayQueryProceedEXT(q[1][0])) {}
   while (rayQueryProceedEXT(q[1][1])) {}

   uint v00 = encode_nibble(rayQueryGetIntersectionTypeEXT(q[0][0], true),
                            rayQueryGetIntersectionTEXT(q[0][0], true));
   uint v01 = encode_nibble(rayQueryGetIntersectionTypeEXT(q[0][1], true),
                            rayQueryGetIntersectionTEXT(q[0][1], true));
   uint v10 = encode_nibble(rayQueryGetIntersectionTypeEXT(q[1][0], true),
                            rayQueryGetIntersectionTEXT(q[1][0], true));
   uint v11 = encode_nibble(rayQueryGetIntersectionTypeEXT(q[1][1], true),
                            rayQueryGetIntersectionTEXT(q[1][1], true));
   tes_packed = v00 | (v01 << 4) | (v10 << 8) | (v11 << 12);
}

#elif defined(GEOM_AOA)
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in uint tes_packed[];
layout(location = 0) flat out uvec2 gs_out;

void
main()
{
   rayQueryEXT q[2][3];
   uint s = uint(gl_PrimitiveIDIn) + seed;

   for (uint ri = 0u; ri < 2u; ++ri) {
      uint r = (ri + s) % 2u;
      for (uint ci = 0u; ci < 3u; ++ci) {
         uint c = (ci + s) % 3u;
         uint band = (r * 3u + c) % 6u;
         rayQueryInitializeEXT(q[r][c], accelerationStructureEXT(scene),
                               gl_RayFlagsOpaqueEXT, 0xff, band_origin(band),
                               0.001, vec3(0.0, 0.0, 1.0), 100.0);
      }
   }

   for (uint ri = 0u; ri < 2u; ++ri) {
      uint r = (ri + s + 1u) % 2u;
      for (uint ci = 0u; ci < 3u; ++ci) {
         uint c = (ci + s) % 3u;
         while (rayQueryProceedEXT(q[r][c])) {}
      }
   }

   uint gs_packed = 0u;
   for (uint ri = 0u; ri < 2u; ++ri) {
      uint r = (ri + s) % 2u;
      for (uint ci = 0u; ci < 3u; ++ci) {
         uint c = (ci + 2u * s + 1u) % 3u;
         uint v = encode_nibble(rayQueryGetIntersectionTypeEXT(q[r][c], true),
                                rayQueryGetIntersectionTEXT(q[r][c], true));
         gs_packed |= v << (4u * (r * 3u + c));
      }
   }

   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      gs_out = uvec2(tes_packed[i], gs_packed);
      EmitVertex();
   }
   EndPrimitive();
}

#elif defined(FRAG)
layout(location = 0) flat in uvec2 gs_out;
layout(location = 0) out uvec2 frag_color;

void
main()
{
   frag_color = gs_out;
}
#endif
