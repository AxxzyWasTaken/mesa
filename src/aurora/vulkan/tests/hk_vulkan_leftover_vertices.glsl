#version 460
/* The stages of hk_vulkan_leftover_vertices.c. meson.build compiles each with a
 * define of its own, and the evaluation shader with CAPTURE too. */

#ifdef VERT
layout(location = 0) out uint id;

/* Three vertices in a row are the corners of a triangle in a cell of its own: a
 * column for each three vertices, a row for each instance. create_picture() in
 * the program has the same triangles. */
void main()
{
   const uint vertex = uint(gl_VertexIndex);
   const uint instance = uint(gl_InstanceIndex);
   const uint corner = vertex % 3u;
   const vec2 cell = vec2(vertex / 3u, instance) * 16.0;
   const vec2 at = cell + vec2(corner == 1u ? 14.5 : 1.0,
                               corner == 2u ? 14.5 : 1.0);
   gl_Position = vec4(at / 32.0 - 1.0, 0, 1);
   id = (instance + 1u) * 16u + vertex;
}
#endif

#ifdef TESC
layout(vertices = 3) out;
layout(location = 0) in uint id_in[];
layout(location = 0) out uint id[];

void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   id[gl_InvocationID] = id_in[gl_InvocationID];
   gl_TessLevelOuter[0] = 1.0;
   gl_TessLevelOuter[1] = 1.0;
   gl_TessLevelOuter[2] = 1.0;
   gl_TessLevelInner[0] = 1.0;
}
#endif

#ifdef TESE
/* At level 1 the patch stays one triangle. All of it gets the three vertices
 * that the control shader read. */
layout(triangles, equal_spacing, ccw) in;
layout(location = 0) in uint id[];
#ifdef CAPTURE
layout(xfb_buffer = 0, xfb_offset = 0, xfb_stride = 12,
       location = 0) flat out uvec3 ids;
#else
layout(location = 0) flat out uvec3 ids;
#endif

void main()
{
   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +
                 gl_TessCoord.y * gl_in[1].gl_Position +
                 gl_TessCoord.z * gl_in[2].gl_Position;
   ids = uvec3(id[0], id[1], id[2]);
}
#endif

#ifdef GEOM
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) flat in uvec3 ids_in[];
layout(location = 0) flat out uvec3 ids;

void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      ids = ids_in[i];
      EmitVertex();
   }
}
#endif

#ifdef FRAG
layout(location = 0) flat in uvec3 ids;
layout(location = 0) out uvec4 color;

void main()
{
   color = uvec4(ids, 0);
}
#endif
