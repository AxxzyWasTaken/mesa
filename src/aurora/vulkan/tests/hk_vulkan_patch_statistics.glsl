#version 460
/* The stages of hk_vulkan_patch_statistics.c. meson.build compiles each with a
 * define of its own. */

#ifdef VERT
layout(push_constant) uniform Push {
   uint discarded; /* The tessellator discards that many patches, from 0 on. */
};
layout(location = 0) out float level;

/* A zigzag, so that any three vertices in a row make a triangle. Each instance
 * has a place of its own, and no result fits another vertex or instance. */
void main()
{
   const uint i = uint(gl_VertexIndex);
   gl_Position = vec4(float(i / 2u) / 8.0 - 1.0,
                      float(i & 1u) / 4.0 + float(gl_InstanceIndex) / 2.0 - 1.0,
                      0, 1);
   level = i / 3u < discarded ? 0.0 : 2.0;
}
#endif

#ifdef TESC
layout(vertices = 3) out;
layout(location = 0) in float level[];

void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   gl_TessLevelOuter[0] = level[0];
   gl_TessLevelOuter[1] = level[0];
   gl_TessLevelOuter[2] = level[0];
   gl_TessLevelInner[0] = 2.0;
}
#endif

#ifdef TESE
layout(triangles, equal_spacing, ccw) in;

void main()
{
   gl_Position = gl_TessCoord.x * gl_in[0].gl_Position +
                 gl_TessCoord.y * gl_in[1].gl_Position +
                 gl_TessCoord.z * gl_in[2].gl_Position;
}
#endif

#ifdef FRAG
layout(location = 0) out vec4 color;

void main()
{
   color = vec4(1);
}
#endif
