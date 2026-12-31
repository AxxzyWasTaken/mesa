#version 460
/* The stages of test-hk-object-type-device.c. meson.build compiles each with
 * defines of its own. */
#ifdef VERT
void main()
{
   gl_Position = vec4(gl_VertexIndex & 1, gl_VertexIndex >> 1, 0.0, 1.0);
}
#endif

#ifdef TESC
layout(vertices = 3) out;

void main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   gl_TessLevelOuter = float[](1.0, 1.0, 1.0, 1.0);
   gl_TessLevelInner = float[](1.0, 1.0);
}
#endif

#ifdef TESE
layout(TESE) in;

void main()
{
   gl_Position = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, gl_TessCoord.x);
   gl_Position.y += gl_TessCoord.y;
   gl_PointSize = 1.0;
}
#endif

#ifdef GEOM
layout(triangles) in;
layout(GEOM, max_vertices = 3) out;

void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      gl_PointSize = 1.0;
      EmitVertex();
   }
}
#endif

#ifdef FRAG
layout(location = 0) out vec4 result;

void main()
{
   result = vec4(1.0);
}
#endif
