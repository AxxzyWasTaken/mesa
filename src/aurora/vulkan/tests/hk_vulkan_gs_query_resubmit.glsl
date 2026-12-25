#version 460
/* Shaders for hk_vulkan_gs_query_resubmit.c (issue #3868).
 * Emits a triangle only for even input primitives so the compiler cannot
 * determine the emitted primitive count statically.
 */
#if defined(VERT)
void
main()
{
   const vec2 tri[3] = vec2[3](vec2(-0.5, -0.5), vec2(0.5, -0.5), vec2(0.0, 0.5));
   gl_Position = vec4(tri[gl_VertexIndex % 3], 0.0, 1.0);
}
#elif defined(GEOM)
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

void
main()
{
   if ((gl_PrimitiveIDIn & 1) != 0)
      return;

   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      EmitVertex();
   }
   EndPrimitive();
}
#elif defined(FRAG)
layout(location = 0) out vec4 color;

void
main()
{
   color = vec4(0.0, 1.0, 0.0, 1.0);
}
#endif
