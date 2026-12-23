#version 460
/* Shaders for hk_vulkan_null_fs_stats.c (issue #4021).
 * mode == 0: 6-vertex quad covering x in [-1, 0], y in [-1, 1] (exact 2048 px of 64x64)
 * mode == 1: 3-vertex triangle covering [-1, 1]^2 (exact 4096 px of 64x64)
 */
#if defined(VERT)
layout(push_constant) uniform Push {
   uint full_screen;
};

void
main()
{
   vec2 p;
   if (full_screen != 0u) {
      const vec2 full[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
      p = full[gl_VertexIndex];
   } else {
      const vec2 half_quad[6] = vec2[6](
         vec2(-1.0, -1.0), vec2(0.0, -1.0), vec2(-1.0, 1.0),
         vec2(0.0, -1.0),  vec2(0.0, 1.0),  vec2(-1.0, 1.0));
      p = half_quad[gl_VertexIndex];
   }
   gl_Position = vec4(p, 0.5, 1.0);
}
#elif defined(FRAG_EMPTY)
void
main()
{
}
#endif
