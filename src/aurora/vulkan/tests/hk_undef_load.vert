#version 450
/* With 4, the vertices 0 to 2 are a triangle that covers the target. With 2,
 * the vertices 0 to 3 are its corners. */
layout(constant_id = 0) const float scale = 4;

void
main()
{
   const vec2 pos = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
   gl_Position = vec4(pos * scale - 1, 0, 1);
}
