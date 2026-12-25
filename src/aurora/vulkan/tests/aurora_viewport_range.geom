#version 460
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(location = 0) in vec2 at_in[];
layout(location = 0) out vec2 at;

void
main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
#ifdef INDEX
      gl_ViewportIndex = 2;
#endif
      at = at_in[i];
      EmitVertex();
   }
}
