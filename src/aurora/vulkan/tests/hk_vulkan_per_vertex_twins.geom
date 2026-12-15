#version 460
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) in vec4 color_in[];
layout(location = 0) out vec4 color;
void main()
{
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      color = color_in[i] * textureLod(tex, gl_in[i].gl_Position.xy, 0);
      EmitVertex();
   }
}
