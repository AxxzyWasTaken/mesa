#version 460
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(set = 0, binding = 3) uniform sampler2D tex;
layout(location = 0) out float shade;
void main() {
   for (int i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      shade = textureLod(tex, vec2(0.5), 0.0).x;
      EmitVertex();
   }
}
