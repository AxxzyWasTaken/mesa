#version 450
layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;
layout(constant_id = 0) const int kind = 0;
layout(location = 0) in vec4 v[];
layout(location = 0) out vec4 o;
void main()
{
   /* 0: how many vertices this emits depends on its input, so the draw needs a
    *    count buffer and an index buffer.
    * 1: always the input triangle, wound the other way.
    * 2: always the input triangle. */
   for (int i = 0; i < 3; ++i) {
      const int j = kind == 1 ? 2 - i : i;
      if (kind != 0 || v[j].x >= 0.0) {
         o = v[j];
         gl_Position = gl_in[j].gl_Position;
         EmitVertex();
      }
   }
}
