#version 460
layout(triangles, equal_spacing) in;
layout(location = 0) in vec2 at_in[];
layout(location = 0) out vec2 at;

/* In the plane of the triangle, also with perspective. */
void
main()
{
   vec4 p = vec4(0.0);
   vec2 a = vec2(0.0);

   for (int i = 0; i < 3; ++i) {
      p += gl_TessCoord[i] * gl_in[i].gl_Position;
      a += gl_TessCoord[i] * at_in[i];
   }
   gl_Position = p;
   at = a;
}
