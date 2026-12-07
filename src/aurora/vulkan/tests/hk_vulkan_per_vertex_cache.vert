#version 460
layout(location = 0) out vec4 color;
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 1 : -1, gl_VertexIndex == 2 ? 1 : -1, 0, 1);
   color = vec4(gl_VertexIndex, 0, 0, 1);
}
