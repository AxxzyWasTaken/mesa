#version 450
layout(vertices = 3) out;
layout(location = 0) in vec4 v[];
layout(location = 0) out vec4 c[];
void main()
{
   c[gl_InvocationID] = v[gl_InvocationID];
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = gl_TessLevelOuter[2] = 2.0;
   gl_TessLevelInner[0] = 2.0;
}
