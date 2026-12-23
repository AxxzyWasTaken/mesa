#version 460
layout(vertices = 3) out;
layout(location = 0) in vec2 at_in[];
layout(location = 0) out vec2 at[];

void
main()
{
   gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
   at[gl_InvocationID] = at_in[gl_InvocationID];
   gl_TessLevelOuter[0] = gl_TessLevelOuter[1] = gl_TessLevelOuter[2] = 2.0;
   gl_TessLevelInner[0] = 2.0;
}
