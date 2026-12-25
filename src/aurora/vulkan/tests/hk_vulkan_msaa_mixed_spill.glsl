/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#version 450

#ifdef VERT
void main()
{
   vec2 p[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
   gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
}
#endif

#ifdef FRAG
layout(push_constant) uniform PC {
   float scale;
} pc;

layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
layout(location = 2) out vec4 o2;
layout(location = 3) out vec4 o3;
layout(location = 4) out vec4 o4;
layout(location = 5) out vec4 o5;
layout(location = 6) out vec4 o6;
layout(location = 7) out vec4 o7;

void main()
{
   float s = pc.scale;
   o0 = vec4(0.125 * s, 0.250 * s, 0.375 * s, 0.500 * s);
   o1 = vec4(0.250 * s, 0.375 * s, 0.500 * s, 0.625 * s);
   o2 = vec4(0.375 * s, 0.500 * s, 0.625 * s, 0.750 * s);
   o3 = vec4(0.500 * s, 0.625 * s, 0.750 * s, 0.875 * s);
   o4 = vec4(0.625 * s, 0.750 * s, 0.875 * s, 1.000 * s);
   o5 = vec4(0.750 * s, 0.875 * s, 0.125 * s, 0.250 * s);
   o6 = vec4(0.875 * s, 0.125 * s, 0.250 * s, 0.375 * s);
   o7 = vec4(0.500 * s, 0.250 * s, 0.750 * s, 0.125 * s);
}
#endif

#ifdef COMP_READ
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;

layout(set = 0, binding = 0) uniform sampler2DMS ms_tex;
layout(set = 0, binding = 1, std430) writeonly buffer OutBuf {
   vec4 vals[];
} out_buf;

layout(push_constant) uniform ReadPC {
   int x;
   int y;
   int samples;
} rpc;

void main()
{
   for (int s = 0; s < rpc.samples; ++s)
      out_buf.vals[s] = texelFetch(ms_tex, ivec2(rpc.x, rpc.y), s);
}
#endif
