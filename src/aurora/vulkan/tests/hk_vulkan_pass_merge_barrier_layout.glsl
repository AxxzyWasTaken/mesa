/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#version 450

#ifdef VERT
void main()
{
   vec2 p[3] = vec2[3](
      vec2(-0.9, -0.9), vec2(0.9, -0.3), vec2(-0.3, 0.9));
   gl_Position = vec4(p[gl_VertexIndex], 0.25, 1.0);
}
#endif

#ifdef FRAG_WRITE2
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main()
{
   o0 = vec4(0.0, 0.0, 1.0, 1.0);
   o1 = vec4(0.0, 1.0, 0.0, 1.0);
}
#endif

#ifdef FRAG_WRITE1
layout(location = 0) out vec4 o0;
void main()
{
   o0 = vec4(0.25, 0.5, 0.75, 1.0);
}
#endif

#ifdef FRAG_SAMPLE
layout(set = 0, binding = 0) uniform sampler2D tex;
layout(location = 0) out vec4 o0;
void main()
{
   o0 = texelFetch(tex, ivec2(16, 16), 0);
}
#endif
