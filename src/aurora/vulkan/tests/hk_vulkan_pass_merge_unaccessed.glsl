/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#version 450

#ifdef VERT
void main()
{
   vec2 p[3] = vec2[3](
      vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
   gl_Position = vec4(p[gl_VertexIndex], 0.5, 1.0);
}
#endif

#ifdef FRAG_WRITE1
layout(location = 0) out vec4 o0;
void main()
{
   o0 = vec4(0.0, 0.0, 1.0, 1.0);
}
#endif

#ifdef FRAG_WRITE_RED
layout(location = 0) out vec4 o0;
void main()
{
   o0 = vec4(1.0, 0.0, 0.0, 1.0);
}
#endif

#ifdef FRAG_LOCAL_READ
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput in_color;
layout(location = 1) out vec4 o1;
void main()
{
   o1 = subpassLoad(in_color);
}
#endif
