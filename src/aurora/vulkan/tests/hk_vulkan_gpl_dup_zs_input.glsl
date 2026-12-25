/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450

#ifdef VERT
void main()
{
   vec2 pos[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
   gl_Position = vec4(pos[gl_VertexIndex], 0.5, 1.0);
}
#endif

#ifdef FRAG_DEPTH
layout(input_attachment_index = 0, set = 0, binding = 0) uniform subpassInput inDepth;
layout(location = 0) out vec4 outColor;
void main()
{
   float d = subpassLoad(inDepth).x;
   outColor = vec4(d, 0.0, 0.0, 1.0);
}
#endif

#ifdef FRAG_STENCIL
layout(input_attachment_index = 0, set = 0, binding = 0) uniform usubpassInput inStencil;
layout(location = 0) out uvec4 outColor;
void main()
{
   uint s = subpassLoad(inStencil).x;
   outColor = uvec4(s, 0u, 0u, 1u);
}
#endif
