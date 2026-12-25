/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 460
#extension GL_EXT_buffer_reference : require

layout(buffer_reference, std430) writeonly buffer Values {
   uint values[];
};

layout(push_constant) uniform Push {
   Values vertices, fragments;
};

#ifdef CAPTURE
layout(xfb_buffer = 0, xfb_stride = 4, xfb_offset = 0, location = 0)
   flat out uint value;
#endif

void
main()
{
#ifdef STORE
   vertices.values[gl_VertexIndex] = gl_VertexIndex + 1;
#endif
#ifdef CAPTURE
   value = gl_VertexIndex + 1;
#endif
   gl_Position = vec4(vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1) * 4 - 1,
                      0.25, 1);
}
