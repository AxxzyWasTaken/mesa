/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450
layout(location = 0) out vec4 color;
void main()
{
   gl_Position = vec4(gl_VertexIndex & 1, gl_VertexIndex >> 1, 0, 1);
#ifdef POINT_SIZE
   gl_PointSize = 3.0;
#endif
   color = vec4(gl_VertexIndex);
}
