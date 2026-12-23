/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450
layout(push_constant) uniform Push { vec2 pos[3]; };
void main()
{
   gl_Position = vec4(pos[gl_VertexIndex], 0.0, 1.0);
   gl_PointSize = 1.0;
}
