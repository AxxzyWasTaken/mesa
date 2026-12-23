/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450

/* One triangle that covers the viewport. Its depth goes from -1 at the left
 * edge of the viewport to 2 at the right edge.
 */
void main()
{
   vec2 pos = vec2(gl_VertexIndex == 1 ? 3.0 : -1.0,
                   gl_VertexIndex == 2 ? 3.0 : -1.0);
   gl_Position = vec4(pos, 1.5 * pos.x + 0.5, 1.0);
}
