/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450

layout(push_constant) uniform Push {
   vec4 pos[3]; /* x, y and z in NDC, and w */
   vec4 plane;  /* keeps x * plane.x + y * plane.y + plane.z >= 0 */
};
out gl_PerVertex {
   vec4 gl_Position;
   float gl_ClipDistance[CLIPS];
};

void main()
{
   /* The index of a push constant has to be dynamically uniform. */
   vec4 p = gl_VertexIndex == 0 ? pos[0] : gl_VertexIndex == 1 ? pos[1] : pos[2];
   gl_Position = vec4(p.xyz * p.w, p.w);
   for (int i = 0; i < CLIPS; ++i)
      gl_ClipDistance[i] = p.w;
   gl_ClipDistance[CLIPS - 1] = dot(plane.xyz, vec3(p.xy, 1)) * p.w;
}
