/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450

#if defined(VERT_LAYER)
#extension GL_ARB_shader_viewport_layer_array : require
layout(location = 0) flat out int v_layer;
void main() {
   const vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
   gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
   gl_Layer = gl_InstanceIndex;
   v_layer = gl_InstanceIndex;
}
#elif defined(VERT_MULTIVIEW)
#extension GL_EXT_multiview : require
layout(location = 0) flat out int v_layer;
void main() {
   const vec2 p[3] = vec2[](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
   gl_Position = vec4(p[gl_VertexIndex], 0.0, 1.0);
   v_layer = gl_ViewIndex;
}
#elif defined(FRAG)
layout(location = 0) flat in int v_layer;
layout(location = 0) out vec4 o0;
layout(location = 1) out vec4 o1;
void main() {
   if (v_layer == 0) {
      o0 = vec4(0.25, 0.50, 0.75, 1.0);
      o1 = vec4(0.50, 0.75, 0.25, 1.0);
   } else {
      o0 = vec4(0.75, 0.25, 0.50, 1.0);
      o1 = vec4(0.25, 0.75, 0.50, 1.0);
   }
}
#endif
