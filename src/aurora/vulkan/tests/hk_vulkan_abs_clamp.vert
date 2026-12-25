#version 460
#extension GL_GOOGLE_include_directive : require
#include "hk_vulkan_abs_clamp.glsl"

layout(set = 0, binding = 0, std430) readonly buffer In { float x[]; };
layout(location = 0) out float v;

void
main()
{
   float y = x[gl_VertexIndex];
   gl_Position = vec4(clamped(y), y, 0.0, 1.0);
   v = y;
}
