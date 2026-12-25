#version 460
#extension GL_GOOGLE_include_directive : require
#include "hk_vulkan_abs_clamp.glsl"

layout(location = 0) in float v;
layout(location = 0) out vec4 colour;

void
main()
{
   colour = vec4(clamped(v), v, 0.0, 1.0);
}
