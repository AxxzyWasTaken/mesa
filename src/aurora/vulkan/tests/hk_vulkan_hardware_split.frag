#version 460
#extension GL_GOOGLE_include_directive : require
#include "hk_vulkan_hardware_split.glsl"

/* Whether the fragments tell the vertices that they have run. */
layout(constant_id = 0) const bool TELL = false;

layout(location = 0) flat in uint layer;
layout(location = 1) in vec4 v[4];
layout(location = 0) out vec4 color[3];

void
main()
{
   if (TELL)
      atomicMax(seen.ran, p.part);

   /* p.zero is 0, but the compiler doesn't know that. */
   const vec4 more =
      p.zero * (v[0] + v[1] + v[2] + v[3]) + 16.0 * float(layer);
   for (uint i = 0; i < 3; ++i)
      color[i] = (vec4(11, 12, 13, 14) + 10.0 * float(i) + more) / p.scale;
}
