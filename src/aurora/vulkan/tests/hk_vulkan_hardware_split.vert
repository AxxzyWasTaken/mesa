#version 460
#extension GL_ARB_shader_viewport_layer_array : require
#extension GL_GOOGLE_include_directive : require
#include "hk_vulkan_hardware_split.glsl"

/* Every vertex carries 16 values. So the geometry fills the heap sooner. */
layout(location = 0) flat out uint layer;
layout(location = 1) out vec4 v[4];

void
main()
{
   const uint triangle = gl_VertexIndex / 3, corner = gl_VertexIndex % 3;
   const uint id = gl_InstanceIndex * p.triangles * 3 + gl_VertexIndex;
   const uint half_width = p.size.x / 2;
   const vec2 small = vec2(corner == 1 ? 3.9 : 0.0, corner == 2 ? 3.9 : 0.0);

   vec2 at;
   if (p.shape == TRIANGLES) {
      /* In 4x4 pixels each, over the left half again and again. */
      const uint across = half_width / 4;
      const uint cell = triangle % (across * (p.size.y / 4));
      at = 4.0 * vec2(cell % across, cell / across) + small;
   } else if (p.shape == SPECKS) {
      /* In the corner of every 16x16 pixels of the right half's third band. */
      const uint across = half_width / 16;
      at = vec2(half_width, p.size.y / 2) +
           16.0 * vec2(triangle % across, triangle / across) + small;
   } else {
      const uint k = uint[](0, 1, 2, 2, 1, 3)[gl_VertexIndex];
      at = mix(vec2(p.from), vec2(p.to), vec2(k & 1, k >> 1));
   }

   layer = gl_InstanceIndex;
   gl_Layer = int(layer);
   gl_Position = vec4(at / vec2(p.size) * 2.0 - 1.0, p.depth, 1.0);
   for (uint i = 0; i < 4; ++i) {
      const uvec4 n = uvec4(0, 1, 2, 3) + 4 * i + id * 31u;
      v[i] = uintBitsToFloat(0x3f800000u | (n * 0x9e3779b1u >> 9));
   }

   /* If a fragment of this pass has run already, the hardware has started to
    * render before it had read all of the pass's geometry. */
   const uint ran = p.look != 0 ? atomicAdd(seen.ran, 0u) : 0;
   if (ran != 0)
      atomicOr(seen.parts, 1u << ran);
}
