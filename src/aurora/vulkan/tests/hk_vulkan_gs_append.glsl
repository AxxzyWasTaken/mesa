#version 460
/* Shaders for hk_vulkan_gs_append.c (issue #2567). Every triangle covers one
 * pixel. The geometry shader culls every third one and appends the indices of
 * the others to a list, with one atomic per subgroup. */
#ifdef VERT
layout(location = 0) flat out uint vertex;

void
main()
{
   const vec2 corner[3] = vec2[3](vec2(0.1, 0.1), vec2(1.3, 0.1), vec2(0.1, 1.3));
   const uint tri = gl_InstanceIndex * 931 + gl_VertexIndex / 3;
   const vec2 pos = vec2(tri % 64, tri / 64) + corner[gl_VertexIndex % 3];
   gl_Position = vec4(pos / 32.0 - 1.0, 0.0, 1.0);
   vertex = tri * 3 + gl_VertexIndex % 3;
}
#elif defined(GEOM)
#extension GL_EXT_shader_16bit_storage : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(triangles) in;
layout(triangle_strip, max_vertices = 3) out;

/* Where the period of the culled triangles comes from */
layout(constant_id = 0) const uint SOURCE = 0;

layout(push_constant) uniform Push { uint push_period; };
layout(set = 0, binding = 0, std430) buffer Counter { uint counter; };
layout(set = 0, binding = 1, std430) buffer List { uint16_t list[]; };
layout(set = 0, binding = 2, std140) uniform Ubo { uint ubo_period; };
layout(set = 0, binding = 3, std430) buffer Ssbo { uint ssbo_period; };
layout(set = 0, binding = 4) uniform usamplerBuffer texel_period;

layout(location = 0) flat in uint vertex[];
layout(location = 0) flat out uvec2 tri_slot;

void
main()
{
   uint period = 3;
   if (SOURCE == 1)
      period = push_period;
   else if (SOURCE == 2)
      period = ubo_period;
   else if (SOURCE == 3)
      period = ssbo_period;
   else if (SOURCE == 4)
      period = texelFetch(texel_period, 0).x;

   const uint tri = vertex[0] / 3;
   const bool visible = tri % period != 2;
   const uvec4 mask = subgroupBallot(visible);
   if (!visible)
      return;

   const uint last = subgroupBallotFindMSB(mask);
   uint base = 0;
   if (gl_SubgroupInvocationID == last)
      base = atomicAdd(counter, subgroupBallotBitCount(mask) * 3);
   base = subgroupShuffle(base, last) +
          subgroupBallotBitCount(mask & gl_SubgroupLtMask) * 3;

   for (uint i = 0; i < 3; ++i) {
      if (base + i < list.length())
         list[base + i] = uint16_t(vertex[i]);
   }

   for (uint i = 0; i < 3; ++i) {
      gl_Position = gl_in[i].gl_Position;
      /* Source 5: an output also depends on the append itself */
      tri_slot = uvec2(tri + 1, SOURCE == 5 ? base : 0);
      EmitVertex();
   }
}
#else
layout(location = 0) flat in uvec2 tri_slot;
layout(location = 0) out uvec2 color;

void
main()
{
   color = tri_slot;
}
#endif
