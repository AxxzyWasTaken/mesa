#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, std430) buffer Counter {
   uint invocations;
   uint outside;
   uint hits[];
};
layout(push_constant) uniform PC { uint64_t addr; } pc;
void main() {
   Counter c = Counter(pc.addr);
   atomicAdd(c.invocations, 1u);
   uvec2 p = uvec2(ivec2(gl_FragCoord.xy));
   if (any(greaterThanEqual(p, uvec2(64))))
      atomicAdd(c.outside, 1u);
   else
      atomicAdd(c.hits[p.y * 64u + p.x], 1u);
}
