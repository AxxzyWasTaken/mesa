#version 450
/* What the fragment stage reads: 0 nothing of the root, 1 six push constants,
 * 2 two that are far apart, one of which the vertex stage reads too, 3 any
 * push constant by index, 4 a dynamic uniform buffer and a push constant, 5 a
 * uniform buffer of set 1 and a push constant, 6 the same with a discard. */
layout(constant_id = 0) const int MODE = 0;

layout(push_constant) uniform P { uint w[32]; } pc;
layout(set = 0, binding = 1) uniform D { vec4 v[4]; } d;
layout(set = 1, binding = 0) uniform S { vec4 v[4]; } s;
layout(location = 0) flat in uvec4 i;
layout(location = 0) out vec4 c;

void main()
{
   uvec4 r = i;
   vec4 f = vec4(0);
   if (MODE == 1) {
      r += uvec4(pc.w[4], pc.w[5], pc.w[6], pc.w[7]);
      r.xy ^= uvec2(pc.w[8], pc.w[9]);
   } else if (MODE == 2) {
      r.x += pc.w[2];
      r.y += pc.w[30];
   } else if (MODE == 3) {
      r.x += pc.w[uint(gl_FragCoord.x) & 31u];
   } else if (MODE == 4) {
      f = d.v[2];
      r.x += pc.w[5];
   } else if (MODE == 5 || MODE == 6) {
      f = s.v[1];
      r.x += pc.w[6];
      if (MODE == 6 && r.x == 7u)
         discard;
   }
   c = f + vec4(r) / 4294967295.0;
}
