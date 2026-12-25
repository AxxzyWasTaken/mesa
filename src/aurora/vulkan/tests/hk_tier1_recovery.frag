#version 450
/* As hk_tier1_recovery.comp. */
layout(constant_id = 0) const uint seed = 1;
layout(location = 0) out vec4 result;
#define STEP(n) a = (a ^ (a >> 13)) * (b | n); b = (b + a.yzwx) ^ (b << (n & 7u)) ^ seed;
#define STEP4(n) STEP(n) STEP(n + 1u) STEP(n + 2u) STEP(n + 3u)
void main()
{
   uvec4 a = uvec4(gl_FragCoord), b = a.yxwz;
   STEP4(1u) STEP4(5u) STEP4(9u) STEP4(13u) STEP4(17u)
   result = vec4(a ^ b) / 4294967295.0;
}
