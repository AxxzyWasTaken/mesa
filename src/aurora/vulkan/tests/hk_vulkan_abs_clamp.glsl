/* NClamp is not in GLSL: clamp() is FClamp, whose result is undefined for NaN. */
#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(set = "GLSL.std.450", id = 81)
float nclamp(float v, float lo, float hi);

layout(constant_id = 0) const uint FORM = 0;

float
clamped(float v)
{
   if (FORM == 0u)
      return clamp(abs(v), 0.0, 1.0);
   if (FORM == 1u)
      return nclamp(abs(v), 0.0, 1.0);
   if (FORM == 2u)
      return nclamp(-abs(v), 0.0, 1.0);
   return nclamp(1.0 - abs(v), 0.0, 1.0);
}
