#version 450
/* What the vertex stage reads: 0 push constants and a dynamic uniform buffer,
 * 1 the same and the instance index, 2 neither, 3 push constants only. */
layout(constant_id = 0) const int MODE = 0;

layout(push_constant) uniform P { uint w[32]; } pc;
layout(set = 0, binding = 0) uniform U { vec4 v[4]; } u;
layout(location = 0) in vec4 pos;
layout(location = 0) flat out uvec4 o;

void main()
{
   vec4 p = pos;
   uvec4 r = uvec4(0);
   if (MODE < 2)
      p += u.v[1];
   if (MODE != 2)
      r = uvec4(pc.w[0], pc.w[1], pc.w[2], pc.w[3]);
   if (MODE == 1)
      r.x += uint(gl_InstanceIndex);
   gl_Position = p;
   o = r;
}
