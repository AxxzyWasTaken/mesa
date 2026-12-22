#version 460
#extension GL_EXT_samplerless_texture_functions : require
/* A discard in an if, ahead of a derivative and of enough work for the
 * compiler to test right behind the discard and move the rest to a second if. */
layout(constant_id = 0) const uint DISCARD = 0;
layout(set = 0, binding = 0) readonly buffer Words { uint zero, start, result; };
layout(set = 0, binding = 2) uniform utextureBuffer texels;
layout(location = 0) out uint color;

#define MIX x = (x ^ (x >> 7)) * 1664525u + 1013904223u;
#define MIX8 MIX MIX MIX MIX MIX MIX MIX MIX

void main()
{
   uint x = 1u;
   if (DISCARD != 0 && gl_FragCoord.x < 4.0) {
      x = texelFetch(texels, int(zero)).x;
      if (x == zero)
         discard;
      x = uint(dFdx(gl_FragCoord.x * float(x)));
      MIX8 MIX8 MIX8 MIX8
      x ^= texelFetch(texels, int(zero) + 1).x;
   }
   color = x;
}
