#version 450

/* An alpha tested depth prepass: no color output, but it needs the image. */
layout(set = 0, binding = 0) uniform usampler2D image;
void main()
{
   if (texelFetch(image, ivec2(gl_FragCoord.xy), 0).x == 0u)
      discard;
}
