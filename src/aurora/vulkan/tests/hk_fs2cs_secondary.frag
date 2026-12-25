#version 450
layout(set = 0, binding = 0) uniform usampler2D image;
layout(push_constant) uniform Push { layout(offset = 8) uint add; };
layout(location = 0) out uint color;
void main()
{
   color = texelFetch(image, ivec2(gl_FragCoord.xy), 0).x + add;
}
