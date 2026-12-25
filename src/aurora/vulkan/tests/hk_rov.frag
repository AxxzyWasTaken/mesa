#version 450
#extension GL_ARB_fragment_shader_interlock : require
layout(pixel_interlock_ordered) in;
layout(set = 0, binding = 0, r32ui) uniform coherent uimage2D image;
void main()
{
   ivec2 p = ivec2(gl_FragCoord.xy);
   beginInvocationInterlockARB();
   imageStore(image, p, imageLoad(image, p) * 3u + 1u);
   endInvocationInterlockARB();
}
