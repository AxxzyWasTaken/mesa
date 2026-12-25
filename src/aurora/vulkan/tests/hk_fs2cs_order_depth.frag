#version 450
layout(location = 0) out uint color;
void main()
{
   color = floatBitsToUint(gl_FragCoord.z);
}
