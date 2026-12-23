#version 460
layout(location = 0) in vec2 at;
layout(location = 0) out vec4 color;

void
main()
{
   color = vec4(at, gl_FragCoord.z, 1.0);
}
