#version 450
layout(location = 0) out vec4 color0;
#ifdef THREE_TARGETS
layout(location = 1) out vec4 color1;
layout(location = 2) out vec4 color2;
#endif

void
main()
{
#ifdef DISCARD
   if ((int(gl_FragCoord.x) & 1) == 0)
      discard;
#endif
   color0 = vec4(1, 0.5, 0.25, 1);
#ifdef THREE_TARGETS
   color1 = vec4(0.5, 0.25, 1, 1);
   color2 = vec4(0.25, 1, 0.5, 1);
#endif
}
