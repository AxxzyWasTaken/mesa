#version 450
/* -DPUSH: the fragment shader reads the push constants too. */
layout(location = 0) in vec3 color;
layout(location = 0) out vec4 result;
#ifdef PUSH
layout(push_constant) uniform Push { vec4 offset; } push;
#endif
void main()
{
   result = vec4(color, 1.0);
#ifdef PUSH
   result.xy += push.offset.xy;
#endif
}
