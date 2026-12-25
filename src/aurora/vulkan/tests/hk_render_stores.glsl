#version 460
/* Shaders of test-hk-render-stores-device.c: a render that may store to a
 * buffer from either stage, and a dispatch that stores to it.
 * test-hk-resumed-pass-barrier-device.c also reads it in a fragment shader. */
#if defined(WRITES) || defined(READS)
layout(set = 0, binding = 0, std430) buffer Data { uint data[]; };
#endif

#if defined(VERT)
void main()
{
#ifdef WRITES
   data[gl_VertexIndex] = 1;
#endif
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
}
#elif defined(FRAG)
layout(location = 0) out uint color;
void main()
{
#ifdef WRITES
   data[uint(gl_FragCoord.y) * 256 + uint(gl_FragCoord.x)] = 2;
#endif
#ifdef READS
   color = data[uint(gl_FragCoord.y) * 256 + uint(gl_FragCoord.x)];
#else
   color = 3;
#endif
}
#else
layout(local_size_x = 64) in;
void main()
{
   data[gl_GlobalInvocationID.x] = 4;
}
#endif
