#version 460
#extension GL_EXT_samplerless_texture_functions : require
/* Shaders of test-hk-feedback-loop-clear-device.c: DRAW reads nothing, FRAG
 * samples an attachment of its own pass at its own pixel. */
#if defined(VERT)
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
}
#elif defined(DRAW)
layout(location = 0) out vec4 color;
void main()
{
   color = vec4(0.25);
}
#elif defined(FRAG)
#if defined(STENCIL) && defined(SAMPLES)
#define TEXTURE utexture2DMS
#elif defined(STENCIL)
#define TEXTURE utexture2D
#elif defined(SAMPLES)
#define TEXTURE texture2DMS
#else
#define TEXTURE texture2D
#endif
#ifdef SAMPLES
#define FETCH(t) texelFetch(t, ivec2(gl_FragCoord.xy), gl_SampleID)
#else
#define FETCH(t) texelFetch(t, ivec2(gl_FragCoord.xy), 0)
#endif
layout(set = 0, binding = 0) uniform TEXTURE attachment;
layout(location = 0) out vec4 color;
void main()
{
   color = vec4(FETCH(attachment).r);
}
#endif
