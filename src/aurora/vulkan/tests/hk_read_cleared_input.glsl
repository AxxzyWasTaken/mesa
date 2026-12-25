#version 460
/* Shaders of test-hk-read-cleared-input-device.c and
 * test-hk-read-merged-input-device.c: a fragment shader that reads the second
 * input attachment. With DEPTH it also writes the depth, with STENCIL it reads
 * a stencil attachment, with BOTH it also writes the second color. DRAW reads
 * nothing and writes two colors. */
#if defined(VERT)
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1, 0, 1);
}
#elif defined(DRAW)
layout(location = 0) out vec4 colors[2];
void main()
{
   colors[0] = vec4(0.25);
   colors[1] = vec4(0.75);
}
#elif defined(FRAG)
#ifdef STENCIL
#define INPUT usubpassInput
#define INPUT_MS usubpassInputMS
#else
#define INPUT subpassInput
#define INPUT_MS subpassInputMS
#endif
#ifdef SAMPLES
layout(input_attachment_index = 1, set = 0, binding = 0) uniform INPUT_MS cleared;
#define LOAD subpassLoad(cleared, gl_SampleID)
#else
layout(input_attachment_index = 1, set = 0, binding = 0) uniform INPUT cleared;
#define LOAD subpassLoad(cleared)
#endif
layout(location = 0) out vec4 color;
#ifdef BOTH
layout(location = 1) out vec4 read_too;
#endif
void main()
{
   color = vec4(LOAD);
#ifdef BOTH
   read_too = 1 - color;
#endif
#ifdef DEPTH
   gl_FragDepth = 0.5;
#endif
}
#endif
