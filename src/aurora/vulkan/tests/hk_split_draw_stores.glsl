#version 460
/* More shaders of test-hk-split-draw-stores-device.c, next to those of
 * hk_render_stores.glsl: a vertex or a fragment shader that reads the buffer,
 * and a fragment shader that stores to it and reads an input attachment. It
 * writes the depth too, so the driver can't read the attachment from the
 * tile. */
layout(set = 0, binding = 0, std430) buffer Data { uint data[]; };

#if defined(VERT)
void main()
{
   gl_Position = vec4(gl_VertexIndex == 1 ? 3 : -1,
                      gl_VertexIndex == 2 ? 3 : -1,
                      data[gl_VertexIndex] == 2 ? 0.5 : 0, 1);
}
#else
layout(location = 0) out uint color;
#ifdef READS
void main()
{
   color = data[uint(gl_FragCoord.y) * 256 + uint(gl_FragCoord.x)];
}
#else
layout(input_attachment_index = 0, set = 0, binding = 1) uniform usubpassInput cleared;
void main()
{
   data[uint(gl_FragCoord.y) * 256 + uint(gl_FragCoord.x)] = 2;
   color = subpassLoad(cleared).x + 1;
   gl_FragDepth = 0.5;
}
#endif
#endif
