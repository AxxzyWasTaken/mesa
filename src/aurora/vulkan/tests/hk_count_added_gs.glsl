#version 460
/* The stages of test-hk-count-added-gs.c. meson.build compiles each with
 * defines of its own. */
#ifdef VERT
#extension GL_EXT_buffer_reference : require
layout(buffer_reference, std430) buffer Runs {
   uint of_draw[];
};
layout(push_constant) uniform Push {
   Runs runs;
};

#ifdef XFB
layout(xfb_buffer = 0, xfb_offset = 0, xfb_stride = 16, location = 0)
   out vec4 color;
#else
layout(location = 0) out vec4 color;
#endif

/* Vertices 0 to 5 are two triangles or three lines, in a column of its own for
 * each of the four draws. */
void main()
{
   atomicAdd(runs.of_draw[gl_DrawID], 1u);
   vec2 at = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
   gl_Position = vec4(-0.95 + 0.5 * gl_DrawID + 0.4 * at.x, -0.8 + 0.8 * at.y,
                      0.0, 1.0);
   color = vec4(at.x, 0.5 * at.y, 0.25 * (gl_DrawID + 1), 1.0);
}
#endif

#ifdef FRAG
#ifdef PER_VERTEX
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec4 color[];
#else
layout(location = 0) in vec4 color;
#endif
layout(location = 0) out vec4 result;

void main()
{
#ifdef PER_VERTEX
   result = (color[0] + color[1] + color[2]) / 3.0;
#else
   result = color;
#endif
}
#endif
