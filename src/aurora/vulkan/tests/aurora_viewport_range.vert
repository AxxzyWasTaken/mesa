#version 460
#ifdef INDEX
#extension GL_ARB_shader_viewport_layer_array : require
#endif

/* Corners as x, y and w, with x and y in pixels, and the viewport as x, y, width
 * and height. */
layout(push_constant) uniform Push
{
   vec4 corner[3];
   vec4 viewport;
   float point_size;
};

layout(location = 0) out vec2 at;

#ifdef XFB
layout(xfb_buffer = 0, xfb_stride = 16) out gl_PerVertex
{
   layout(xfb_offset = 0) vec4 gl_Position;
   float gl_PointSize;
};
#endif

#ifdef XFB_EMPTY
/* A feedback buffer, but nothing goes there. */
layout(xfb_buffer = 0, xfb_stride = 16) out gl_PerVertex
{
   vec4 gl_Position;
   float gl_PointSize;
};
#endif

void
main()
{
   vec4 c = corner[gl_VertexIndex % 3];
   vec2 ndc = (c.xy - viewport.xy) / viewport.zw * 2.0 - 1.0;

   gl_Position = vec4(ndc, 0.5 + c.x * 1e-6, 1.0) * c.z;
   gl_PointSize = point_size;
#ifdef INDEX
   gl_ViewportIndex = 2;
#endif
#ifdef CLIP
   gl_ClipDistance[0] = (c.x - 100.0) * c.z;
#endif
   at = c.xy;
}
