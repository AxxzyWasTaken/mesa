#version 460
#ifdef VERT_LAYER
#extension GL_ARB_shader_viewport_layer_array : require
#endif
#ifdef VERT_MULTIVIEW
#extension GL_EXT_multiview : require
#endif

/* Stages for hk_vulkan_m5_empty_eot.c. Each layer/view draws a full-screen
 * triangle at a distinct depth (z0 or z1) and increments a per-layer SSBO
 * counter so passes that store no colour still have verifiable GPU output. */

#if defined(VERT_LAYER) || defined(VERT_MULTIVIEW)
layout(push_constant) uniform PC {
   float z0;
   float z1;
};
layout(location = 0) flat out uint out_layer;

void main()
{
   const vec2 pos[3] = vec2[](
      vec2(-1.0, -1.0),
      vec2(3.0, -1.0),
      vec2(-1.0, 3.0)
   );
#ifdef VERT_LAYER
   const uint layer = uint(gl_InstanceIndex);
   gl_Layer = gl_InstanceIndex;
#else
   const uint layer = uint(gl_ViewIndex);
#endif
   const float z = layer == 0u ? z0 : z1;
   gl_Position = vec4(pos[gl_VertexIndex], z, 1.0);
   out_layer = layer;
}
#endif

#ifdef FRAG
layout(location = 0) flat in uint in_layer;
layout(set = 0, binding = 0) buffer Counters {
   uint cnt[];
};
layout(location = 0) out vec4 c0;

void main()
{
   atomicAdd(cnt[in_layer], 1u);
   c0 = vec4(0.25, 0.5, 0.75, 1.0);
}
#endif
