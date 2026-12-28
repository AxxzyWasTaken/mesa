#version 450
#extension GL_ARB_shader_draw_parameters : require
/* Four vertices per 16x16 cell of a 64x64 target, one cell further for each
 * instance. The index of the instance goes to the fragment shader the way
 * D3D11 translators pass SV_InstanceID. */
layout(location = 0) out vec2 uv;
layout(location = 1) flat out uint index;

void main()
{
   const uint id = uint(gl_InstanceIndex) - uint(gl_BaseInstanceARB);
   const uint cell = uint(gl_VertexIndex) / 4u + id;
   uv = vec2(uvec2(gl_VertexIndex & 1, (gl_VertexIndex >> 1) & 1));
   index = id;
   gl_Position = vec4((vec2(cell % 4u, cell / 4u) + uv) * 0.5 - 1.0, 0.0, 1.0);
}
