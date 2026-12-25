#version 450
/* Two colours per instance, blended across the cell. */
layout(set = 0, binding = 0, std140) uniform Constants { vec4 c[8]; };
layout(location = 0) in vec2 uv;
layout(location = 1) flat in uint index;
layout(location = 0) out vec4 color;

void main()
{
   color = mix(c[index * 2u], c[index * 2u + 1u], uv.x);
}
