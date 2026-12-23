/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 460
#extension GL_EXT_buffer_reference : require

layout(buffer_reference, std430) buffer Count {
   uint count;
};

layout(push_constant) uniform Push {
   Count vertices, fragments;
};

layout(location = 0) out vec4 colour;

void
main()
{
#ifdef STORE
   atomicAdd(fragments.count, 1);
#endif
   colour = vec4(0.2);
}
