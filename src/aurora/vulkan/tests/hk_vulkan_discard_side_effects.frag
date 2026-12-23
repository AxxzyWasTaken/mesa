/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 460
#extension GL_EXT_buffer_reference : require
#ifdef PRIMITIVE_OUTPUT
#extension GL_EXT_mesh_shader : require

layout(location = 0) perprimitiveEXT in float shade;
#endif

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
#if defined(PRIMITIVE_ID)
   colour = vec4(gl_PrimitiveID == 0 ? 0.2 : 1);
#elif defined(PRIMITIVE_OUTPUT)
   colour = vec4(shade);
#else
   colour = vec4(0.2);
#endif
}
