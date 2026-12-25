/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Triangles of about `scale` of the view, each at its own place, depth and
 * colour. They depend only on the index (and the view), so that every pass
 * draws the same. */
#version 450
#extension GL_EXT_multiview : require
layout(push_constant) uniform PC { float scale; } pc;
layout(location = 0) flat out vec4 color;
invariant gl_Position;
uint h(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x; }
vec2 unorm2(uint x) { return vec2(float(x & 0xffffu), float(x >> 16)) / 65535.0; }
void main() {
   uint t = uint(gl_VertexIndex) / 3u + uint(gl_ViewIndex) * 1000003u;
   uint v = t * 8u + uint(gl_VertexIndex) % 3u;
   vec2 centre = unorm2(h(t * 8u + 4u)) * 2.0 - 1.0;
   vec2 corner = unorm2(h(v)) * 2.0 - 1.0;
   vec2 depth = unorm2(h(v ^ 0x5bd1e995u));
   gl_Position = vec4(centre + corner * pc.scale, 0.1 + 0.8 * depth.x, 1.0);
   color = vec4(unorm2(h(t * 8u + 5u)), unorm2(h(t * 8u + 6u)));
}
