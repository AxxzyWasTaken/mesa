/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450
layout(location = 0) flat in vec4 color;
layout(location = 0) out vec4 o;
void main() { o = color; }
