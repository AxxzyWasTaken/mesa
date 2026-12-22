/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#version 450

#ifdef CLIPS
in float gl_ClipDistance[CLIPS];
#endif
layout(location = 0) out float color;

void main()
{
#ifdef CLIPS
   color = gl_ClipDistance[CLIPS - 1];
#else
   color = 1;
#endif
}
