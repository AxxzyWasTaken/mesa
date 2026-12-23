/* What the shaders that draw share (hk_vulkan_hardware_split.c). */

#define RECTANGLE 0
#define TRIANGLES 1
#define SPECKS    2

layout(push_constant) uniform Push {
   uvec2 size;
   uvec2 from, to; /* of the rectangle, in pixels */
   uint shape;
   uint look;      /* look for fragments that have run already */
   uint triangles; /* in each layer */
   uint part;
   float zero;
   float scale;
   float depth;
} p;

layout(set = 0, binding = 0, std430) buffer Seen {
   uint ran;   /* the last part of which a fragment has run */
   uint parts; /* one bit for each value of it that a vertex found */
} seen;
