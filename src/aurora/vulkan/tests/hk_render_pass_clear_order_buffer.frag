#version 450

/* As hk_render_pass_clear_order.frag, but it needs a buffer, not an image. */
layout(set = 0, binding = 1) readonly buffer Coverage
{
   uint coverage[];
};
void main()
{
   const ivec2 pixel = ivec2(gl_FragCoord.xy);
   if (coverage[pixel.y * 256 + pixel.x] == 0u)
      discard;
}
