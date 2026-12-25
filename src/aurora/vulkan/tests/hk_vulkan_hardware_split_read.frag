#version 460
/* Every sample of the first color gets what the pass has in another one. */
layout(input_attachment_index = 0, set = 0,
       binding = 1) uniform subpassInputMS other;
layout(location = 0) out vec4 color;

void
main()
{
   color = subpassLoad(other, gl_SampleID);
}
