#version 460
#extension GL_EXT_fragment_shader_barycentric : require
layout(location = 0) pervertexEXT in vec4 color[];
layout(location = 0) out vec4 o;
void main()
{
   o = color[0] * gl_BaryCoordEXT.x + color[1] * gl_BaryCoordEXT.y + color[2] * gl_BaryCoordEXT.z;
}
