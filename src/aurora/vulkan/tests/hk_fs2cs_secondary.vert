#version 450
layout(location = 0) in vec2 position;
layout(push_constant) uniform Push { vec2 scale; };
void main()
{
   gl_Position = vec4(position * scale, 0.0, 1.0);
}
