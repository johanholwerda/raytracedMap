//the colors of the debug panels by index, see DebugColor of DebugText.ts: the text and the graphs that go with it
fn getDebugColor(index : u32) -> vec3<f32> {
	var colors = array<vec3<f32>, 8>(
		//Text
		vec3(.92, .92, .92),
		//Dim
		vec3(.55, .58, .62),
		//Green
		vec3(.25, .85, .35),
		//Orange
		vec3(1., .58, .15),
		//Yellow
		vec3(.95, .85, .25),
		//Blue
		vec3(.35, .6, 1.),
		//Red
		vec3(1., .3, .25),
		//Cyan
		vec3(.45, .85, .95),
	);
	return colors[min(index, 7u)];
}
