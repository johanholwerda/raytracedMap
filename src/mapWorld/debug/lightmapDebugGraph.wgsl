//the graphs of the debug panel of the virtual lightmap, see LightmapDebugPanel.ts: a bar per frame for the frames of
//history (see lightmapDebugRecord.wgsl), the newest on the right.
//GRAPH 0, the rays: from 0 at the bottom to raysMax at the top (clamped there). Green: the rays the lightmap asked for,
//dark green: the part of them it traced (the rest fell over the cap). Red: the cap of the rays per frame
//(traceSamplesMax), when it is below raysMax.
//GRAPH 1, the cells of the screen, stacked to the top as the text lists them: traced, capped (won their bid, over the
//cap), lost their bid, resolved, no room, sky. Empty where the lightmap didn't update or the cells weren't counted

struct VertexOutput {
	@builtin(position) position : vec4<f32>,
}

struct Uniforms {
	//the graph in canvas pixels: left, top, width, height, y down
	rect : vec4<f32>,
	canvasSize : vec2<f32>,
	//the slot of the newest bar in history
	head : u32,
	//0: the rays, 1: the cells
	graph : u32,
	//the rays at the top of the graph
	raysMax : f32,
	//the cap of the rays, 0: no line
	raysLimit : f32,
	//of the line, in pixels
	lineWidth : f32,
}

//as lightmapDebugRecord.wgsl
const STRIDE = 10u;
const F_RAYS = 0u;
const F_TRACED_RAYS = 1u;
const F_SKY = 2u;
const F_NO_ROOM = 3u;
const F_RESOLVED = 4u;
const F_BID = 5u;
const F_WON = 6u;
const F_TRACED = 7u;
const F_FLAGS = 9u;
const FLAG_COUNTED = 2u;

const BACKGROUND = vec4(0., 0., 0., .55);

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var<storage, read> history : array<u32>;

//the 2 triangles of the rect
@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32) -> VertexOutput {
	var corners = array<vec2<f32>, 6>(vec2(0., 0.), vec2(1., 0.), vec2(0., 1.), vec2(0., 1.), vec2(1., 0.), vec2(1., 1.));
	let pixel = uniforms.rect.xy + corners[vertexIndex] * uniforms.rect.zw;
	var output : VertexOutput;
	output.position = vec4(pixel.x / uniforms.canvasSize.x * 2. - 1., 1. - pixel.y / uniforms.canvasSize.y * 2., 0., 1.);
	return output;
}

fn getRays(base : u32, p : vec2<f32>) -> vec4<f32> {
	//the rays at this pixel, from the bottom
	let pixelRays = (uniforms.rect.w - p.y) / uniforms.rect.w * uniforms.raysMax;
	let pixelSize = uniforms.raysMax / uniforms.rect.w;
	if(uniforms.raysLimit > 0. && abs(pixelRays - uniforms.raysLimit) < uniforms.lineWidth * .5 * pixelSize){
		return vec4(1., .15, .1, 1.);
	}
	if(pixelRays < f32(history[base + F_TRACED_RAYS])){
		return vec4(.05, .4, .12, 1.);
	}
	if(pixelRays < f32(history[base + F_RAYS])){
		return vec4(.2, .9, .3, 1.);
	}
	return BACKGROUND;
}

fn getCells(base : u32, p : vec2<f32>) -> vec4<f32> {
	if((history[base + F_FLAGS] & FLAG_COUNTED) == 0u){
		return BACKGROUND;
	}
	let sky = f32(history[base + F_SKY]);
	let noRoom = f32(history[base + F_NO_ROOM]);
	let resolved = f32(history[base + F_RESOLVED]);
	let bid = f32(history[base + F_BID]);
	let won = min(f32(history[base + F_WON]), bid);
	let traced = min(f32(history[base + F_TRACED]), won);
	let total = max(sky + noRoom + resolved + bid, 1.);
	//the cells below this pixel
	let below = (uniforms.rect.w - p.y) / uniforms.rect.w * total;
	//the tops of the stack, from the bottom, and their colors (DebugColor of DebugText.ts)
	var tops = array<f32, 5>(traced, won, bid, bid + resolved, bid + resolved + noRoom);
	var colors = array<u32, 5>(2u, 3u, 4u, 5u, 6u);
	for(var i = 0u; i < 5u; i++){
		if(below < tops[i]){
			return vec4(getDebugColor(colors[i]) * .8, 1.);
		}
	}
	//the sky
	return vec4(getDebugColor(1u) * .35, 1.);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
	let frameCount = arrayLength(&history) / STRIDE;
	let p = input.position.xy - uniforms.rect.xy;
	let column = min(u32(p.x / uniforms.rect.z * f32(frameCount)), frameCount - 1u);
	//the last column is the newest
	let base = ((uniforms.head + 1u + column) % frameCount) * STRIDE;
	if(uniforms.graph == 0u){
		return getRays(base, p);
	}
	return getCells(base, p);
}
