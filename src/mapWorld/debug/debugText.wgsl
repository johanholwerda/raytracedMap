//a block of text over the screen, see DebugText.ts: a grid of characters, each a code of codes, drawn from a glyph
//atlas (ASCII 32 to 126, ATLAS_COLUMNS glyphs per row) pixel for pixel. A code is a character or a place in a number of
//values, which this formats: numbers made on the GPU are shown without reading them back.
//A code: bits 0-6 the character, 8-10 the color (getDebugColor), 11 a number. A number: 12-19 its index in values,
//20-23 the width of its field, 24-27 the place of this character in it (0 left), 28 1 decimal (the value in tenths)

struct VertexOutput {
	@builtin(position) position : vec4<f32>,
}

struct Uniforms {
	//the block in canvas pixels, its background included: left, top, width, height
	rect : vec4<f32>,
	canvasSize : vec2<f32>,
	//a character cell in pixels, in the atlas and on the screen
	glyphSize : vec2<f32>,
	//of the text in the block, in pixels
	padding : f32,
	columns : u32,
	rows : u32,
}

const ATLAS_COLUMNS = 16u;
const FLAG_NUMBER = 0x800u;
const FLAG_DECIMAL = 0x10000000u;
const SPACE = 32u;
const BACKGROUND = vec4(0., 0., 0., .6);

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var<storage, read> codes : array<u32>;
@group(0) @binding(2) var<storage, read> values : array<u32>;
//the glyphs, white on transparent: the coverage is in alpha
@group(0) @binding(3) var fontTexture : texture_2d<f32>;

//the 2 triangles of the rect
@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32) -> VertexOutput {
	var corners = array<vec2<f32>, 6>(vec2(0., 0.), vec2(1., 0.), vec2(0., 1.), vec2(0., 1.), vec2(1., 0.), vec2(1., 1.));
	let pixel = uniforms.rect.xy + corners[vertexIndex] * uniforms.rect.zw;
	var output : VertexOutput;
	output.position = vec4(pixel.x / uniforms.canvasSize.x * 2. - 1., 1. - pixel.y / uniforms.canvasSize.y * 2., 0., 1.);
	return output;
}

//the character at place (0: left) of the number of value, right aligned in width places. In tenths with 1 decimal, with
//at least 1 digit before the point. # in every place when it doesn't fit
fn getNumberChar(value : u32, width : u32, place : u32, decimal : bool) -> u32 {
	//the place from the right
	let k = width - 1u - place;
	if(decimal && k == 1u){
		return 46u;
	}
	//the digit, from the right, and how many there are room for
	var digit = k;
	if(decimal && k > 1u){
		digit = k - 1u;
	}
	let digits = width - select(0u, 1u, decimal);
	if(digits < 10u && value >= pow10(digits)){
		return 35u;
	}
	//the leading places
	let shown = select(1u, 2u, decimal);
	if(digit >= shown && value < pow10(digit)){
		return SPACE;
	}
	return 48u + (value / pow10(digit)) % 10u;
}

fn pow10(n : u32) -> u32 {
	var p = 1u;
	for(var i = 0u; i < n; i++){
		p *= 10u;
	}
	return p;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
	let p = input.position.xy - uniforms.rect.xy - uniforms.padding;
	let cell = vec2<i32>(floor(p / uniforms.glyphSize));
	if(any(cell < vec2(0)) || cell.x >= i32(uniforms.columns) || cell.y >= i32(uniforms.rows)){
		return BACKGROUND;
	}
	let code = codes[u32(cell.y) * uniforms.columns + u32(cell.x)];
	var character = code & 0x7Fu;
	if((code & FLAG_NUMBER) != 0u){
		let value = values[(code >> 12u) & 0xFFu];
		character = getNumberChar(value, (code >> 20u) & 0xFu, (code >> 24u) & 0xFu, (code & FLAG_DECIMAL) != 0u);
	}
	if(character <= SPACE || character > 126u){
		return BACKGROUND;
	}
	let glyph = character - SPACE;
	let origin = vec2<f32>(f32(glyph % ATLAS_COLUMNS), f32(glyph / ATLAS_COLUMNS)) * uniforms.glyphSize;
	let texel = vec2<u32>(origin + p - vec2<f32>(cell) * uniforms.glyphSize);
	let coverage = textureLoad(fontTexture, texel, 0).a;
	let color = getDebugColor((code >> 8u) & 7u);
	return mix(BACKGROUND, vec4(color, 1.), coverage);
}
