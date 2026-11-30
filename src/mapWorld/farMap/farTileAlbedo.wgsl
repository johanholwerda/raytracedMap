// A tile of the far map, first pass (see FarMap.bake): the layers of its vector tile, bottom first in the order of the
// triangles (the last one drawn wins, no depth), into a target of twice its texels across (the shade pass averages 2 x 2).
// The vertices are in the units of the source tile (0 to 1, y down), which can be an ancestor of the tile: transform
// takes them to the tile. Out: the albedo of the layer (its palette entry, as the gBuffer has it) with 1 in alpha (the
// target is cleared to 0: no vector tile, the ground), and in the second target the color of the layer in the map style
// (mapColors), with 1 in alpha for the water (lit with the normal up). The third target, the borders, it leaves alone
// (FarMap masks it).

struct VertexInput {
  // x, y in the source tile, the layer (ROOF_LAYER for the roofs)
  @location(0) position : vec3<f32>,
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  @location(0) @interpolate(flat) layer : u32,
};

struct FragmentOutput {
  @location(0) albedo : vec4<f32>,
  @location(1) map : vec4<f32>,
};

struct Uniforms {
  // the corner of the tile in the source tile, and the tile's size in the source tile's units
  transform : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
// the albedo of each material (MapGBuffer.paletteBuffer)
@group(0) @binding(1) var<storage, read> materialPalette : array<vec4<f32>>;
// per layer: its palette index (low 16 bits), 1 << 16 for the water, 1 << 17 when it is drawn
@group(0) @binding(2) var<storage, read> layerInfo : array<u32>;
// per layer its color in the map style, as it goes on the screen
@group(0) @binding(3) var<storage, read> mapColors : array<vec4<f32>>;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  let layer = u32(input.position.z + .5);
  let uv = (input.position.xy - uniforms.transform.xy) / uniforms.transform.zw;
  // a layer that is off: out of the view, clipped
  let on = (layerInfo[layer] & (1u << 17u)) != 0u;
  output.position = select(vec4<f32>(2., 2., 2., 1.), vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., .5, 1.), on);
  output.layer = layer;
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> FragmentOutput {
  let info = layerInfo[input.layer];
  var output : FragmentOutput;
  output.albedo = vec4<f32>(materialPalette[info & 0xffffu].rgb, 1.);
  output.map = vec4<f32>(mapColors[input.layer].rgb, select(0., 1., (info & (1u << 16u)) != 0u));
  return output;
}
