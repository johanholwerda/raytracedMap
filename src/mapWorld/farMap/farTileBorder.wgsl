// A tile of the far map, the borders after the layers (see FarMap.bake): only into the third target, how much of the
// color of a country border goes over the texel there: 1 for the countries, stateOpacity for the states (over the land
// of the map style that is about the color of a state border). States first, countries over them. Like
// farTileAlbedo.wgsl. Not in the color of the tile: the composite puts them over it, and leaves them out where the
// tile is much coarser than the screen wants (an ancestor in place of a tile not baked yet), see farMapComposite.wgsl.

struct VertexInput {
  // x, y in the source tile, the layer (BORDER_COUNTRY or BORDER_STATE of farMapWorker.ts)
  @location(0) position : vec3<f32>,
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  @location(0) @interpolate(flat) layer : u32,
};

struct Uniforms {
  // the corner of the tile in the source tile, and the tile's size in the source tile's units
  transform : vec4<f32>,
  stateOpacity : f32,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  let uv = (input.position.xy - uniforms.transform.xy) / uniforms.transform.zw;
  output.position = vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., .5, 1.);
  output.layer = u32(input.position.z + .5);
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(2) vec4<f32> {
  return vec4<f32>(select(uniforms.stateOpacity, 1., input.layer == 0u), 0., 0., 0.);
}
