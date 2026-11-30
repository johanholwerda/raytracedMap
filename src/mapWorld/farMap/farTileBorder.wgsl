// A tile of the far map, the borders after the layers (see FarMap.bake): only into the map style (the second target,
// its rgb: the pipeline masks the albedo and the water flag), states first, countries over them. Like farTileAlbedo.wgsl.

struct VertexInput {
  // x, y in the source tile, the layer (BORDER_COUNTRY or BORDER_STATE of farMapWorker.ts)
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
  countryColor : vec3<f32>,
  stateColor : vec3<f32>,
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
fn fs_main(input : VertexOutput) -> FragmentOutput {
  var output : FragmentOutput;
  output.albedo = vec4<f32>(0.);
  output.map = vec4<f32>(select(uniforms.stateColor, uniforms.countryColor, input.layer == 0u), 0.);
  return output;
}
