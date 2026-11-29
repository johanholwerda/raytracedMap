// A far tile's ground layers for its slot of GroundAtlas (r8uint, see GroundAtlas.ts), from above: the tile's rect in
// world xz fills the viewport (the slot's size), the layers are drawn bottom first and the last one wins, no depth.
// They are draped on the ground, the height doesn't matter from above.
// QUANTIZED: the low buildings of the tile's city mesh after the layers (see WorldBuildingResult.lowIndexStarts), their
// roofs: a wall is a line from above and has no texels.
// Out: uniforms.material, the palette index of the layer (or the buildings) + 1 (the target is cleared to 0, the ground
// without a layer).

struct VertexInput {
#ifdef QUANTIZED
  // unorm16: position * positionScale + positionOffset, see quantizeVertices in worldGeometryCore.ts
  @location(0) position : vec4<f32> /* unorm16 */,
#else
  // Unified map vertex: xyz position + .w (the normal of the ground, unused here).
  @location(0) position : vec4<f32>,
#endif
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
};

struct Uniforms {
  // the rect of the tile: minX, minZ, 1 / its width, 1 / its depth
  rect : vec4<f32>,
  material : u32,
  // QUANTIZED: the decoding of the vertices, see setMeshQuantization
  positionScale : vec4<f32>,
  positionOffset : vec4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
#ifdef QUANTIZED
  let position = input.position.xyz * uniforms.positionScale.xyz + uniforms.positionOffset.xyz;
#else
  let position = input.position.xyz;
#endif
  // minZ at the top of the slot (its first texel row): mapGBuffer.wgsl reads the rows from minZ on
  let uv = (position.xz - uniforms.rect.xy) * uniforms.rect.zw;
  output.position = vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., 0., 1.);
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<u32> {
  return vec4<u32>(uniforms.material, 0u, 0u, 0u);
}
