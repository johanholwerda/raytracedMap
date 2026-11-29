// A far tile's ground layers into its slot of GroundAtlas (r8uint, see GroundAtlas.ts), from above: the tile's rect in
// world xz fills the viewport (the slot), the layers are drawn bottom first and the last one wins, no depth. They are
// draped on the ground, the height doesn't matter from above.
// Out: uniforms.material, the palette index of the layer + 1. CLEAR: a triangle over the whole viewport that writes it
// (0, the ground without a layer) before the layers.

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
};

struct Uniforms {
  // the rect of the tile: minX, minZ, 1 / its width, 1 / its depth
  rect : vec4<f32>,
  material : u32,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;

#ifdef CLEAR
@vertex
fn vs_main(@builtin(vertex_index) vertexIndex : u32) -> VertexOutput {
  var output : VertexOutput;
  let corner = vec2<f32>(f32((vertexIndex << 1u) & 2u), f32(vertexIndex & 2u));
  output.position = vec4<f32>(corner * 2. - 1., 0., 1.);
  return output;
}
#else
// Unified map vertex: xyz position + .w (the normal of the ground, unused here).
struct VertexInput {
  @location(0) position : vec4<f32>,
};

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  // minZ at the top of the slot (its first texel row): mapGBuffer.wgsl reads the rows from minZ on
  let uv = (input.position.xz - uniforms.rect.xy) * uniforms.rect.zw;
  output.position = vec4<f32>(uv.x * 2. - 1., 1. - uv.y * 2., 0., 1.);
  return output;
}
#endif

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<u32> {
  return vec4<u32>(uniforms.material, 0u, 0u, 0u);
}
