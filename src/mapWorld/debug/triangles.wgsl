// DrawMode.Triangles: every triangle of the map in a color of its own, from the hash of its index in its draw
// (@builtin(primitive_index), the device feature primitive-index). Neighbours in a draw get unrelated colors; two draws
// (the tiles of a layer, see TerrainLayerBuffer.drawVisible) can repeat a color somewhere else. Without the feature the
// color is of the first vertex of the triangle (flat), which the triangles around that vertex can share.
// Vertices as in overdraw.wgsl: xyz, or the quantized ones of the buildings (QUANTIZED).
#ifdef HAS_PRIMITIVE_INDEX
enable primitive_index;
#endif

struct VertexInput {
#ifdef QUANTIZED
  // the building meshes, see shading.wgsl: the comment gives the vertex format
  @location(0) position : vec4<f32> /* unorm16 */,
#else
  @location(0) position : vec4<f32>,
#endif
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  @location(0) @interpolate(flat) vertex : u32,
};

struct Uniforms {
  viewProjection : mat4x4<f32>,
  // QUANTIZED: the decoding of the vertices
  positionScale : vec4<f32>,
  positionOffset : vec4<f32>,
  // not read: MapGeometry.drawBuildings sets it on every material it draws with, a missing one warns on every frame
  selectedID : f32,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;

@vertex
fn vs_main(input : VertexInput, @builtin(vertex_index) vertex : u32) -> VertexOutput {
  var output : VertexOutput;
#ifdef QUANTIZED
  let world = input.position.xyz * uniforms.positionScale.xyz + uniforms.positionOffset.xyz;
#else
  let world = input.position.xyz;
#endif
  output.position = uniforms.viewProjection * vec4<f32>(world, 1.0);
  output.vertex = vertex;
  return output;
}

// a color of a number: 3 bytes of a hash, not too dark
fn triangleColor(id : u32) -> vec4<f32> {
  var h = id * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  h = (h >> 22u) ^ h;
  let rgb = vec3<f32>(vec3<u32>(h, h >> 8u, h >> 16u) & vec3(255u)) / 255.;
  return vec4<f32>(rgb * .8 + .2, 1.);
}

#ifdef HAS_PRIMITIVE_INDEX
@fragment
fn fs_main(input : VertexOutput, @builtin(primitive_index) triangle : u32) -> @location(0) vec4<f32> {
  return triangleColor(triangle);
}
#else
@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  return triangleColor(input.vertex);
}
#endif
