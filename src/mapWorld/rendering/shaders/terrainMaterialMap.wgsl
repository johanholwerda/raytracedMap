// The material of the ground top down, for TerrainSunMap.ts (its materialMap): the ground and its layers drawn from
// above with a material each (MapGeometry.drawMaterialMap), the highest wins the depth test. The terrain in the water
// reflections is shaded from it (waterTerrainHorizon.wgsl).
// Out, r32uint: uniforms.material, 0 where no ground is (the clear color)
// GROUND_ATLAS: the ground of a tile whose layers are flat, with their materials from the groundAtlas (GroundAtlas.ts):
// per draw its rect and slot, like mapGBuffer.wgsl

// Unified map vertex: xyz position + `.w` building id (unused here).
struct VertexInput {
  @location(0) position : vec4<f32>,
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
#ifdef GROUND_ATLAS
  @location(0) world : vec2<f32>,
#endif
};

struct Uniforms {
  viewProjection : mat4x4<f32>,
  // the palette index of the layer + 1, and TERRAIN_MATERIAL_SNOW where the snow lies on it. GROUND_ATLAS: of the ground
  material : u32,
#ifdef GROUND_ATLAS
  atlasTileMin : vec2<f32>,
  atlasTileScale : vec2<f32>,
  atlasSlot : vec2<f32>,
  atlasSlotSize : f32,
  // a bit per palette index: the snow lies on that layer
  snowyMaterials : u32,
#endif
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;

#ifdef GROUND_ATLAS
// the palette index + 1 of the top layer, 0: none
@group(0) @binding(1) var groundAtlas : texture_2d<u32>;

// TERRAIN_MATERIAL_SNOW of waterTerrainHorizon.wgsl
const SNOW_FLAG = 256u;
#endif

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = uniforms.viewProjection * vec4<f32>(input.position.xyz, 1.0);
#ifdef GROUND_ATLAS
  output.world = input.position.xz;
#endif
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<u32> {
#ifdef GROUND_ATLAS
  let uv = clamp((input.world - uniforms.atlasTileMin) * uniforms.atlasTileScale, vec2(0.), vec2(1.));
  let size = u32(uniforms.atlasSlotSize);
  let texel = vec2<u32>(uniforms.atlasSlot) + min(vec2<u32>(uv * uniforms.atlasSlotSize), vec2(size - 1u));
  let baked = textureLoad(groundAtlas, texel, 0).x;
  if (baked != 0u) {
    let snowy = ((uniforms.snowyMaterials >> (baked - 1u)) & 1u) != 0u;
    return vec4<u32>(baked + select(0u, SNOW_FLAG, snowy), 0u, 0u, 0u);
  }
#endif
  return vec4<u32>(uniforms.material, 0u, 0u, 0u);
}
