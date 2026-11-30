// The layerAtlas drawMode: the ground atlas (see GroundAtlas.ts) instead of the scene, as a square with black borders
// next to it, like the virtual lightmap view. A texel in the albedo of its material (palette index + 1, 0: the ground
// without a layer), a free slot dark red, a line around each slot.

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
}

struct Uniforms {
  // of the screen, in pixels
  resolution : vec2<f32>,
  // the texels of the atlas across
  atlasSize : f32,
  // the palette index of the ground, for a texel of 0
  groundIndex : f32,
  // the slots in slots
  slotCount : f32,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var groundAtlas : texture_2d<u32>;
// the albedo of each material (MapGBuffer.paletteBuffer)
@group(0) @binding(2) var<storage, read> materialPalette : array<vec4<f32>>;
// per slot its corner and size in texels, and 1 when a tile is in it (LayerAtlasView.draw)
@group(0) @binding(3) var<storage, read> slots : array<vec4<f32>>;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let side = min(uniforms.resolution.x, uniforms.resolution.y);
  let p = (input.position.xy - (uniforms.resolution - side) * .5) / side;
  if (any(p < vec2(0.)) || any(p >= vec2(1.))) {
    return vec4(0., 0., 0., 1.);
  }
  let texel = p * uniforms.atlasSize;
  // a line of about a pixel around each slot
  let line = uniforms.atlasSize / side;
  for (var i = 0u; i < u32(uniforms.slotCount); i++) {
    let s = slots[i];
    let local = texel - s.xy;
    if (any(local < vec2(0.)) || any(local >= vec2(s.z))) {
      continue;
    }
    if (any(local < vec2(line)) || any(local >= vec2(s.z - line))) {
      return vec4(.7, .7, .7, 1.);
    }
    if (s.w == 0.) {
      return vec4(.5, 0., 0., 1.);
    }
    break;
  }
  let baked = textureLoad(groundAtlas, vec2<u32>(texel), 0).x;
  let index = select(u32(uniforms.groundIndex), baked - 1u, baked != 0u);
  return vec4(materialPalette[index].rgb, 1.);
}
