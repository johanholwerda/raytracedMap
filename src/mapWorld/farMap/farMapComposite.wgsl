// The far map on the screen (see FarMap.draw): the ray of the pixel hits the plane of the map (the height of the pivot),
// the hit is a point of the tile pyramid at 2 levels (the coarse one and the next finer one, mixed by levelBlend), each
// looked up in a grid of the tiles around the view (FarMap.updateGrids) that gives the slot of the atlas the tile, or an
// ancestor of it, is baked in. Everything relative to the pivot: the tile coordinates of the whole world don't fit the
// precision of an f32 at the levels of the band (2^16 tiles of 256 texels).
// The distance fog of the 3D map over it (getFog of deferredShading.wgsl, without the end at viewDistanceMax), times
// fogStrength: all of it in the band, where the 2 maps have to match, none from twice the band's end on.
// Out: the color with alpha fade, blended over the 3D map in the band.
// Needs toneMap.wgsl and skyAtmosphere.wgsl (getSkyFogColor), with the uniforms and skyBuffer they read.

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
}

struct Uniforms {
  resolution : vec2<f32>,
  // the camera: its axes in the world, the tangent of half its vertical field of view, its aspect
  cameraRight : vec3<f32>,
  cameraUp : vec3<f32>,
  cameraForward : vec3<f32>,
  tanHalfFov : f32,
  aspect : f32,
  // the eye relative to the pivot (world units): the plane is at y 0
  eye : vec3<f32>,
  // per level: the pivot in tile units from the corner of its grid, the tile units per world unit, the grid's size in
  // tiles, and where its cells start in cells
  pivot0 : vec2<f32>,
  pivot1 : vec2<f32>,
  tileScale0 : f32,
  tileScale1 : f32,
  grid0 : vec2<f32>,
  grid1 : vec2<f32>,
  gridOffset1 : f32,
  // the weight of the finer level
  levelBlend : f32,
  fade : f32,
  // the slots of the atlas per row, and the atlas size in texels
  slotsPerRow : f32,
  atlasSize : vec2<f32>,
  // where the map has no tile (past the poles, not loaded yet)
  background : vec3<f32>,
  // 1: the edges of the tiles drawn, red on the coarse level, green on the fine one
  debugTiles : f32,
  // the fog per world unit of horizontal distance from the camera (the distanceFog param), and the part of it drawn
  distanceFog : f32,
  fogStrength : f32,
  lightDirection : vec3<f32>,
  sunLight : vec3<f32>,
  skySH0 : vec3<f32>,
  skySH1 : vec3<f32>,
  skySH2 : vec3<f32>,
  skySH3 : vec3<f32>,
  skySH4 : vec3<f32>,
  skySH5 : vec3<f32>,
  skySH6 : vec3<f32>,
  skySH7 : vec3<f32>,
  skySH8 : vec3<f32>,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var atlas : texture_2d<f32>;
@group(0) @binding(2) var atlasSampler : sampler;
// per cell: slot (12 bits), the levels up to the ancestor it is of (4), and the cell's place in that ancestor in tiles
// (8 + 8). NO_TILE: none
@group(0) @binding(3) var<storage, read> cells : array<u32>;
@group(0) @binding(4) var<storage, read> skyBuffer : array<vec4<f32>>;

const TILE_TEXELS = 256.;
const NO_TILE = 0xffffffffu;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  return output;
}

// the color of the level at the point t (tile units from the corner of its grid), alpha 0 where it has no tile
fn sampleLevel(t : vec2<f32>, grid : vec2<f32>, offset : u32) -> vec4<f32> {
  let cell = floor(t);
  if (any(cell < vec2(0.)) || any(cell >= grid)) {
    return vec4(0.);
  }
  let entry = cells[offset + u32(cell.y) * u32(grid.x) + u32(cell.x)];
  if (entry == NO_TILE) {
    return vec4(0.);
  }
  let slot = entry & 0xfffu;
  let up = (entry >> 12u) & 0xfu;
  let place = vec2<f32>(f32((entry >> 16u) & 0xffu), f32(entry >> 24u));
  let local = (place + (t - cell)) / f32(1u << up);
  let corner = vec2<f32>(f32(slot % u32(uniforms.slotsPerRow)), f32(slot / u32(uniforms.slotsPerRow))) * TILE_TEXELS;
  // inside the slot: the filter doesn't reach into the next one
  let texel = corner + clamp(local * TILE_TEXELS, vec2(.5), vec2(TILE_TEXELS - .5));
  var c = textureSampleLevel(atlas, atlasSampler, texel / uniforms.atlasSize, 0.).rgb;
  if (uniforms.debugTiles > 0.) {
    let edge = min(min(local.x, local.y), min(1. - local.x, 1. - local.y)) * TILE_TEXELS * f32(1u << up);
    c = select(c, mix(c, select(vec3(1., 0., 0.), vec3(0., 1., 0.), offset > 0u), .7), edge < 2.);
  }
  return vec4(c, 1.);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let ndc = vec2(input.position.x / uniforms.resolution.x * 2. - 1., 1. - input.position.y / uniforms.resolution.y * 2.);
  let rd = normalize(uniforms.cameraForward + uniforms.cameraRight * (ndc.x * uniforms.tanHalfFov * uniforms.aspect) +
    uniforms.cameraUp * (ndc.y * uniforms.tanHalfFov));
  var color = uniforms.background;
  if (rd.y < -1e-4) {
    let hit = uniforms.eye + rd * (-uniforms.eye.y / rd.y);
    let c0 = sampleLevel(uniforms.pivot0 + hit.xz * uniforms.tileScale0, uniforms.grid0, 0u);
    let c1 = sampleLevel(uniforms.pivot1 + hit.xz * uniforms.tileScale1, uniforms.grid1, u32(uniforms.gridOffset1));
    if (c0.a > 0. && c1.a > 0.) {
      color = mix(c0.rgb, c1.rgb, uniforms.levelBlend);
    } else if (c0.a > 0.) {
      color = c0.rgb;
    } else if (c1.a > 0.) {
      color = c1.rgb;
    }
    let fog = (1. - exp(-length(hit.xz - uniforms.eye.xz) * uniforms.distanceFog)) * uniforms.fogStrength;
    color = mix(color, getSkyFogColor(rd), fog);
  }
  return vec4<f32>(color, uniforms.fade);
}
