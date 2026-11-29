// The terrain in the water reflections for a pixel, from the horizons of WaterTerrainHorizon.ts (1 per block of
// TERRAIN_HORIZON_BLOCK pixels, see waterTerrainHorizon.wgsl) instead of a march over the height map per pixel.
// Needs terrainReflection.wgsl, the uniforms viewProjection, cameraPosition and resolution (of the gBuffer), and the
// binding
//   terrainHorizon : texture_2d<f32> (a: the horizon of the water pixel of the block, -1 where it isn't water. rgb: the
//   shaded color of the ground it mirrors, linear, with a horizon above 0)
// Only called with the override REFLECT_TERRAIN of the shading: without ground above the water in reach (most places)
// its shader has none of this

// the pixels of a block along x and y, and the one that has the horizon: mirrors WaterTerrainHorizon.ts
const TERRAIN_HORIZON_BLOCK = 4;
const TERRAIN_HORIZON_OFFSET = 2;

struct TerrainReflection {
  // the mirror ray hits the ground
  occluded : bool,
  // the color of the ground there (rgb, linear, shaded), a 0: unknown
  color : vec4<f32>,
}

// the horizons of the 4 blocks around pixel (gBuffer pixels, fractional: bilinear) that are water: the sum of their
// horizons by weight, and of their colors by the weight of those that have one
struct TerrainHorizonSample {
  sum : f32,
  weight : f32,
  color : vec3<f32>,
  colorWeight : f32,
}

fn sampleTerrainHorizon(pixel : vec2<f32>) -> TerrainHorizonSample {
  let last = vec2<i32>(textureDimensions(terrainHorizon)) - 1;
  let f = (pixel - f32(TERRAIN_HORIZON_OFFSET)) / f32(TERRAIN_HORIZON_BLOCK);
  let i = vec2<i32>(floor(f));
  let w = f - floor(f);
  var s = TerrainHorizonSample(0.0, 0.0, vec3<f32>(0.0), 0.0);
  for (var k = 0; k < 4; k++) {
    let o = vec2<i32>(k & 1, k >> 1);
    let block = textureLoad(terrainHorizon, clamp(i + o, vec2<i32>(0), last), 0);
    let wk = select(1.0 - w.x, w.x, o.x == 1) * select(1.0 - w.y, w.y, o.y == 1);
    if (block.a >= 0.0) {
      s.sum += block.a * wk;
      s.weight += wk;
      if (block.a > 0.0) {
        s.color += block.rgb * wk;
        s.colorWeight += wk;
      }
    }
  }
  return s;
}

// Whether the ray of the water pixel coord, from ro along rd (normalized), hits the ground, and the color of it: it
// hits where it goes up less steep than the horizon, bilinearly from the blocks that are water. The horizon of a block
// is along the mirror ray of the flat water, which the ripples turn a few degrees off, up or down and sideways. Up or
// down is compared per pixel (the horizon is a tangent). Sideways the horizon is taken where the flat mirror ray has
// the direction across of rd: the water at the same distance from the camera, turned about it to the direction of rd
// (the flat mirror keeps the direction across of the view), on screen. Without that the reflection of a hill ends in
// straight vertical edges on rippled water, with its ground in vertical streaks. That water is a little to the side of
// ro, the ray from there runs beside that of rd by about (its distance to the camera) x (the turn): far less than
// where the ray reaches the hill, which is the part that moves sideways. The color is that of the blocks there too.
// Off screen, or without water blocks there (a shore), the blocks of the pixel itself.
// Without a water block around it at all (a creek, the last pixels at a shore) the pixel marches its own ray, without
// a color
fn getTerrainReflection(coord : vec2<u32>, ro : vec3<f32>, rd : vec3<f32>) -> TerrainReflection {
  if (rd.y <= 0.0) {
    return TerrainReflection(false, vec4<f32>(0.0));
  }
  let pixel = vec2<f32>(coord);
  var s = TerrainHorizonSample(0.0, 0.0, vec3<f32>(0.0), 0.0);
  let view = ro - uniforms.cameraPosition;
  let across = length(rd.xz);
  let viewAcross = length(view.xz);
  if (across > 1e-4 && viewAcross > 1e-4) {
    let turned = rd.xz * (viewAcross / across);
    let clip = uniforms.viewProjection * vec4<f32>(uniforms.cameraPosition + vec3<f32>(turned.x, view.y, turned.y), 1.0);
    if (clip.w > 0.0) {
      let ndc = clip.xy / clip.w;
      if (all(abs(ndc) <= vec2<f32>(1.0))) {
        s = sampleTerrainHorizon(vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * uniforms.resolution - 0.5);
      }
    }
  }
  if (s.weight < 1e-3) {
    s = sampleTerrainHorizon(pixel);
  }
  if (s.weight < 1e-3) {
    return TerrainReflection(traceTerrain(ro, rd), vec4<f32>(0.0));
  }
  let occluded = rd.y < s.sum / s.weight * across;
  if (s.colorWeight < 1e-3) {
    return TerrainReflection(occluded, vec4<f32>(0.0));
  }
  return TerrainReflection(occluded, vec4<f32>(s.color / s.colorWeight, 1.0));
}
