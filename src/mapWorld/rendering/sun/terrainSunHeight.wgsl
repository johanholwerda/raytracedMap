// The passes of TerrainSunMap.ts over the height map of the ground (rendered top down, per texel -height: the depth
// material of the cascades, -1e9 where no ground). Two kernels, picked by the defines:
//   MAX_HEIGHTS: the highest ground per block of factor x factor texels of the level below, one level of a chain
//     1024 -> 256 -> 64 -> 16 -> 1 (TerrainSunMap.ts). The first level reads a texel around its block too (a bilinear
//     sample in the block reads one texel past it), so every level holds the ground a sample in its cells can see. The
//     64 level is the cells the march skips, the 1 level the highest ground of the map, where it stops. Many small
//     passes rather than one that reads its 18 x 18 texels a pixel: 64 x 64 pixels leave most of the GPU idle
//   SHADOW_HEIGHT: per texel the height a point there has to be at to see the sun, see fs_main, in rgba16float (see
//     pack)

// texels of the height map per cell of maxHeights, mirrors COARSE of TerrainSunMap.ts
const COARSE = 16;
// the march takes steps of a texel near the texel, longer ones further away: by this part of the distance. A hill far
// away shadows with a wide penumbra, its exact place matters less
const STEP_GROWTH = 0.02;
const MAX_STEPS = 1024;
// as far as the heights in rgba16float go (its largest is 65504): no ground, the sun below the horizon. Two of them add
// up to 60000, below its largest too
const FAR = 30000.0;

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
}

#ifdef MAX_HEIGHTS
struct Uniforms {
  // texels of source per side of the block of a pixel
  factor : i32,
  // 1: a texel around the block too
  apron : i32,
  // the source has -height (the height map): -1, else 1
  sign : f32,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var source : texture_2d<f32>;
#endif

#ifdef SHADOW_HEIGHT
struct Uniforms {
  // the direction toward the sun across the map, in texels (x along +x, y along +z), normalized. 0: the sun is overhead
  sunDirection : vec2<f32>,
  // how much a ray toward the sun rises per texel it goes across, world units. Negative: the sun is below the horizon
  risePerTexel : f32,
  // the half width of the penumbra per texel of distance to the hill that casts the shadow (the angular radius of the
  // sun), and at the least, world units of height
  penumbraPerTexel : f32,
  penumbraMin : f32,
  // the heights of the map are above this (world y), see TerrainSunMap.render
  heightBase : f32,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var heights : texture_2d<f32>;
// the highest ground per cell of COARSE texels, and of the whole map (1 x 1)
@group(0) @binding(2) var maxHeights : texture_2d<f32>;
@group(0) @binding(3) var maxHeight : texture_2d<f32>;
#endif

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  return output;
}

#ifdef MAX_HEIGHTS
@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let last = vec2<i32>(textureDimensions(source)) - 1;
  let c = vec2<i32>(input.position.xy) * uniforms.factor;
  var m = -1e30;
  for (var y = c.y - uniforms.apron; y < c.y + uniforms.factor + uniforms.apron; y++) {
    for (var x = c.x - uniforms.apron; x < c.x + uniforms.factor + uniforms.apron; x++) {
      m = max(m, uniforms.sign * textureLoad(source, clamp(vec2<i32>(x, y), vec2<i32>(0), last), 0).x);
    }
  }
  return vec4<f32>(m, 0.0, 0.0, 1.0);
}
#endif

#ifdef SHADOW_HEIGHT
// H, the penumbra and the ground as 16 bit floats, which the shading interpolates (terrainSun.wgsl): x the ground above
// heightBase as a 16 bit float, w what that is off it (the ground is x + w, within 1 mm: x alone was up to 0.85 m off at
// 1 km, the GPU may truncate to 16 bits), y H above the ground (small where it matters, at the edges of the shadows on
// the ground, so precise there: 1.4 cm at 20 m), z the penumbra. All linear in the heights, so interpolated they are the
// interpolated heights. No ground: both FAR below, no ground in the way of a point and none to take it up onto. H -1e30
// and 1e30 (the sun overhead, below the horizon) are FAR below and above the ground
fn pack(h : f32, penumbra : f32, ground : f32) -> vec4<f32> {
  if (ground < -1e8) {
    return vec4<f32>(-FAR, -FAR, penumbra, 0.0);
  }
  let g = ground - uniforms.heightBase;
  let g16 = unpack2x16float(pack2x16float(vec2<f32>(g, 0.0))).x;
  return vec4<f32>(g16, clamp(h - ground, -FAR, FAR), penumbra, g - g16);
}

// the ground height at p (texel coordinates, the centers at .5), bilinear
fn heightAt(p : vec2<f32>, size : vec2<i32>) -> f32 {
  let t = p - 0.5;
  let i = vec2<i32>(floor(t));
  let f = t - floor(t);
  let last = size - 1;
  let h00 = textureLoad(heights, clamp(i, vec2<i32>(0), last), 0).x;
  let h10 = textureLoad(heights, clamp(i + vec2<i32>(1, 0), vec2<i32>(0), last), 0).x;
  let h01 = textureLoad(heights, clamp(i + vec2<i32>(0, 1), vec2<i32>(0), last), 0).x;
  let h11 = textureLoad(heights, clamp(i + vec2<i32>(1, 1), vec2<i32>(0), last), 0).x;
  return -mix(mix(h00, h10, f.x), mix(h01, h11, f.x), f.y);
}

// r: the height H a point at this texel has to be at to see the sun over the ground toward it,
//   H = max over s of (ground(x + s * sunDirection) - s * risePerTexel), s > 0 in texels.
//   A max of continuous functions of x, so H is continuous: interpolated bilinearly, the edge of a shadow (where a point
//   is at H) is a smooth curve, not the texel grid as with a map rendered from the sun. And the texels lie on the
//   ground, they don't stretch at a low sun.
// g: the half width of the penumbra there, of the distance to the ground that sets H
// and the height of the ground at the texel, what the points in the shade below it are taken up onto
// (getTerrainSunShadow)
@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let size = vec2<i32>(textureDimensions(heights));
  let sizeF = vec2<f32>(size);
  let d = uniforms.sunDirection;
  let rise = uniforms.risePerTexel;
  let p0 = input.position.xy;
  let ground = -textureLoad(heights, vec2<i32>(p0), 0).x;
  if (rise < 0.0) {
    // the sun is below the horizon: all in shadow
    return pack(1e30, uniforms.penumbraMin, ground);
  }
  if (dot(d, d) < 0.25) {
    // the sun is overhead: no ground in the way
    return pack(-1e30, uniforms.penumbraMin, ground);
  }
  let coarseLast = vec2<i32>(textureDimensions(maxHeights)) - 1;
  var best = -1e30;
  var bestS = 0.0;
  let top = textureLoad(maxHeight, vec2<i32>(0), 0).x;
  var s = 1.0;
  for (var i = 0; i < MAX_STEPS; i++) {
    let p = p0 + d * s;
    // past the map, or the ray above all the ground of it: nothing further raises H. On flat ground the cells don't
    // skip (the ray stays about as high as the ground), without this the march went on to the edge of the map
    if (any(p < vec2<f32>(0.0)) || any(p >= sizeF) || best + s * rise >= top) {
      break;
    }
    // the ground further along raises H only where it is above best + s * rise, which only grows with s: skip to where
    // the ray leaves a cell whose ground is all below that
    let c = clamp(vec2<i32>(floor(p / f32(COARSE))), vec2<i32>(0), coarseLast);
    if (textureLoad(maxHeights, c, 0).x <= best + s * rise) {
      let lo = vec2<f32>(c * COARSE);
      let edge = select(lo, lo + f32(COARSE), d > vec2<f32>(0.0));
      let t = select(vec2<f32>(1e9), (edge - p) / d, abs(d) > vec2<f32>(1e-6));
      s += max(min(t.x, t.y), 0.0) + 0.01;
      continue;
    }
    let h = heightAt(p, size) - s * rise;
    if (h > best) {
      best = h;
      bestS = s;
    }
    s += max(1.0, s * STEP_GROWTH);
  }
  return pack(best, uniforms.penumbraMin + bestS * uniforms.penumbraPerTexel, ground);
}
#endif
