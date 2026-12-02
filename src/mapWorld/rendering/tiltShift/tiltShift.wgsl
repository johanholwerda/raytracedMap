// Tilt-shift: mixes the sharp image with five blurred copies of it by a circle of confusion that grows linearly with
// the distance to the horizontal center line, see TiltShift.ts. An include of screenComposite.wgsl, which puts it on
// the screen (and dithers it).
// Needs uniforms.sigmas, sigma4, slope and blurTexel of the including shader (see the Uniforms of screenComposite.wgsl).

// 1: the blurs are at half the resolution (the halfRes param of TiltShift), read bilinearly
override HALF_RES: u32 = 0;

// the sharp image (TiltShift.target, or the forward path's image) and the blurs of it, see TiltShift.prepare
@group(1) @binding(0) var sharpTexture : texture_2d<f32>;
@group(1) @binding(1) var blur0 : texture_2d<f32>;
@group(1) @binding(2) var blur1 : texture_2d<f32>;
@group(1) @binding(3) var blur2 : texture_2d<f32>;
@group(1) @binding(4) var blur3 : texture_2d<f32>;
@group(1) @binding(5) var blur4 : texture_2d<f32>;
@group(1) @binding(6) var blurSampler : sampler;

//level 0 is the sharp image, level i the blur i - 1
fn tiltShiftLevel(i : u32, coord : vec2<i32>, uv : vec2<f32>) -> vec3<f32> {
  if (HALF_RES != 0u) {
    // a skipped level (sigma 0) is not read, tiltShift reads the sharp image for it
    switch (i) {
      case 0u: { return textureLoad(sharpTexture, coord, 0).rgb; }
      case 1u: { return textureSampleLevel(blur0, blurSampler, uv, 0.0).rgb; }
      case 2u: { return textureSampleLevel(blur1, blurSampler, uv, 0.0).rgb; }
      case 3u: { return textureSampleLevel(blur2, blurSampler, uv, 0.0).rgb; }
      case 4u: { return textureSampleLevel(blur3, blurSampler, uv, 0.0).rgb; }
      default: { return textureSampleLevel(blur4, blurSampler, uv, 0.0).rgb; }
    }
  }
  switch (i) {
    case 0u: { return textureLoad(sharpTexture, coord, 0).rgb; }
    case 1u: { return textureLoad(blur0, coord, 0).rgb; }
    case 2u: { return textureLoad(blur1, coord, 0).rgb; }
    case 3u: { return textureLoad(blur2, coord, 0).rgb; }
    case 4u: { return textureLoad(blur3, coord, 0).rgb; }
    default: { return textureLoad(blur4, coord, 0).rgb; }
  }
}

// The color of the pixel (its position in pixels), uv its place on the screen (0 to 1, y down)
fn tiltShift(position : vec2<f32>, uv : vec2<f32>) -> vec3<f32> {
  let coord = vec2<i32>(position);
  // no blur (see TiltShift.prepare): only the sharp image
  if (uniforms.slope == 0.0) { return textureLoad(sharpTexture, coord, 0).rgb; }
  let ndcY = 1.0 - 2.0 * uv.y;
  let s = min(uniforms.slope * abs(ndcY), uniforms.sigma4);
  let v = s * s;

  // The first level i that blurs at least as much as this pixel needs, with the variances of the levels on either
  // side of it: a of level i - 1, b of level i. Not a loop over an array of the sigmas: the array, indexed by a per
  // pixel i, went to local memory on D3D12 and took half the time of this pass at 4K.
  let sv = uniforms.sigmas * uniforms.sigmas;
  var i = 5u;
  var a = sv.w;
  var b = uniforms.sigma4 * uniforms.sigma4;
  if (v <= sv.x) { i = 1u; a = 0.0; b = sv.x; }
  else if (v <= sv.y) { i = 2u; a = sv.x; b = sv.y; }
  else if (v <= sv.z) { i = 3u; a = sv.y; b = sv.z; }
  else if (v <= sv.w) { i = 4u; a = sv.z; b = sv.w; }

  // A mix of two zero mean kernels has the weighted mean of their variances, so lerping by variance keeps the
  // variance of the mix at s^2 between the radii that were blurred.
  let t = clamp((v - a) / max(b - a, 1e-6), 0.0, 1.0);
  if (HALF_RES == 0u) {
    return mix(tiltShiftLevel(i - 1u, coord, vec2<f32>()), tiltShiftLevel(i, coord, vec2<f32>()), t);
  }
  // A skipped level holds the full resolution image, which the half resolution uv would misplace: read the sharp
  // image itself for it.
  let blurUV = position * uniforms.blurTexel;
  let lo = select(i - 1u, 0u, a == 0.0);
  let hi = select(i, 0u, b == 0.0);
  return mix(tiltShiftLevel(lo, coord, blurUV), tiltShiftLevel(hi, coord, blurUV), t);
}
