// The sky of MapWorld from its atmosphere (see sky/atmosphere.ts and MapSky.ts): the radiance of the sky along a
// direction (getSkyRadiance), the light of the sky on a surface by its normal (getSkyLight) and the color of the sky
// on the screen (toDisplay). The distance fog ends on the sky at the horizon behind it (getSkyFogColor), so the edge of
// the map has no seam with the sky above it.
// Needs uniforms.lightDirection (toward the sun), uniforms.skySH0 to skySH8 (vec3, see getSkyLight), toneMap.wgsl and
// the binding skyBuffer of the including shader:
//   var<storage, read> skyBuffer : array<vec4<f32>>;
// skyBuffer: the horizon as it goes on the screen (SKY_HORIZON_COUNT, see getSkyFogColor), then the table of the
// in-scattered light (SKY_LUT_WIDTH x SKY_LUT_HEIGHT texels, a vec4 of 6 half floats each: Rayleigh and Mie, without
// the phase functions): the columns the azimuth from the sun, 0 to PI at u = sin(azimuth / 2), the rows the elevation,
// 0 to PI / 2 at v = sqrt(sin(elevation)). Mirrors atmosphere.ts and MapSky.ts

const SKY_LUT_WIDTH = 33u;
const SKY_LUT_HEIGHT = 32u;
const SKY_HORIZON_COUNT = 65u;
const SKY_LUT_OFFSET = 65u;
const SKY_PI = 3.14159265;
// the asymmetry of the haze's phase function, MIE_G of atmosphere.ts
const SKY_MIE_G = .85;

fn skyPhaseRayleigh(cosTheta : f32) -> f32 {
  return 3. * (1. + cosTheta * cosTheta) / (16. * SKY_PI);
}

fn skyPhaseMie(cosTheta : f32) -> f32 {
  let k = 1.55 * SKY_MIE_G - .55 * SKY_MIE_G * SKY_MIE_G * SKY_MIE_G;
  let kc = 1. - k * cosTheta;
  return (1. - k * k) / (4. * SKY_PI * kc * kc);
}

// sin(azimuth / 2) of the azimuth of rd from the sun, 0 to 1: the sky is symmetric about the vertical plane through the
// sun. Straight up, or the sun straight up, any azimuth is the same
fn getSkyAzimuth(rd : vec3<f32>) -> f32 {
  let lh = uniforms.lightDirection.xz;
  let lengths = sqrt(dot(rd.xz, rd.xz) * dot(lh, lh));
  let cosAzimuth = select(1., dot(rd.xz, lh) / lengths, lengths > 1e-6);
  return sqrt(clamp((1. - cosAzimuth) * .5, 0., 1.));
}

// The sky at the horizon in the azimuth of rd as it goes on the screen (toDisplay with the exposure, contrast and tone
// map of the shading, worked out by MapSky): the color the distance fog of a point the camera sees along rd ends on,
// and the sky below the horizon (past the edge of the map)
fn getSkyFogColor(rd : vec3<f32>) -> vec3<f32> {
  let u = getSkyAzimuth(rd) * f32(SKY_HORIZON_COUNT - 1u);
  let u0 = min(u32(u), SKY_HORIZON_COUNT - 2u);
  return mix(skyBuffer[u0].rgb, skyBuffer[u0 + 1u].rgb, u - f32(u0));
}

// a texel of the table: Rayleigh (column 0) and Mie (column 1), from their 6 half floats
fn getSkyTexel(i : u32) -> mat2x3<f32> {
  let bits = bitcast<vec4<u32>>(skyBuffer[i]);
  let rg = unpack2x16float(bits.x);
  let br = unpack2x16float(bits.y);
  let gb = unpack2x16float(bits.z);
  return mat2x3<f32>(vec3(rg, br.x), vec3(br.y, gb));
}

// The radiance of the sky along rd (unit), linear, without the disc of the sun: below the horizon that of the horizon
fn getSkyRadiance(rd : vec3<f32>) -> vec3<f32> {
  let u = getSkyAzimuth(rd) * f32(SKY_LUT_WIDTH - 1u);
  let v = sqrt(clamp(rd.y, 0., 1.)) * f32(SKY_LUT_HEIGHT - 1u);
  let u0 = min(u32(u), SKY_LUT_WIDTH - 2u);
  let v0 = min(u32(v), SKY_LUT_HEIGHT - 2u);
  let f = vec2(u - f32(u0), v - f32(v0));
  let i00 = SKY_LUT_OFFSET + v0 * SKY_LUT_WIDTH + u0;
  let i01 = i00 + SKY_LUT_WIDTH;
  // no mix of matrices in WGSL
  let a = getSkyTexel(i00) * (1. - f.x) + getSkyTexel(i00 + 1u) * f.x;
  let b = getSkyTexel(i01) * (1. - f.x) + getSkyTexel(i01 + 1u) * f.x;
  // Rayleigh in the first 3, Mie in the last 3
  let rayleigh = mix(a[0], b[0], f.y);
  let mie = mix(a[1], b[1], f.y);
  let cosTheta = dot(rd, uniforms.lightDirection);
  return rayleigh * skyPhaseRayleigh(cosTheta) + mie * skyPhaseMie(cosTheta);
}

// The light of the open sky on a surface with the normal n (unit), the irradiance over PI: the albedo times this is the
// radiance of the surface. Only the sky above the horizon, cosine weighted: a wall gets about half of a roof. From the
// spherical harmonics in the uniforms (MapSky): read from skyBuffer per pixel they cost more than all of the rest of
// the sky
fn getSkyLight(n : vec3<f32>) -> vec3<f32> {
  var c = uniforms.skySH0 * .282095;
  c += uniforms.skySH1 * (.488603 * n.y);
  c += uniforms.skySH2 * (.488603 * n.z);
  c += uniforms.skySH3 * (.488603 * n.x);
  c += uniforms.skySH4 * (1.092548 * n.x * n.y);
  c += uniforms.skySH5 * (1.092548 * n.y * n.z);
  c += uniforms.skySH6 * (.315392 * (3. * n.z * n.z - 1.));
  c += uniforms.skySH7 * (1.092548 * n.x * n.z);
  c += uniforms.skySH8 * (.546274 * (n.x * n.x - n.y * n.y));
  return max(c, vec3(0.));
}

// getSkyLight per unit of the sky visibility of the lightmap: that is the part of the sky the point sees, cosine
// weighted, of which the open sky has n.y * .5 + .5 (the part of the hemisphere of n above the horizon). Times the
// visibility it is the light of the sky the point sees, in the colors of the sky its normal faces
fn getSkyLightPerVisibility(n : vec3<f32>) -> vec3<f32> {
  return getSkyLight(n) / max(n.y * .5 + .5, .05);
}

// The light of the sky a point with the normal n (unit) sees, of which it sees sky (cosine weighted, as the lightmap's).
// What blocks the sky blocks the horizon first: the sky a half occluded point sees lies more toward the zenith than its
// normal. A bent normal for that, without the directions of the lightmap's rays: n rotated up toward the zenith, its
// angle to it times the part of the open sky the point sees. An open point keeps n, a closed one looks straight up (its
// light is 0 then anyway). A wall in a street then gets the light of the sky above the street, not that of the horizon
fn getOccludedSkyLight(n : vec3<f32>, sky : f32) -> vec3<f32> {
  let visibility = clamp(sky / max(n.y * .5 + .5, .05), 0., 1.);
  let h = length(n.xz);
  var bent = n;
  if (h > 1e-4) {
    let angle = acos(clamp(n.y, -1., 1.)) * visibility;
    bent = vec3(n.xz / h * sin(angle), cos(angle)).xzy;
  }
  return getSkyLightPerVisibility(bent) * sky;
}

// A linear color as it goes on the screen: times the exposure, the tone map (toneMap), the gamma (sqrt) and the
// contrast. The same for the scene and the sky, so the fog that mixes them after it has no seam with the sky
fn toDisplay(linear : vec3<f32>, exposure : f32, contrast : f32, toneMap : bool) -> vec3<f32> {
  var c = max(linear, vec3(0.)) * exposure;
  if (toneMap) {
    c = acesTonemap(c);
  }
  c = sqrt(c);
  return mix(c, smoothstep(vec3(0.), vec3(1.), c), contrast);
}

// The disc of the sun in the sky along rd: 0 to 1, soft at its edge over a fixed angle (no fwidth: the sky is drawn
// outside uniform control flow), the TAA smooths it further. size: its angular radius in radians
fn getSunDisc(rd : vec3<f32>, size : f32) -> f32 {
  return smoothstep(cos(size), cos(size * .85), dot(rd, uniforms.lightDirection));
}

// the brightness of the disc of the sun times the sun light: far over the end of the tone map, a white disc that
// takes the sun's color at sunset
const SUN_DISC_BRIGHTNESS = 40.;
