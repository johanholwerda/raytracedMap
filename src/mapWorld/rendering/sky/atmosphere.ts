// The atmosphere of MapWorld's sky: single scattering of the sun by air (Rayleigh) and haze (Mie), with ozone
// absorption, seen from the ground. The model and its constants are those of MinimalAtmosphere by Fewes
// (https://github.com/Fewes/MinimalAtmosphere, also atmosphere.wgsl of the webgpu framework), evaluated here on the CPU
// whenever the sun moves: the sky lookup table the shaders draw the sky from, the light of the sky on a surface by its
// normal (spherical harmonics) and the light of the sun at the ground. They are consistent with each other without a
// read back from the GPU, see MapSky.ts.

const PLANET_RADIUS = 6371000;
const ATMOSPHERE_HEIGHT = 100000;
const ATMOSPHERE_RADIUS = PLANET_RADIUS + ATMOSPHERE_HEIGHT;
const RAYLEIGH_HEIGHT = ATMOSPHERE_HEIGHT * .08;
const MIE_HEIGHT = ATMOSPHERE_HEIGHT * .012;
const C_RAYLEIGH = [5.802e-6, 13.558e-6, 33.100e-6];
const C_MIE = 3.996e-6;
const C_OZONE = [.650e-6, 1.881e-6, .085e-6];
// the Mie extinction is its scattering plus absorption
const MIE_EXTINCTION = 1.1;
// the asymmetry of the Mie phase function: the glow of the haze around the sun
export const MIE_G = .85;

// The sky lookup table (see skyAtmosphere.wgsl): the in-scattered light toward the ground along a view direction,
// without the phase functions (the cosine to the sun is the same along the whole ray, the shader applies them per
// pixel, which keeps the glow of the haze around the sun sharp in a coarse table). The sky is symmetric about the
// vertical plane through the sun, so the columns are the azimuth from the sun, 0 to PI, both ends included, at
// u = sin(azimuth / 2). The rows are the elevation, 0 (the horizon) to PI / 2 at v = sqrt(sin(elevation)): more of
// them near the horizon. Both from the direction with a square root, no inverse trigonometry in the shader.
export const SKY_LUT_WIDTH = 33;
export const SKY_LUT_HEIGHT = 32;
// The horizon (the end of the distance fog): the radiance with the phase functions, at the same u as the columns of the
// table, finer. MapSky puts it in the buffer as it goes on the screen, see getSkyFogColor of skyAtmosphere.wgsl
export const SKY_HORIZON_COUNT = 65;
// in vec4s: the horizon, then the table: a vec4 per texel, Rayleigh and Mie as 6 half floats (pack2x16float: Rayleigh
// rg, Rayleigh b and Mie r, Mie gb)
export const SKY_LUT_OFFSET = SKY_HORIZON_COUNT;
export const SKY_BUFFER_VEC4S = SKY_LUT_OFFSET + SKY_LUT_WIDTH * SKY_LUT_HEIGHT;
// the spherical harmonics of the light of the sky, the uniforms skySH0 to skySH8 (see getSkyLight)
export const SKY_SH_COUNT = 9;

// the samples along a view ray, spread by the power: closer together near the ground, where the air is dense
const VIEW_SAMPLES = 40;
const VIEW_SAMPLE_POWER = 4;
const LIGHT_SAMPLES = 8;

export type AtmosphereParams = {
  // multiplies the density of the haze (Mie): 1 a clear day, more whitens the sky toward the horizon and the sun
  haze: number;
  // the radiance of the sun above the atmosphere: the scale of all the light
  sunIntensity: number;
  // scales the light of the sky, not of the sun, see MapSky
  skyBrightness: number;
};

export type SkyResult = {
  // the buffer of skyAtmosphere.wgsl: SKY_BUFFER_VEC4S vec4s, the horizon left to MapSky
  buffer: Float32Array;
  // the radiance at the horizon, linear rgb, SKY_HORIZON_COUNT of them
  horizon: Float32Array;
  // the spherical harmonics of the light of the sky (the irradiance over PI), rgb, SKY_SH_COUNT of them
  sh: Float32Array;
  // the radiance of the sun at the ground, linear: through the atmosphere, 0 below the horizon
  sunLight: [number, number, number];
};

type Vec3 = [number, number, number];

// the densities of air, haze and ozone at the height h (m) above the ground
function densities(h: number, out: Vec3): void {
  out[0] = Math.exp(-Math.max(0, h / RAYLEIGH_HEIGHT));
  out[1] = Math.exp(-Math.max(0, h / MIE_HEIGHT));
  out[2] = Math.max(0, 1 - Math.abs(h - 25000) / 15000);
}

// the distance from p (relative to the planet center) along the unit d to the top of the atmosphere, p inside it
function toAtmosphereTop(px: number, py: number, pz: number, dx: number, dy: number, dz: number): number {
  const b = px * dx + py * dy + pz * dz;
  const c = px * px + py * py + pz * pz - ATMOSPHERE_RADIUS * ATMOSPHERE_RADIUS;
  return -b + Math.sqrt(Math.max(0, b * b - c));
}

// whether the ray from p along d hits the planet (the sun is below the horizon of p)
function hitsPlanet(px: number, py: number, pz: number, dx: number, dy: number, dz: number): boolean {
  const b = px * dx + py * dy + pz * dz;
  if (b > 0) return false;
  const c = px * px + py * py + pz * pz - PLANET_RADIUS * PLANET_RADIUS;
  return b * b - c > 0;
}

const scratch: Vec3 = [0, 0, 0];

// the optical depth of air, haze and ozone from p along d to space (m of density 1)
function opticalDepth(px: number, py: number, pz: number, dx: number, dy: number, dz: number, out: Vec3): void {
  const length = toAtmosphereTop(px, py, pz, dx, dy, dz);
  const step = length / LIGHT_SAMPLES;
  out[0] = out[1] = out[2] = 0;
  for (let i = 0; i < LIGHT_SAMPLES; i++) {
    const t = (i + .5) * step;
    const x = px + dx * t, y = py + dy * t, z = pz + dz * t;
    densities(Math.sqrt(x * x + y * y + z * z) - PLANET_RADIUS, scratch);
    out[0] += scratch[0] * step;
    out[1] += scratch[1] * step;
    out[2] += scratch[2] * step;
  }
}

// the transmittance of an optical depth, channel c
function absorb(depth: Vec3, haze: number, c: number): number {
  return Math.exp(-(depth[0] * C_RAYLEIGH[c] + depth[1] * C_MIE * haze * MIE_EXTINCTION + depth[2] * C_OZONE[c]));
}

/** The transmittance from the ground to space toward the unit direction d: 0 below the horizon. */
export function sunTransmittance(dx: number, dy: number, dz: number, haze: number): Vec3 {
  // the horizon fades over the disc of the sun instead of switching
  const fade = Math.min(1, Math.max(0, (dy + .01) / .02));
  if (fade === 0) return [0, 0, 0];
  const depth: Vec3 = [0, 0, 0];
  opticalDepth(0, PLANET_RADIUS, 0, dx, Math.max(dy, 0), dz, depth);
  return [absorb(depth, haze, 0) * fade, absorb(depth, haze, 1) * fade, absorb(depth, haze, 2) * fade];
}

/**
 * The light scattered toward the ground along the unit view direction d (upward or level), for the sun in the unit
 * direction l, without the phase functions: rayleigh and mie (times the scattering coefficients, per unit of sun).
 */
function integrateScattering(dx: number, dy: number, dz: number, lx: number, ly: number, lz: number, haze: number,
  rayleigh: number[], mie: number[]): void {
  const length = toAtmosphereTop(0, PLANET_RADIUS, 0, dx, dy, dz);
  const view: Vec3 = [0, 0, 0];
  const light: Vec3 = [0, 0, 0];
  const density: Vec3 = [0, 0, 0];
  rayleigh[0] = rayleigh[1] = rayleigh[2] = 0;
  mie[0] = mie[1] = mie[2] = 0;
  let previous = 0;
  for (let i = 0; i < VIEW_SAMPLES; i++) {
    const end = Math.pow((i + 1) / VIEW_SAMPLES, VIEW_SAMPLE_POWER) * length;
    const step = end - previous;
    const t = (previous + end) * .5;
    previous = end;
    const x = dx * t, y = PLANET_RADIUS + dy * t, z = dz * t;
    densities(Math.sqrt(x * x + y * y + z * z) - PLANET_RADIUS, density);
    // to the middle of the step for the transmittance to the eye, then the rest of it
    view[0] += density[0] * step * .5;
    view[1] += density[1] * step * .5;
    view[2] += density[2] * step * .5;
    // in the shadow of the planet: no sun here
    if (!hitsPlanet(x, y, z, lx, ly, lz)) {
      opticalDepth(x, y, z, lx, ly, lz, light);
      light[0] += view[0];
      light[1] += view[1];
      light[2] += view[2];
      for (let c = 0; c < 3; c++) {
        const transmittance = absorb(light, haze, c);
        rayleigh[c] += transmittance * density[0] * step;
        mie[c] += transmittance * density[1] * step;
      }
    }
    view[0] += density[0] * step * .5;
    view[1] += density[1] * step * .5;
    view[2] += density[2] * step * .5;
  }
  for (let c = 0; c < 3; c++) {
    rayleigh[c] *= C_RAYLEIGH[c];
    mie[c] *= C_MIE * haze;
  }
}

export function phaseRayleigh(cosTheta: number): number {
  return 3 * (1 + cosTheta * cosTheta) / (16 * Math.PI);
}

// the Schlick approximation of Henyey-Greenstein, as MinimalAtmosphere's
export function phaseMie(cosTheta: number): number {
  const g = Math.min(MIE_G, .9381);
  const k = 1.55 * g - .55 * g * g * g;
  const kc = 1 - k * cosTheta;
  return (1 - k * k) / (4 * Math.PI * kc * kc);
}

// the real spherical harmonics of bands 0 to 2 at the unit (x, y, z), the order of getSkyLight in skyAtmosphere.wgsl
function shBasis(x: number, y: number, z: number, out: number[]): void {
  out[0] = .282095;
  out[1] = .488603 * y;
  out[2] = .488603 * z;
  out[3] = .488603 * x;
  out[4] = 1.092548 * x * y;
  out[5] = 1.092548 * y * z;
  out[6] = .315392 * (3 * z * z - 1);
  out[7] = 1.092548 * x * z;
  out[8] = .546274 * (x * x - y * y);
}

// the cosine lobe convolved into irradiance, over PI: E(n) / PI per band (Ramamoorthi and Hanrahan: PI, 2 PI / 3, PI / 4)
const SH_BAND_SCALE = [1, 2 / 3, 2 / 3, 2 / 3, .25, .25, .25, .25, .25];

// the samples of the hemisphere the spherical harmonics are projected from: uniform in sin(elevation) and azimuth, so
// they have the same solid angle
const SH_ROWS = 64;
const SH_COLUMNS = 128;

/**
 * The sky for the sun in the unit direction l (world, toward the sun): the buffer of skyAtmosphere.wgsl and the sun light.
 */
export function computeSky(lx: number, ly: number, lz: number, params: AtmosphereParams): SkyResult {
  const { haze, sunIntensity } = params;
  const skyScale = sunIntensity * params.skyBrightness;
  const buffer = new Float32Array(SKY_BUFFER_VEC4S * 4);
  // the table unpacked, Rayleigh and Mie rgb per texel, for the spherical harmonics
  const table = new Float32Array(SKY_LUT_WIDTH * SKY_LUT_HEIGHT * 6);
  // the frame of the table: x the azimuth of the sun, y up
  const sunElevation = Math.asin(Math.max(-1, Math.min(1, ly)));
  const sx = Math.cos(sunElevation), sy = Math.sin(sunElevation);
  const rayleigh = [0, 0, 0], mie = [0, 0, 0];
  for (let row = 0; row < SKY_LUT_HEIGHT; row++) {
    const v = row / (SKY_LUT_HEIGHT - 1);
    const se = v * v, ce = Math.sqrt(1 - se * se);
    for (let column = 0; column < SKY_LUT_WIDTH; column++) {
      const azimuth = 2 * Math.asin(column / (SKY_LUT_WIDTH - 1));
      integrateScattering(ce * Math.cos(azimuth), se, ce * Math.sin(azimuth), sx, sy, 0, haze, rayleigh, mie);
      const i = (row * SKY_LUT_WIDTH + column) * 6;
      for (let c = 0; c < 3; c++) {
        table[i + c] = rayleigh[c] * skyScale;
        table[i + 3 + c] = mie[c] * skyScale;
      }
    }
  }

  // the horizon, with the phase functions
  const horizon = new Float32Array(SKY_HORIZON_COUNT * 3);
  for (let k = 0; k < SKY_HORIZON_COUNT; k++) {
    const azimuth = 2 * Math.asin(k / (SKY_HORIZON_COUNT - 1));
    const dx = Math.cos(azimuth), dz = Math.sin(azimuth);
    integrateScattering(dx, 0, dz, sx, sy, 0, haze, rayleigh, mie);
    const cosTheta = dx * sx;
    const pr = phaseRayleigh(cosTheta), pm = phaseMie(cosTheta);
    for (let c = 0; c < 3; c++) horizon[k * 3 + c] = (rayleigh[c] * pr + mie[c] * pm) * skyScale;
  }
  const bits = new Uint32Array(buffer.buffer);
  for (let t = 0; t < SKY_LUT_WIDTH * SKY_LUT_HEIGHT; t++) {
    const i = (SKY_LUT_OFFSET + t) * 4;
    bits[i] = packHalf2(table[t * 6], table[t * 6 + 1]);
    bits[i + 1] = packHalf2(table[t * 6 + 2], table[t * 6 + 3]);
    bits[i + 2] = packHalf2(table[t * 6 + 4], table[t * 6 + 5]);
  }

  // the spherical harmonics of the sky's radiance over the upper hemisphere (black below: the ground, which the sky
  // visibility of the lightmap leaves out), from the table as the shader reads it
  const sh = new Float64Array(SKY_SH_COUNT * 3);
  const basis = new Array(SKY_SH_COUNT).fill(0);
  const radiance = [0, 0, 0];
  const solidAngle = 2 * Math.PI / (SH_ROWS * SH_COLUMNS);
  for (let row = 0; row < SH_ROWS; row++) {
    const y = (row + .5) / SH_ROWS;
    const horizontal = Math.sqrt(1 - y * y);
    for (let column = 0; column < SH_COLUMNS; column++) {
      const phi = (column + .5) / SH_COLUMNS * 2 * Math.PI;
      const x = horizontal * Math.sin(phi), z = horizontal * Math.cos(phi);
      skyRadiance(table, x, y, z, lx, ly, lz, radiance);
      shBasis(x, y, z, basis);
      for (let k = 0; k < SKY_SH_COUNT; k++) {
        const w = basis[k] * solidAngle;
        sh[k * 3] += radiance[0] * w;
        sh[k * 3 + 1] += radiance[1] * w;
        sh[k * 3 + 2] += radiance[2] * w;
      }
    }
  }
  const shScaled = new Float32Array(SKY_SH_COUNT * 3);
  for (let k = 0; k < SKY_SH_COUNT; k++) {
    for (let c = 0; c < 3; c++) shScaled[k * 3 + c] = sh[k * 3 + c] * SH_BAND_SCALE[k];
  }

  const t = sunTransmittance(lx, ly, lz, haze);
  return { buffer, horizon, sh: shScaled, sunLight: [t[0] * sunIntensity, t[1] * sunIntensity, t[2] * sunIntensity] };
}

// the radiance of the sky along the unit (x, y, z), y >= 0, from the table: getSkyRadiance of skyAtmosphere.wgsl
function skyRadiance(table: Float32Array, x: number, y: number, z: number, lx: number, ly: number, lz: number,
  out: number[]): void {
  // sin(azimuth / 2) = sqrt((1 - cos(azimuth)) / 2), of the horizontal directions
  const lengths = Math.hypot(x, z) * Math.hypot(lx, lz);
  const cosAzimuth = lengths > 1e-6 ? (x * lx + z * lz) / lengths : 1;
  const u = Math.sqrt(Math.max(0, (1 - cosAzimuth) * .5)) * (SKY_LUT_WIDTH - 1);
  const v = Math.sqrt(Math.min(1, Math.max(0, y))) * (SKY_LUT_HEIGHT - 1);
  const u0 = Math.min(Math.floor(u), SKY_LUT_WIDTH - 2), v0 = Math.min(Math.floor(v), SKY_LUT_HEIGHT - 2);
  const fu = u - u0, fv = v - v0;
  const cosTheta = x * lx + y * ly + z * lz;
  const pr = phaseRayleigh(cosTheta), pm = phaseMie(cosTheta);
  for (let c = 0; c < 3; c++) {
    let r = 0, m = 0;
    for (let k = 0; k < 4; k++) {
      const du = k & 1, dv = k >> 1;
      const w = (du ? fu : 1 - fu) * (dv ? fv : 1 - fv);
      const i = ((v0 + dv) * SKY_LUT_WIDTH + u0 + du) * 6;
      r += table[i + c] * w;
      m += table[i + 3 + c] * w;
    }
    out[c] = r * pr + m * pm;
  }
}

// the half float of a (not negative, finite) number, rounded to the nearest
function toHalf(value: number): number {
  if (!(value > 0)) return 0;
  if (value >= 65504) return 0x7BFF;
  if (value < 6.103515625e-5) return Math.round(value / 5.960464477539063e-8);
  let exponent = Math.floor(Math.log2(value));
  let mantissa = Math.round((value / Math.pow(2, exponent) - 1) * 1024);
  if (mantissa === 1024) {
    mantissa = 0;
    exponent++;
  }
  return ((exponent + 15) << 10) | mantissa;
}

// 2 half floats in 32 bits, a in the low half: pack2x16float of WGSL
function packHalf2(a: number, b: number): number {
  return (toHalf(a) | (toHalf(b) << 16)) >>> 0;
}

// acesTonemap of toneMap.wgsl
function acesTonemap(r: number, g: number, b: number, out: number[]): void {
  const v0 = .59719 * r + .35458 * g + .04823 * b;
  const v1 = .07600 * r + .90834 * g + .01566 * b;
  const v2 = .02840 * r + .13383 * g + .83777 * b;
  const f = (v: number) => (v * (v + .0245786) - .000090537) / (v * (.983729 * v + .4329510) + .238081);
  const a0 = f(v0), a1 = f(v1), a2 = f(v2);
  const saturate = (x: number) => Math.min(1, Math.max(0, x));
  out[0] = saturate(1.60475 * a0 - .53108 * a1 - .07367 * a2);
  out[1] = saturate(-.10208 * a0 + 1.10813 * a1 - .00605 * a2);
  out[2] = saturate(-.00327 * a0 - .07276 * a1 + 1.07602 * a2);
}

/** toDisplay of skyAtmosphere.wgsl: a linear color as it goes on the screen, into out. */
export function toDisplay(r: number, g: number, b: number, exposure: number, contrast: number, toneMap: boolean, out: number[]): void {
  r = Math.max(r, 0) * exposure;
  g = Math.max(g, 0) * exposure;
  b = Math.max(b, 0) * exposure;
  if (toneMap) {
    acesTonemap(r, g, b, out);
  } else {
    out[0] = r;
    out[1] = g;
    out[2] = b;
  }
  for (let c = 0; c < 3; c++) {
    const x = Math.sqrt(out[c]);
    const t = Math.min(1, Math.max(0, x));
    out[c] = x + (t * t * (3 - 2 * t) - x) * contrast;
  }
}
