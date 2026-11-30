// A tile of the far map, second pass (see FarMap.bake): its texels lit as the deferred shading lights the ground of the
// 3D map, and put on the screen as it does (toDisplay): the color the far map shows, baked. A texel is the average of
// 2 x 2 of the albedo pass. The normal is of the elevation tile: the gradient of its heights at its 4 pixels around the
// texel, bilinear between them (as the 3D ground interpolates its vertex normals). Water is lit with the normal up. The
// light: the sun on the normal, and the open sky (no buildings, no lightmap: its visibility is that of the open sky).
// Further out the light turns neutral (by neutral): a high sun from the north west in a clear sky, whatever the time of
// day, as the 3D map has it at noon (neutralSunLight, neutralSH0 to 8, worked out by FarMap). Between them the light of
// the time of day is brighter (boost: times the exposure), where the fog of the 3D map no longer lightens it.
// Mixed by mapStyle with the map style: the colors of the layers on a map (mapColors of the albedo pass), shaded by
// the hills as on a map, from the north west whatever the time of day. In alpha the borders of the map style (the
// border pass, times mapStyle): not in the color, the composite draws them (farMapComposite.wgsl).
// Needs toneMap.wgsl and skyAtmosphere.wgsl (getSkyLight, toDisplay), with the uniforms and skyBuffer they read.

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
}

struct Uniforms {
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
  skyLight : f32,
  exposure : f32,
  contrast : f32,
  toneMap : f32,
  // the palette index of the ground without a layer
  groundIndex : f32,
  // the elevation tile: the corner of the tile in its pixels, and its pixels per texel of the tile (1, or less when the
  // tile is finer)
  demOffset : vec2<f32>,
  demScale : f32,
  // 0: no elevation tile there (flat)
  demValid : f32,
  // the meters of a pixel of the elevation tile across, over the cos of the latitude: the circumference of the earth
  // over its pixels around the world
  demPixelMeters : f32,
  // the Mercator y of the tile (0 to 1, the world, down) at its top, and per texel: for the latitude of a texel
  mercatorY : f32,
  mercatorYStep : f32,
  // the heights times this
  relief : f32,
  // 0: lit like the 3D map, 1: the map style
  mapStyle : f32,
  // the neutral light: its part, its sun (toward it, and its light), its sky, its exposure and sky light scale
  neutral : f32,
  neutralLightDirection : vec3<f32>,
  neutralSunLight : vec3<f32>,
  neutralSH0 : vec3<f32>,
  neutralSH1 : vec3<f32>,
  neutralSH2 : vec3<f32>,
  neutralSH3 : vec3<f32>,
  neutralSH4 : vec3<f32>,
  neutralSH5 : vec3<f32>,
  neutralSH6 : vec3<f32>,
  neutralSH7 : vec3<f32>,
  neutralSH8 : vec3<f32>,
  neutralExposure : f32,
  neutralSkyLight : f32,
  // the exposure of the light of the time of day times this
  boost : f32,
  // the map style of the land without a layer, as it goes on the screen
  mapGround : vec3<f32>,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var albedoTexture : texture_2d<f32>;
@group(0) @binding(2) var mapTexture : texture_2d<f32>;
// DEM_BORDERED^2 heights in m, row 0 the north border (see farMapWorker.ts)
@group(0) @binding(3) var demTexture : texture_2d<f32>;
@group(0) @binding(4) var<storage, read> materialPalette : array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> skyBuffer : array<vec4<f32>>;
// how much of the color of a country border goes over the texel (farTileBorder.wgsl)
@group(0) @binding(6) var borderTexture : texture_2d<f32>;

const DEM_BORDERED = 258;
// toward the light of the hill shading of the map style: from the north west, 45 degrees up (x east, z south)
const MAP_LIGHT = vec3<f32>(-.5, .7071, -.5);
// how much the hills darken and lighten the map style
const MAP_RELIEF = .6;

// getSkyLight of skyAtmosphere.wgsl, of the neutral sky
fn getNeutralSkyLight(n : vec3<f32>) -> vec3<f32> {
  var c = uniforms.neutralSH0 * .282095;
  c += uniforms.neutralSH1 * (.488603 * n.y);
  c += uniforms.neutralSH2 * (.488603 * n.z);
  c += uniforms.neutralSH3 * (.488603 * n.x);
  c += uniforms.neutralSH4 * (1.092548 * n.x * n.y);
  c += uniforms.neutralSH5 * (1.092548 * n.y * n.z);
  c += uniforms.neutralSH6 * (.315392 * (3. * n.z * n.z - 1.));
  c += uniforms.neutralSH7 * (1.092548 * n.x * n.z);
  c += uniforms.neutralSH8 * (.546274 * (n.x * n.x - n.y * n.y));
  return max(c, vec3(0.));
}

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  return output;
}

fn height(p : vec2<i32>) -> f32 {
  let q = clamp(p, vec2(0), vec2(DEM_BORDERED - 1));
  return textureLoad(demTexture, q, 0).r;
}

// the gradient (dh / dx east, dh / dy south) in pixels at pixel p of the elevation tile (bordered coords)
fn gradient(p : vec2<i32>) -> vec2<f32> {
  let gx = height(p + vec2(1, 0)) - height(p - vec2(1, 0));
  let gy = height(p + vec2(0, 1)) - height(p - vec2(0, 1));
  return vec2(gx, gy) * .5;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let texel = vec2<i32>(input.position.xy);
  // the 2 x 2 of the albedo pass
  var sum = vec4<f32>(0.);
  var map = vec4<f32>(0.);
  var border = 0.;
  for (var k = 0; k < 4; k++) {
    let p = texel * 2 + vec2(k & 1, k >> 1);
    sum += textureLoad(albedoTexture, p, 0);
    map += textureLoad(mapTexture, p, 0);
    border += textureLoad(borderTexture, p, 0).r;
  }
  sum *= .25;
  map *= .25;
  border *= .25;
  let water = map.a;
  let ground = materialPalette[u32(uniforms.groundIndex)].rgb;
  let albedoSample = sum.rgb + ground * (1. - sum.a);
  let albedo = albedoSample * albedoSample;

  var n = vec3<f32>(0., 1., 0.);
  if (uniforms.demValid > 0.) {
    // the texel center in pixels of the elevation tile, from the pixel centers, in the bordered heights
    let q = uniforms.demOffset + (vec2<f32>(texel) + .5) * uniforms.demScale - .5 + 1.;
    let q0 = floor(q);
    let f = q - q0;
    let p = vec2<i32>(q0);
    let g = mix(mix(gradient(p), gradient(p + vec2(1, 0)), f.x), mix(gradient(p + vec2(0, 1)), gradient(p + vec2(1, 1)), f.x), f.y);
    // the latitude of the texel, for the meters of a pixel
    let y = uniforms.mercatorY + (input.position.y) * uniforms.mercatorYStep;
    let lat = atan(sinh(3.14159265 * (1. - 2. * y)));
    let pixelMeters = uniforms.demPixelMeters * cos(lat);
    let slope = g * (uniforms.relief / pixelMeters);
    // x east, z south: the world of the map
    n = normalize(vec3<f32>(-slope.x, 1., -slope.y));
  }
  n = normalize(mix(n, vec3<f32>(0., 1., 0.), water));

  let l = uniforms.lightDirection;
  let c = albedo * (uniforms.sunLight * max(dot(n, l), 0.) + getSkyLight(n) * uniforms.skyLight);
  var lit = toDisplay(c, uniforms.exposure * uniforms.boost, uniforms.contrast, uniforms.toneMap > .5);
  if (uniforms.neutral > 0.) {
    let ln = uniforms.neutralLightDirection;
    let cn = albedo * (uniforms.neutralSunLight * max(dot(n, ln), 0.) + getNeutralSkyLight(n) * uniforms.neutralSkyLight);
    lit = mix(lit, toDisplay(cn, uniforms.neutralExposure, uniforms.contrast, uniforms.toneMap > .5), uniforms.neutral);
  }
  // the map style: its colors (the land where there was no vector tile), the hills shaded as flat is 1
  let mapColor = map.rgb + uniforms.mapGround * (1. - sum.a);
  let shade = mix(1., max(dot(n, MAP_LIGHT), 0.) / MAP_LIGHT.y, MAP_RELIEF);
  let styled = clamp(mapColor * shade, vec3(0.), vec3(1.));
  return vec4<f32>(mix(lit, styled, uniforms.mapStyle), border * uniforms.mapStyle);
}
