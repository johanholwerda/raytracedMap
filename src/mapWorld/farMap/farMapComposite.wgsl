// The far map on the screen (see FarMap.draw): the globe, a sphere of the radius of the earth touching the plane of the
// 3D map at the pivot (see farMapCoords.ts), in the frame of the pivot: x east, y up, z south. The ray of a pixel hits
// it, the hit is a lat / lng, a point of the tile pyramid. Its level follows the size of the pixel there (as
// FarMap.selectTiles picks the tiles): the 2 levels around it are looked up in the hash table of the tiles in the atlas
// and mixed, each falling back to its nearest ancestor in the atlas. Missed rays see space, with the air of the earth
// around the globe; on the globe the air hazes its rim (atmosphere).
// Everything relative to the pivot: the hit, its lat / lng and its tile against the pivot's, with formulas that keep
// small differences small (at the levels of the band a texel is under a meter, a 1e-7 of the earth).
// The distance fog of the 3D map over it (getFog of deferredShading.wgsl, without the end at viewDistanceMax), times
// fogStrength: all of it in the band, where the 2 maps have to match.
// Each tile has 2 looks, in 2 atlases at the same slot: lit like the 3D map (linear light, put on the screen here with
// toDisplay and the boost), and the map style. Mixed by mapStyle, the zoom of the view: the same in every tile,
// whatever their levels.
// Where the 3D map under it has no surface (holes: its gBuffer, the tiles not loaded there yet) it shows the sky at the
// horizon, a flat haze with a sharp edge along the tiles: there the far map is drawn whole, in place of the 3D map,
// with the fog the 3D map would have had there (getFog of deferredShading.wgsl, with the end at viewDistanceMax),
// mixed by fade with its own.
// Out: the color with alpha fade (1 in the holes), blended over the 3D map in the band.
// Needs toneMap.wgsl and skyAtmosphere.wgsl (getSkyFogColor, toDisplay), with the uniforms and skyBuffer they read,
// farLightEncoding.wgsl, and the constants of FarMap (FAR_CONSTANTS): TILE_TEXELS, LEVEL_MAX, HASH_SIZE, HASH_PROBES
// and EARTH_CIRCUMFERENCE_M.

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
}

struct Uniforms {
  resolution : vec2<f32>,
  // the camera: its axes, the tangent of half its vertical field of view, its aspect, and the eye relative to the pivot
  cameraRight : vec3<f32>,
  cameraUp : vec3<f32>,
  cameraForward : vec3<f32>,
  tanHalfFov : f32,
  aspect : f32,
  eye : vec3<f32>,
  // the globe in world units, and the latitude of the pivot (radians)
  radius : f32,
  pivotLat : f32,
  // the pivot in tiles of LEVEL_MAX: the whole tiles (exact in an f32) and the part of one
  pivotTile : vec2<f32>,
  pivotTileFraction : vec2<f32>,
  metersPerUnit : f32,
  // the radians of a pixel (for the pixel budget), and log2 of the pixels a texel may cover (see FarMap.levelAt)
  pixelAngle : f32,
  lodBias : f32,
  fade : f32,
  // 0: lit like the 3D map, 1: the map style
  mapStyle : f32,
  // the exposure of the lit tiles times this (see FarMap.boost), and how they go on the screen: the contrast and the
  // tone mapping (1: on) of toDisplay
  boost : f32,
  displayContrast : f32,
  displayToneMap : f32,
  // the slots of the atlas per row, and the atlas size in texels
  slotsPerRow : f32,
  atlasSize : vec2<f32>,
  spaceColor : vec3<f32>,
  northPoleColor : vec3<f32>,
  southPoleColor : vec3<f32>,
  // the haze of the air on the globe and the glow around it, 0 to 1 (none near the ground)
  atmosphere : f32,
  // 1: the edges of the tiles drawn
  debugTiles : f32,
  // the fog per world unit of horizontal distance from the camera (the distanceFog param), and the part of it drawn
  distanceFog : f32,
  fogStrength : f32,
  // the viewDistanceMax param of the 3D map, where its fog ends (0: not set)
  viewDistanceMax : f32,
  // 1: gBufferTexture is the 3D map's under the far map
  holes : f32,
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
// the tiles in the atlas (FarMap.writeHash): per entry the level + 1 (0: empty), x, y and the slot
@group(0) @binding(3) var<storage, read> tiles : array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> skyBuffer : array<vec4<f32>>;
// the map style of the tiles, at the slots of atlas
@group(0) @binding(5) var styleAtlas : texture_2d<f32>;
// the 3D map's gBuffer, x 0 (SURFACE_NONE) where it has no surface (see mapGBufferPacking.wgsl)
@group(0) @binding(6) var gBufferTexture : texture_2d<u32>;

const PI = 3.14159265;
// the air: its color, and the height (in radii) the glow around the globe fades over
const AIR_COLOR = vec3<f32>(.42, .64, 1.);
const AIR_HEIGHT = .03;
// The part of the step from a level to the next at either end where only one of them is drawn (as the "brilinear"
// filtering of GPU drivers): the coarser one while its texels are up to 2^.2 = 1.15 pixels, the finer one once its
// texels are 2^-.2 = .87 pixels and more (in between they go from 1.15 to 2 and from .5 to .87). Then 40% of the pixels
// look up and sample one level, not 2
const LEVEL_BLEND_EDGE = .2;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  return output;
}

fn hashTile(z : u32, x : u32, y : u32) -> u32 {
  return (x * 73856093u) ^ (y * 19349663u) ^ ((z + 1u) * 83492791u);
}

// the slot of tile z/x/y in the atlas, -1 where it isn't
fn findTile(z : u32, x : u32, y : u32) -> i32 {
  var i = hashTile(z, x, y) & (HASH_SIZE - 1u);
  for (var probe = 0u; probe < HASH_PROBES; probe++) {
    let t = tiles[i];
    if (t.x == 0u) {
      return -1;
    }
    if (t.x == z + 1u && t.y == x && t.z == y) {
      return i32(t.w);
    }
    i = (i + 1u) & (HASH_SIZE - 1u);
  }
  return -1;
}

// The color at the point a (whole tiles of LEVEL_MAX, x wrapped) + f (the part of a tile) at the level, or of its
// nearest ancestor in the atlas down to the level minLevel; alpha 0 where none is
fn sampleLevel(level : i32, minLevel : i32, a : vec2<i32>, f : vec2<f32>) -> vec4<f32> {
  for (var z = level; z >= minLevel; z--) {
    let shift = u32(LEVEL_MAX - z);
    let tile = a >> vec2(shift);
    let slot = findTile(u32(z), u32(tile.x), u32(tile.y));
    if (slot < 0) {
      continue;
    }
    // the place in the tile, from the whole tiles of LEVEL_MAX in it and the part
    let inTile = (vec2<f32>(a - (tile << vec2(shift))) + f) / f32(1u << shift);
    let corner = vec2<f32>(f32(u32(slot) % u32(uniforms.slotsPerRow)), f32(u32(slot) / u32(uniforms.slotsPerRow))) * TILE_TEXELS;
    // inside the slot: the filter doesn't reach into the next one
    let texel = corner + clamp(inTile * TILE_TEXELS, vec2(.5), vec2(TILE_TEXELS - .5));
    let uv = texel / uniforms.atlasSize;
    // the linear light of the tile (see farLightEncoding.wgsl) on the screen as the 3D map puts it there; not in the
    // map style only (zoomed out far), mix leaves none of it there
    var c = vec3<f32>(0.);
    if (uniforms.mapStyle < 1.) {
      let light = decodeLight(textureSampleLevel(atlas, atlasSampler, uv, 0.).rgb);
      c = toDisplay(light, uniforms.boost, uniforms.displayContrast, uniforms.displayToneMap > .5);
    }
    if (uniforms.mapStyle > 0.) {
      c = mix(c, textureSampleLevel(styleAtlas, atlasSampler, uv, 0.).rgb, uniforms.mapStyle);
    }
    if (uniforms.debugTiles > 0.) {
      let edge = min(min(inTile.x, inTile.y), min(1. - inTile.x, 1. - inTile.y)) * TILE_TEXELS;
      c = select(c, mix(c, vec3(1., 0., 0.), .7), edge < 1.5);
    }
    return vec4(c, 1.);
  }
  return vec4(0.);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let ndc = vec2(input.position.x / uniforms.resolution.x * 2. - 1., 1. - input.position.y / uniforms.resolution.y * 2.);
  let rd = normalize(uniforms.cameraForward + uniforms.cameraRight * (ndc.x * uniforms.tanHalfFov * uniforms.aspect) +
    uniforms.cameraUp * (ndc.y * uniforms.tanHalfFov));
  let r = uniforms.radius;
  let eye = uniforms.eye;
  // the eye relative to the center of the globe, (0, -r, 0): b and c of the quadratic, c without its 2 large terms
  let oc = eye + vec3(0., r, 0.);
  let b = dot(oc, rd);
  let c = dot(eye.xz, eye.xz) + eye.y * (eye.y + 2. * r);
  let disc = b * b - c;
  if (b >= 0. || disc < 0.) {
    // space, and the glow of the air where the ray passes close over the globe
    let closest = sqrt(max(dot(oc, oc) - b * b, 0.)) - r;
    let glow = exp(-max(closest, 0.) / (r * AIR_HEIGHT)) * uniforms.atmosphere;
    return vec4<f32>(mix(uniforms.spaceColor, AIR_COLOR, glow), uniforms.fade);
  }
  let t = c / (-b + sqrt(disc));
  let hit = eye + rd * t;
  // the direction of the hit from the center, in the frame of the pivot (x east, y up, z south)
  let n = normalize(hit + vec3(0., r, 0.));
  // its turn north from the pivot in the pivot's meridian, and east off that meridian: small, and kept so
  let alpha = atan2(-n.z, n.y);
  let beta = asin(clamp(n.x, -1., 1.));
  let lat0 = uniforms.pivotLat;
  let lat1 = lat0 + alpha;
  // sin(lat) = cos(beta) sin(lat1): for a small beta the difference to lat1 as its series, but not near or past a
  // pole (lat1 over 90 degrees is the far side of it, the series would keep it there: a strip of pole color along the
  // meridian opposite the pivot's). Else in full, with the cosine kept apart, which holds near the poles where an asin
  // of the sine loses the digits
  var dLat = alpha - tan(lat1) * beta * beta * .5;
  if (abs(beta) > .01 || abs(lat1) > 1.4) {
    let cb = cos(beta);
    let cl = cos(lat1);
    dLat = atan2(cb * sin(lat1), sqrt(cb * cb * cl * cl + sin(beta) * sin(beta))) - lat0;
  }
  let lat = lat0 + dLat;
  let dLng = atan2(n.x, n.y * cos(lat0) + n.z * sin(lat0));
  // the Mercator y apart: psi(lat) - psi(lat0) = asinh((sin lat - sin lat0) / (cos lat cos lat0)), the sines apart as
  // 2 cos(mean) sin(half the difference)
  let dPsi = asinh(2. * cos(lat0 + dLat * .5) * sin(dLat * .5) / max(cos(lat) * cos(lat0), 1e-6));

  var color : vec3<f32>;
  // the tiles of LEVEL_MAX from the pivot
  let q = uniforms.pivotTileFraction + vec2(dLng, -dPsi) / (2. * PI) * f32(1u << u32(LEVEL_MAX));
  let qi = vec2<i32>(floor(q));
  var a = vec2<i32>(uniforms.pivotTile) + qi;
  let f = q - vec2<f32>(qi);
  let rows = 1 << u32(LEVEL_MAX);
  if (a.y < 0 || a.y >= rows) {
    // past the Mercator tiles: the poles
    color = select(uniforms.southPoleColor, uniforms.northPoleColor, a.y < 0);
  } else {
    a.x = a.x & (rows - 1);
    // the level whose texels are the pixel here (see FarMap.levelAt), the 2 around it mixed
    let texelMeters = t * uniforms.pixelAngle * uniforms.metersPerUnit * exp2(uniforms.lodBias);
    let level = clamp(log2(EARTH_CIRCUMFERENCE_M * cos(lat) / (TILE_TEXELS * texelMeters)), 0., f32(LEVEL_MAX));
    let l0 = min(i32(floor(level)), LEVEL_MAX - 1);
    // the 2 levels mixed only in the middle of the step between them (LEVEL_BLEND_EDGE): near either end one is looked
    // up and sampled, not both
    let blend = clamp((level - f32(l0) - LEVEL_BLEND_EDGE) / (1. - 2. * LEVEL_BLEND_EDGE), 0., 1.);
    // the finer level only from its own tile: the nearest ancestor it would fall back to is the one of c0
    var c1 = vec4<f32>(0.);
    if (blend > 0.) {
      c1 = sampleLevel(l0 + 1, l0 + 1, a, f);
    }
    // the coarser one also where the finer isn't baked
    var c0 = vec4<f32>(0.);
    if (blend < 1. || c1.a == 0.) {
      c0 = sampleLevel(l0, 0, a, f);
    }
    if (c1.a == 0.) {
      color = select(uniforms.spaceColor, c0.rgb, c0.a > 0.);
    } else if (c0.a == 0.) {
      color = c1.rgb;
    } else {
      color = mix(c0.rgb, c1.rgb, blend);
    }
  }
  // the air over the rim of the globe, more the more slant the view through it
  let mu = clamp(dot(n, -rd), 0., 1.);
  color = mix(color, AIR_COLOR, uniforms.atmosphere * pow(1. - mu, 3.) * .85);
  // the fog of the 3D map in the band
  let d = length(hit.xz - eye.xz);
  let haze = 1. - exp(-d * uniforms.distanceFog);
  var fog = haze * uniforms.fogStrength;
  // in a hole of the 3D map, drawn whole: with the fog of the 3D map there (its end at viewDistanceMax) as the fade
  // leaves it, the far map's own as the fade takes over
  var opacity = uniforms.fade;
  if (uniforms.holes > 0.) {
    let size = vec2<f32>(textureDimensions(gBufferTexture));
    let coord = vec2<u32>(min(input.position.xy * size / uniforms.resolution, size - 1.));
    if (textureLoad(gBufferTexture, coord, 0).x == 0u) {
      let end = select(1., 1. - smoothstep(.7 * uniforms.viewDistanceMax, uniforms.viewDistanceMax, d), uniforms.viewDistanceMax > 0.);
      fog = mix(1. - (1. - haze) * end, fog, uniforms.fade);
      opacity = 1.;
    }
  }
  color = mix(color, getSkyFogColor(rd), fog);
  // debug: the holes of the 3D map magenta
  if (uniforms.debugTiles > 0. && uniforms.holes > 0. && opacity == 1. && uniforms.fade < 1.) {
    color = mix(color, vec3(1., 0., 1.), .4);
  }
  return vec4<f32>(color, opacity);
}
