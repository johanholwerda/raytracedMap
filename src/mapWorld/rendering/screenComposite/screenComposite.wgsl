// The last pass of the frame onto the 8 bit canvas, see ScreenComposite.ts. By MODE: the 3D map through the tilt-shift
// (tiltShift.wgsl), the far map (farMapComposite.wgsl), or both, the far map mixed over the 3D map with its fade (in
// the band, see farMapCoords.ts). The mix is of the full precision colors, and the triangle noise goes on once, at the
// end.
// Needs hash.wgsl, toneMap.wgsl, skyAtmosphere.wgsl, farLightEncoding.wgsl, the constants of FarMap (FAR_CONSTANTS),
// tiltShift.wgsl and farMapComposite.wgsl. Their bindings: tiltShift.wgsl group 1, farMapComposite.wgsl group 2.

// ScreenMode of ScreenComposite.ts
const MODE_MAP_3D = 0u;
const MODE_COMPOSITE = 1u;
const MODE_FAR_MAP = 2u;
override MODE : u32 = 0;

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  @location(0) uv : vec2<f32>,
}

struct Uniforms {
  // the canvas in pixels
  resolution : vec2<f32>,

  // --- the tilt-shift (TiltShift.prepare)
  // the gaussian sigmas of blur0..3 in pixels, ascending. 0 for a level that was skipped, its texture is the source
  sigmas : vec4<f32>,
  // the sigma of blur4, the largest
  sigma4 : f32,
  // the sigma in pixels at the top and bottom edge of the screen (|ndc y| = 1). 0: no blur, the sharp image only
  slope : f32,
  // HALF_RES: a pixel position times this is the uv of the blurs, 1 / (2 * their size). They are an exact 2:1
  // rectangle of the image from the top left (an odd last row/column falls off), see TiltShift.prepare
  blurTexel : vec2<f32>,

  // --- the far map (FarMap.prepareComposite, bindComposite, setShading)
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

  // --- the sky (MapSky.bind), for skyAtmosphere.wgsl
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

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.0);
  output.uv = input.uv;
  return output;
}

// Triangle noise of 1 step of 255 each way (the sum of 2 uniforms): breaks up the banding of the smooth gradients (the
// sky, the fog, the blurs, the air of the globe), and its error doesn't depend on the color
fn dither(c : vec3<f32>, coord : vec2<u32>) -> vec3<f32> {
  let r = hash22uf(coord);
  return saturate(c + (r.x + r.y - 1.0) / 255.0);
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let position = input.position.xy;
  var color : vec3<f32>;
  // only the far map has one: blended over the views of the 3D map that don't come through here (ScreenComposite.draw)
  var alpha = 1.0;
  if (MODE == MODE_MAP_3D) {
    color = tiltShift(position, input.uv);
  } else if (MODE == MODE_FAR_MAP) {
    let farColor = farMap(position);
    color = farColor.rgb;
    alpha = saturate(farColor.a);
  } else {
    let farColor = farMap(position);
    color = farColor.rgb;
    // where the far map covers the 3D map (fade 1, its holes) the tilt-shift isn't read
    if (farColor.a < 1.0) {
      color = mix(tiltShift(position, input.uv), farColor.rgb, farColor.a);
    }
  }
  return vec4<f32>(dither(color, vec2<u32>(position)), alpha);
}
