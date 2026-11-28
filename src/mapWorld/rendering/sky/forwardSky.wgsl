// The sky behind the map of the forward quality (ForwardPath): drawn over the whole target before the map, as the
// deferred shading draws it where the gBuffer is empty (getSky of deferredShading.wgsl), with the disc of the sun.
// Needs cameraRay.wgsl, toneMap.wgsl and skyAtmosphere.wgsl

struct Uniforms {
  inverseProjection : mat4x4<f32>,
  inverseView : mat4x4<f32>,
  cameraPosition : vec3<f32>,
  lightDirection : vec3<f32>,
  sunLight : vec3<f32>,
  // the light of the sky in spherical harmonics, see getSkyLight of skyAtmosphere.wgsl (MapSky)
  skySH0 : vec3<f32>,
  skySH1 : vec3<f32>,
  skySH2 : vec3<f32>,
  skySH3 : vec3<f32>,
  skySH4 : vec3<f32>,
  skySH5 : vec3<f32>,
  skySH6 : vec3<f32>,
  skySH7 : vec3<f32>,
  skySH8 : vec3<f32>,
  sunSize : f32,
  exposure : f32,
  contrast : f32,
};

override TONE_MAP : bool = true;

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var<storage, read> skyBuffer : array<vec4<f32>>;

struct VertexInput {
  @location(0) position : vec3<f32>,
  @location(1) uv : vec2<f32>,
}

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  @location(0) uv : vec2<f32>,
}

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
  output.position = vec4<f32>(input.position, 1.);
  output.uv = input.uv;
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let rd = getRay(input.uv * 2. - 1.);
  // below the horizon: the end of the fog
  if (rd.y <= 0.) {
    return vec4(getSkyFogColor(rd), 1.);
  }
  let c = getSkyRadiance(rd) + uniforms.sunLight * (getSunDisc(rd, uniforms.sunSize) * SUN_DISC_BRIGHTNESS);
  return vec4(toDisplay(c, uniforms.exposure, uniforms.contrast, TONE_MAP), 1.);
}
