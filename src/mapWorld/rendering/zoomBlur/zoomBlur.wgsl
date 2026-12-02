// Zoom blur: the motion blur of the camera zooming in or out, see ZoomBlur.ts. Every pixel averages SAMPLES reads along
// the line from the zoom center through it, over the magnification of the shutter time.
// Needs hash.wgsl.

// Not more than 12: the loop is unrolled, and 16 reads came out as dark blue blocks in rows of the screen on Adreno
// (Galaxy S23, Chrome). A loop bound from a uniform kept 16 clean, but a rolled loop costs ~50% more per read there
// (S23, 720x1286: 16 rolled 0.72 ms, 12 unrolled 0.39 ms).
const SAMPLES : u32 = 12u;

struct Uniforms {
  // the uv the image grows from or shrinks to: the point the camera zooms toward
  center : vec2<f32>,
  // ln of the magnification over the shutter time: < 0 zooming in, > 0 zooming out
  scale : f32,
  // added to the blue noise each frame (golden ratio steps), so its pattern doesn't stay put over the moving image
  noiseOffset : f32,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
// the canvas of this frame, copied
@group(0) @binding(1) var texture : texture_2d<f32>;
// 2d blue noise (rg16unorm), see BlueNoiseTexture2D16Bits: its x offsets the samples per pixel
@group(0) @binding(2) var blueNoise : texture_2d<f32>;
@group(0) @binding(3) var textureSampler : sampler;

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
  output.position = vec4<f32>(input.position, 1.0);
  output.uv = input.uv;
  return output;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
  let coord = vec2<u32>(input.position.xy);
  let n = fract(textureLoad(blueNoise, coord % textureDimensions(blueNoise), 0).x + uniforms.noiseOffset);

  // A point at offset d from the center is at d * exp(scale * t) at time t of the shutter (the screen scales by
  // 1 / distance): the samples are spread evenly over t in [-.5, .5), all of them shifted by the noise of the pixel, which
  // turns the steps of the samples into fine noise.
  let d = input.uv - uniforms.center;
  var sum = vec3<f32>(0.0);
  for (var i = 0u; i < SAMPLES; i++) {
    let t = (f32(i) + n) / f32(SAMPLES) - 0.5;
    sum += textureSampleLevel(texture, textureSampler, uniforms.center + d * exp(uniforms.scale * t), 0.0).rgb;
  }
  return vec4<f32>(dither(sum / f32(SAMPLES), coord), 1.0);
}

// The last pass onto the 8 bit canvas: the average of SAMPLES reads of it has finer steps than 8 bits, which would band
// again. Triangle noise of 1 step of 255 each way, as the tilt-shift composite dithers.
fn dither(c : vec3<f32>, coord : vec2<u32>) -> vec3<f32> {
  let r = hash22uf(coord);
  return saturate(c + (r.x + r.y - 1.0) / 255.0);
}
