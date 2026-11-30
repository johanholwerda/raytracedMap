// A tile of the far map compressed to BC3 for the atlas (see FarMap.bake): per block of 4 x 4 texels of the shaded tile
// first its alpha (the borders, see farTileShade.wgsl): the highest and the lowest value (8 bits each) and per texel
// 3 bits for which of the 8 values between them it takes (the 2, and 1 to 6 sevenths of the way), the nearest. Then
// its colors as BC1 has them: 2 colors (RGB 565) and per texel 2 bits for which of the 4 colors between them it takes
// (the 2, and 1/3 and 2/3 of the way). The 2 colors are the ends of the texels along the axis they spread most along
// (the principal axis of their covariance, by power iteration), drawn in by 1/16 of the span: then the end colors fit
// the texels near them better. Each texel takes the nearest of the 4. Out: per block 4 words as BC3 has them, the
// blocks row by row.

@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks : array<vec4<u32>>;

// the blocks of a tile across (256 texels / 4)
const BLOCKS = 64u;

fn to565(c : vec3<f32>) -> u32 {
  let q = vec3<u32>(round(clamp(c, vec3(0.), vec3(1.)) * vec3(31., 63., 31.)));
  return (q.r << 11u) | (q.g << 5u) | q.b;
}

fn from565(v : u32) -> vec3<f32> {
  return vec3<f32>(f32((v >> 11u) & 31u), f32((v >> 5u) & 63u), f32(v & 31u)) / vec3(31., 63., 31.);
}

// The alpha half of a block, its 2 words: the 2 ends (the first the larger: the mode of 8 values, not 6 and 0 and 1),
// then the 48 bits of the texels, texel 0 lowest
fn alphaBlock(a : array<f32, 16>) -> vec2<u32> {
  var lo = 1.;
  var hi = 0.;
  for (var i = 0u; i < 16u; i++) {
    lo = min(lo, a[i]);
    hi = max(hi, a[i]);
  }
  let a0 = u32(round(clamp(hi, 0., 1.) * 255.));
  let a1 = u32(round(clamp(lo, 0., 1.) * 255.));
  if (a0 == a1) {
    // one value: every texel the first
    return vec2<u32>(a0 | (a1 << 8u), 0u);
  }
  // the 8 values: 0 the first end, 1 the second, 2 to 7 from the first toward the second
  var values : array<f32, 8>;
  values[0] = f32(a0);
  values[1] = f32(a1);
  for (var j = 2u; j < 8u; j++) {
    values[j] = (f32(8u - j) * f32(a0) + f32(j - 1u) * f32(a1)) / 7.;
  }
  // the bits of the texels: the first 16 in the top of the first word, the other 32 in the second
  var low = 0u;
  var high = 0u;
  for (var i = 0u; i < 16u; i++) {
    let v = a[i] * 255.;
    var best = 0u;
    var bestD = 1e9;
    for (var j = 0u; j < 8u; j++) {
      let d = abs(v - values[j]);
      if (d < bestD) {
        bestD = d;
        best = j;
      }
    }
    let bit = i * 3u;
    if (bit + 3u <= 16u) {
      low |= best << bit;
    } else if (bit >= 16u) {
      high |= best << (bit - 16u);
    } else {
      // texel 5: bit 15 to 17
      low |= (best & 1u) << 15u;
      high |= best >> 1u;
    }
  }
  return vec2<u32>(a0 | (a1 << 8u) | (low << 16u), high);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  if (id.x >= BLOCKS || id.y >= BLOCKS) {
    return;
  }
  var c : array<vec3<f32>, 16>;
  var alpha : array<f32, 16>;
  var mean = vec3<f32>(0.);
  var lo = vec3<f32>(1.);
  var hi = vec3<f32>(0.);
  for (var i = 0u; i < 16u; i++) {
    let texel = textureLoad(source, vec2<i32>(id.xy * 4u + vec2(i % 4u, i / 4u)), 0);
    let p = texel.rgb;
    c[i] = p;
    alpha[i] = texel.a;
    mean += p;
    lo = min(lo, p);
    hi = max(hi, p);
  }
  mean /= 16.;
  let a = alphaBlock(alpha);
  // the covariance (symmetric: 6 of it)
  var xx = 0.; var xy = 0.; var xz = 0.; var yy = 0.; var yz = 0.; var zz = 0.;
  for (var i = 0u; i < 16u; i++) {
    let d = c[i] - mean;
    xx += d.x * d.x; xy += d.x * d.y; xz += d.x * d.z;
    yy += d.y * d.y; yz += d.y * d.z; zz += d.z * d.z;
  }
  // its main axis, from the diagonal of the bounds
  var axis = hi - lo;
  for (var k = 0; k < 4; k++) {
    axis = vec3(xx * axis.x + xy * axis.y + xz * axis.z, xy * axis.x + yy * axis.y + yz * axis.z, xz * axis.x + yz * axis.y + zz * axis.z);
    let l = length(axis);
    axis = select(vec3(.57735), axis / l, l > 1e-12);
  }
  var tMin = 1e9;
  var tMax = -1e9;
  for (var i = 0u; i < 16u; i++) {
    let t = dot(c[i] - mean, axis);
    tMin = min(tMin, t);
    tMax = max(tMax, t);
  }
  let inset = (tMax - tMin) / 16.;
  var q0 = to565(mean + axis * (tMax - inset));
  var q1 = to565(mean + axis * (tMin + inset));
  if (q0 == q1) {
    // one color: every texel the first
    blocks[id.y * BLOCKS + id.x] = vec4<u32>(a, q0 | (q1 << 16u), 0u);
    return;
  }
  // the first color the larger (in BC3 the mode of 4 colors whatever the order, as BC1 has it then)
  if (q0 < q1) {
    let q = q0;
    q0 = q1;
    q1 = q;
  }
  let p0 = from565(q0);
  let p1 = from565(q1);
  let palette = array<vec3<f32>, 4>(p0, p1, (p0 * 2. + p1) / 3., (p0 + p1 * 2.) / 3.);
  var bits = 0u;
  for (var i = 0u; i < 16u; i++) {
    var best = 0u;
    var bestD = 1e9;
    for (var j = 0u; j < 4u; j++) {
      let d = c[i] - palette[j];
      let dd = dot(d, d);
      if (dd < bestD) {
        bestD = dd;
        best = j;
      }
    }
    bits |= best << (i * 2u);
  }
  blocks[id.y * BLOCKS + id.x] = vec4<u32>(a, q0 | (q1 << 16u), bits);
}
