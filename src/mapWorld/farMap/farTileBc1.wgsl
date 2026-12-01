// A tile of the far map compressed to BC1 for the atlas (see FarMap.bake): per block of 4 x 4 texels of the shaded tile
// 2 colors (RGB 565) and per texel 2 bits for which of the 4 colors between them it takes (the 2, and 1/3 and 2/3 of
// the way). The 2 colors are the ends of the texels along the axis they spread most along (the principal axis of their
// covariance, by power iteration), drawn in by 1/16 of the span: then the end colors fit the texels near them better.
// Each texel takes the nearest of the 4. Out: per block 2 words as BC1 has them, the blocks row by row.
// Needs the constants of FarMap (FAR_CONSTANTS): TILE_BLOCKS, the blocks of a tile across.

@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks : array<vec2<u32>>;

fn to565(c : vec3<f32>) -> u32 {
  let q = vec3<u32>(round(clamp(c, vec3(0.), vec3(1.)) * vec3(31., 63., 31.)));
  return (q.r << 11u) | (q.g << 5u) | q.b;
}

fn from565(v : u32) -> vec3<f32> {
  return vec3<f32>(f32((v >> 11u) & 31u), f32((v >> 5u) & 63u), f32(v & 31u)) / vec3(31., 63., 31.);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  if (id.x >= TILE_BLOCKS || id.y >= TILE_BLOCKS) {
    return;
  }
  var c : array<vec3<f32>, 16>;
  var mean = vec3<f32>(0.);
  var lo = vec3<f32>(1.);
  var hi = vec3<f32>(0.);
  for (var i = 0u; i < 16u; i++) {
    let p = textureLoad(source, vec2<i32>(id.xy * 4u + vec2(i % 4u, i / 4u)), 0).rgb;
    c[i] = p;
    mean += p;
    lo = min(lo, p);
    hi = max(hi, p);
  }
  mean /= 16.;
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
    blocks[id.y * TILE_BLOCKS + id.x] = vec2<u32>(q0 | (q1 << 16u), 0u);
    return;
  }
  // the first color the larger: the mode of 4 colors (not 3 and transparent)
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
  blocks[id.y * TILE_BLOCKS + id.x] = vec2<u32>(q0 | (q1 << 16u), bits);
}
