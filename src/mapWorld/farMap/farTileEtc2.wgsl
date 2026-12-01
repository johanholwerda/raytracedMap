// A tile of the far map compressed to ETC2 (RGB8) for the atlas where the device has no BC1 (phones, see FarMap.bake):
// per block of 4 x 4 texels of the shaded tile 64 bits, as one of the modes ETC2 has, the one of the least error:
// - ETC1 (individual and differential): 2 halves (2 x 4 or 4 x 2, the flip) of a base color each (RGB 444 each, or
//   RGB 555 and the second within -4 to 3 of the first) plus per texel one of 4 gray offsets of a table of 8. The base
//   is the mean of the half, the table the one of the least error.
// - T and H: 2 colors (RGB 444) and a distance: T the first and the second, plus and minus the distance; H both plus
//   and minus. The colors are the means of the 2 groups of the texels (2-means from the ends along the axis they
//   spread most along, as farTileBc1.wgsl), the distance the one of the least error.
// - planar: 3 colors (RGB 676) at the corners of a plane: the least squares fit of the texels, for the smooth light of
//   the hills.
// Each texel takes the nearest of its colors. The error: the sum of the squares of the RGB (0 to 255) of the texels.
// Out: per block the 2 words as the bytes of ETC2 (bit 63 first), the blocks row by row.
// Needs the constants of FarMap (FAR_CONSTANTS): TILE_BLOCKS, the blocks of a tile across.

@group(0) @binding(0) var source : texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> blocks : array<vec2<u32>>;

// the texels of the block, 0 to 255, row by row
var<private> c : array<vec3<f32>, 16>;
// the 4 colors of a block in T or H
var<private> pal : array<vec3<f32>, 4>;

// the error (the sum of the squares over the 16 texels and RGB) under which a block takes the plane without trying
// ETC1 (rms 1), and over which T and H are tried (rms 3): fewer modes tried, see the cost in FarMap
const PLANE_ENOUGH = 16.;
const TH_FROM = 432.;

// ETC1: the offsets of the tables (a, b)
const TABLES = array<vec2<f32>, 8>(vec2(2., 8.), vec2(5., 17.), vec2(9., 29.), vec2(13., 42.), vec2(18., 60.),
  vec2(24., 80.), vec2(33., 106.), vec2(47., 183.));
// T and H: the distances
const DISTANCES = array<f32, 8>(3., 6., 11., 16., 23., 32., 41., 64.);

fn offsets(table : u32) -> vec2<f32> {
  return TABLES[table];
}

// ETC1: the offset of a texel, by the table and its index (a, b, -a, -b)
fn modifier(table : u32, j : u32) -> f32 {
  let m = offsets(table);
  return select(m.x, m.y, (j & 1u) == 1u) * select(1., -1., j >= 2u);
}

fn thDistance(i : u32) -> f32 {
  return DISTANCES[i];
}

// the bits of the index j (0 to 3) of texel i (row by row) in the low word: ETC2 has them by column, the high bits of
// the 16 in the upper half
fn indexBits(i : u32, j : u32) -> u32 {
  let p = (i & 3u) * 4u + (i >> 2u);
  return ((j >> 1u) << (p + 16u)) | ((j & 1u) << p);
}

// ETC1: texel k (0 to 7) of half s, row by row: flip 0 the halves side by side (2 x 4), 1 one above the other (4 x 2)
fn halfTexel(flip : u32, s : u32, k : u32) -> u32 {
  if (flip == 0u) {
    return (k >> 1u) * 4u + s * 2u + (k & 1u);
  }
  return (s * 2u + (k >> 2u)) * 4u + (k & 3u);
}

fn halfOffsetIndex(p : vec3<f32>, base : vec3<f32>, table : u32) -> vec2<f32> {
  var best = 1e30;
  var bestJ = 0u;
  for (var j = 0u; j < 4u; j++) {
    let d = p - clamp(base + modifier(table, j), vec3(0.), vec3(255.));
    let dd = dot(d, d);
    if (dd < best) {
      best = dd;
      bestJ = j;
    }
  }
  return vec2(best, f32(bestJ));
}

// ETC1: the table of the least error of a half with the base color: (the error, the table). The table by the error
// without the clamp to 0 to 255, in scalars: with the offset m on every channel a texel d from the base is off by
// |d|² - 2 m (d.r + d.g + d.b) + 3 m², the sign of m that of the sum. The error then of that table, with the clamp.
fn fitHalf(base : vec3<f32>, flip : u32, s : u32) -> vec2<f32> {
  var sums : array<f32, 8>;
  var squares : array<f32, 8>;
  for (var k = 0u; k < 8u; k++) {
    let d = c[halfTexel(flip, s, k)] - base;
    sums[k] = abs(d.x + d.y + d.z);
    squares[k] = dot(d, d);
  }
  var best = 1e30;
  var bestTable = 0u;
  for (var t = 0u; t < 8u; t++) {
    let m = offsets(t);
    let m3 = 3. * m * m;
    var e = 0.;
    for (var k = 0u; k < 8u; k++) {
      e += squares[k] + min(m3.x - 2. * m.x * sums[k], m3.y - 2. * m.y * sums[k]);
    }
    if (e < best) {
      best = e;
      bestTable = t;
    }
  }
  var e = 0.;
  for (var k = 0u; k < 8u; k++) {
    e += halfOffsetIndex(c[halfTexel(flip, s, k)], base, bestTable).x;
  }
  return vec2(e, f32(bestTable));
}

fn halfIndices(base : vec3<f32>, table : u32, flip : u32, s : u32) -> u32 {
  var bits = 0u;
  for (var k = 0u; k < 8u; k++) {
    let i = halfTexel(flip, s, k);
    bits |= indexBits(i, u32(halfOffsetIndex(c[i], base, table).y));
  }
  return bits;
}

// ETC1: the base of a half that fits its texels best with the offsets they take from the base and table: the mean of
// the texels less their offsets (not counting the clamp to 0 to 255)
fn refineHalf(base : vec3<f32>, table : u32, flip : u32, s : u32) -> vec3<f32> {
  var sum = vec3<f32>(0.);
  for (var k = 0u; k < 8u; k++) {
    let p = c[halfTexel(flip, s, k)];
    sum += p - modifier(table, u32(halfOffsetIndex(p, base, table).y));
  }
  return sum / 8.;
}

fn paletteIndex(p : vec3<f32>) -> vec2<f32> {
  var best = 1e30;
  var bestJ = 0u;
  for (var j = 0u; j < 4u; j++) {
    let d = p - pal[j];
    let dd = dot(d, d);
    if (dd < best) {
      best = dd;
      bestJ = j;
    }
  }
  return vec2(best, f32(bestJ));
}

// T and H: the error of the block with the colors of pal
fn fitPalette() -> f32 {
  var e = 0.;
  for (var i = 0u; i < 16u; i++) {
    e += paletteIndex(c[i]).x;
  }
  return e;
}

fn paletteIndices() -> u32 {
  var bits = 0u;
  for (var i = 0u; i < 16u; i++) {
    bits |= indexBits(i, u32(paletteIndex(c[i]).y));
  }
  return bits;
}

fn plus(c : vec3<f32>, d : f32) -> vec3<f32> {
  return clamp(c + d, vec3(0.), vec3(255.));
}

// planar: RGB 676
fn quantize676(c : vec3<f32>) -> vec3<f32> {
  return clamp(round(c * vec3(63., 127., 63.) / 255.), vec3(0.), vec3(63., 127., 63.));
}

fn expand676(q : vec3<f32>) -> vec3<f32> {
  return vec3(q.r * 4. + floor(q.r / 16.), q.g * 2. + floor(q.g / 64.), q.b * 4. + floor(q.b / 16.));
}

fn byteSwap(v : u32) -> u32 {
  return (v << 24u) | ((v & 0xff00u) << 8u) | ((v >> 8u) & 0xff00u) | (v >> 24u);
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) id : vec3<u32>) {
  if (id.x >= TILE_BLOCKS || id.y >= TILE_BLOCKS) {
    return;
  }
  var mean = vec3<f32>(0.);
  for (var i = 0u; i < 16u; i++) {
    c[i] = round(textureLoad(source, vec2<i32>(id.xy * 4u + vec2(i % 4u, i / 4u)), 0).rgb * 255.);
    mean += c[i];
  }
  mean /= 16.;

  // the high word (bits 63 to 32) and the low word of the mode of the least error so far
  var bestError = 1e30;
  var hi = 0u;
  var lo = 0u;

  // --- planar: the plane of the least squares, c = o + x (h - o) / 4 + y (v - o) / 4
  {
    var sx = vec3<f32>(0.);
    var sy = vec3<f32>(0.);
    for (var i = 0u; i < 16u; i++) {
      sx += c[i] * (f32(i & 3u) - 1.5);
      sy += c[i] * (f32(i >> 2u) - 1.5);
    }
    // per texel: the sum of the squares of x - 1.5 is 20
    let dx = sx / 20.;
    let dy = sy / 20.;
    let o = mean - 1.5 * (dx + dy);
    let qo = quantize676(o);
    let qh = quantize676(o + 4. * dx);
    let qv = quantize676(o + 4. * dy);
    let eo = expand676(qo);
    let eh = expand676(qh);
    let ev = expand676(qv);
    var e = 0.;
    for (var i = 0u; i < 16u; i++) {
      let x = f32(i & 3u);
      let y = f32(i >> 2u);
      let p = clamp(floor((x * (eh - eo) + y * (ev - eo) + 4. * eo + 2.) / 4.), vec3(0.), vec3(255.));
      let d = c[i] - p;
      e += dot(d, d);
    }
    if (e < bestError) {
      bestError = e;
      let o = vec3<u32>(qo);
      let h = vec3<u32>(qh);
      let v = vec3<u32>(qv);
      hi = (o.r << 25u) | ((o.g >> 6u) << 24u) | ((o.g & 63u) << 17u) | ((o.b >> 5u) << 16u) | (((o.b >> 3u) & 3u) << 11u) |
        ((o.b & 7u) << 7u) | ((h.r >> 1u) << 2u) | 2u | (h.r & 1u);
      // read as differential: R and G must not overflow (bit 63 and 55: the sign of their delta), B must
      hi |= (((o.r >> 1u) & 1u) << 31u) | (((o.g >> 1u) & 1u) << 23u);
      hi |= select(7u << 13u, 1u << 10u, ((o.b >> 3u) & 3u) + ((o.b >> 1u) & 3u) < 4u);
      lo = (h.g << 25u) | (h.b << 19u) | (v.r << 13u) | (v.g << 6u) | v.b;
    }
  }

  // --- ETC1, unless the plane is all but exact
  if (bestError > PLANE_ENOUGH) {
    for (var flip = 0u; flip < 2u; flip++) {
      var a0 = vec3<f32>(0.);
      var a1 = vec3<f32>(0.);
      for (var k = 0u; k < 8u; k++) {
        a0 += c[halfTexel(flip, 0u, k)];
        a1 += c[halfTexel(flip, 1u, k)];
      }
      a0 /= 8.;
      a1 /= 8.;
      let start0 = a0;
      let start1 = a1;
      // differential: RGB 555, the second within -4 to 3 of the first. From the means of the halves, then once more from
      // the bases that fit the texels best with the offsets they took (see refineHalf)
      var clamped = false;
      for (var step = 0u; step < 2u; step++) {
        let d0 = clamp(round(a0 * 31. / 255.), vec3(0.), vec3(31.));
        let free1 = clamp(round(a1 * 31. / 255.), vec3(0.), vec3(31.));
        let d1 = clamp(free1, d0 - 4., d0 + 3.);
        clamped = clamped || any(d1 != free1);
        let b0 = d0 * 8. + floor(d0 / 4.);
        let b1 = d1 * 8. + floor(d1 / 4.);
        let g0 = fitHalf(b0, flip, 0u);
        let g1 = fitHalf(b1, flip, 1u);
        let t0 = u32(g0.y);
        let t1 = u32(g1.y);
        if (g0.x + g1.x < bestError) {
          bestError = g0.x + g1.x;
          let q0 = vec3<u32>(d0);
          let dq = bitcast<vec3<u32>>(vec3<i32>(d1) - vec3<i32>(d0)) & vec3(7u);
          hi = (q0.r << 27u) | (dq.r << 24u) | (q0.g << 19u) | (dq.g << 16u) | (q0.b << 11u) | (dq.b << 8u) | (t0 << 5u) |
            (t1 << 2u) | 2u | flip;
          lo = halfIndices(b0, t0, flip, 0u) | halfIndices(b1, t1, flip, 1u);
        }
        a0 = refineHalf(b0, t0, flip, 0u);
        a1 = refineHalf(b1, t1, flip, 1u);
      }
      // individual: RGB 444 each, coarser: only for halves too far apart for differential
      if (clamped) {
        a0 = start0;
        a1 = start1;
        for (var step = 0u; step < 2u; step++) {
          let i0 = clamp(round(a0 / 17.), vec3(0.), vec3(15.));
          let i1 = clamp(round(a1 / 17.), vec3(0.), vec3(15.));
          let f0 = fitHalf(i0 * 17., flip, 0u);
          let f1 = fitHalf(i1 * 17., flip, 1u);
          let t0 = u32(f0.y);
          let t1 = u32(f1.y);
          if (f0.x + f1.x < bestError) {
            bestError = f0.x + f1.x;
            let q0 = vec3<u32>(i0);
            let q1 = vec3<u32>(i1);
            hi = (q0.r << 28u) | (q1.r << 24u) | (q0.g << 20u) | (q1.g << 16u) | (q0.b << 12u) | (q1.b << 8u) | (t0 << 5u) |
              (t1 << 2u) | flip;
            lo = halfIndices(i0 * 17., t0, flip, 0u) | halfIndices(i1 * 17., t1, flip, 1u);
          }
          a0 = refineHalf(i0 * 17., t0, flip, 0u);
          a1 = refineHalf(i1 * 17., t1, flip, 1u);
        }
      }
    }
  }

  // --- T and H: the 2 groups of texels
  var xx = 0.; var xy = 0.; var xz = 0.; var yy = 0.; var yz = 0.; var zz = 0.;
  var lower = vec3<f32>(255.);
  var upper = vec3<f32>(0.);
  for (var i = 0u; i < 16u; i++) {
    let d = c[i] - mean;
    xx += d.x * d.x; xy += d.x * d.y; xz += d.x * d.z;
    yy += d.y * d.y; yz += d.y * d.z; zz += d.z * d.z;
    lower = min(lower, c[i]);
    upper = max(upper, c[i]);
  }
  var axis = upper - lower;
  for (var k = 0; k < 4; k++) {
    axis = vec3(xx * axis.x + xy * axis.y + xz * axis.z, xy * axis.x + yy * axis.y + yz * axis.z, xz * axis.x + yz * axis.y + zz * axis.z);
    let l = length(axis);
    axis = select(vec3(.57735), axis / l, l > 1e-12);
  }
  // from the texels at the ends of the axis
  var tMin = 1e9;
  var tMax = -1e9;
  var ca = mean;
  var cb = mean;
  for (var i = 0u; i < 16u; i++) {
    let t = dot(c[i] - mean, axis);
    if (t < tMin) {
      tMin = t;
      ca = c[i];
    }
    if (t > tMax) {
      tMax = t;
      cb = c[i];
    }
  }
  if (bestError > TH_FROM && any(ca != cb)) {
    // 2-means
    for (var k = 0; k < 3; k++) {
      var sa = vec3<f32>(0.);
      var sb = vec3<f32>(0.);
      var na = 0.;
      var nb = 0.;
      for (var i = 0u; i < 16u; i++) {
        let da = c[i] - ca;
        let db = c[i] - cb;
        if (dot(da, da) <= dot(db, db)) {
          sa += c[i];
          na += 1.;
        } else {
          sb += c[i];
          nb += 1.;
        }
      }
      ca = sa / max(na, 1.);
      cb = sb / max(nb, 1.);
    }
    let qa = clamp(round(ca / 17.), vec3(0.), vec3(15.));
    let qb = clamp(round(cb / 17.), vec3(0.), vec3(15.));

    // per texel: the square of its distance to either color and the sum of the differences: off by
    // |p - c|² - 2 d |sum| + 3 d² from the color plus or minus the distance d (without the clamp, as fitHalf). The
    // distance by that, then the error of the block with the clamp
    var squareA : array<f32, 16>;
    var sumA : array<f32, 16>;
    var squareB : array<f32, 16>;
    var sumB : array<f32, 16>;
    for (var i = 0u; i < 16u; i++) {
      let da = c[i] - qa * 17.;
      let db = c[i] - qb * 17.;
      squareA[i] = dot(da, da);
      sumA[i] = abs(da.x + da.y + da.z);
      squareB[i] = dot(db, db);
      sumB[i] = abs(db.x + db.y + db.z);
    }

    // H: both colors plus and minus the distance
    let ua = vec3<u32>(qa);
    let ub = vec3<u32>(qb);
    let keyA = (ua.r << 8u) | (ua.g << 4u) | ua.b;
    let keyB = (ub.r << 8u) | (ub.g << 4u) | ub.b;
    if (keyA != keyB) {
      var best = 1e30;
      var bestD = 0u;
      for (var di = 0u; di < 8u; di++) {
        let d = thDistance(di);
        var e = 0.;
        for (var i = 0u; i < 16u; i++) {
          e += min(squareA[i] - 2. * d * sumA[i], squareB[i] - 2. * d * sumB[i]);
        }
        e += 48. * d * d;
        if (e < best) {
          best = e;
          bestD = di;
        }
      }
      // the lowest bit of the distance: whether the first color is the larger (as 12 bits)
      let swap = (keyA >= keyB) != ((bestD & 1u) == 1u);
      let q1 = select(ua, ub, swap);
      let q2 = select(ub, ua, swap);
      let d = thDistance(bestD);
      pal[0] = plus(vec3<f32>(q1) * 17., d);
      pal[1] = plus(vec3<f32>(q1) * 17., -d);
      pal[2] = plus(vec3<f32>(q2) * 17., d);
      pal[3] = plus(vec3<f32>(q2) * 17., -d);
      let e = fitPalette();
      if (e < bestError) {
        bestError = e;
        hi = (q1.r << 27u) | ((q1.g >> 1u) << 24u) | ((q1.g & 1u) << 20u) | ((q1.b >> 3u) << 19u) | (((q1.b >> 1u) & 3u) << 16u) |
          ((q1.b & 1u) << 15u) | (q2.r << 11u) | ((q2.g >> 1u) << 8u) | ((q2.g & 1u) << 7u) | (q2.b << 3u) | ((bestD >> 2u) << 2u) | 2u |
          ((bestD >> 1u) & 1u);
        // read as differential: R must not overflow (bit 63: the sign of its delta), G must
        hi |= (q1.g >> 3u) << 31u;
        hi |= select(7u << 21u, 1u << 18u, (((q1.g & 1u) << 1u) | (q1.b >> 3u)) + ((q1.b >> 1u) & 3u) < 4u);
        lo = paletteIndices();
      }
    }

    // T: one color, the other also plus and minus the distance: either way round
    var best = 1e30;
    var bestD = 0u;
    var bestSwap = false;
    for (var di = 0u; di < 8u; di++) {
      let d = thDistance(di);
      let d3 = 3. * d * d;
      var e0 = 0.;
      var e1 = 0.;
      for (var i = 0u; i < 16u; i++) {
        let both = min(squareA[i], squareB[i]);
        e0 += min(both, squareB[i] - 2. * d * sumB[i] + d3);
        e1 += min(both, squareA[i] - 2. * d * sumA[i] + d3);
      }
      if (e0 < best) {
        best = e0;
        bestD = di;
        bestSwap = false;
      }
      if (e1 < best) {
        best = e1;
        bestD = di;
        bestSwap = true;
      }
    }
    let q1 = select(ua, ub, bestSwap);
    let q2 = select(ub, ua, bestSwap);
    let d = thDistance(bestD);
    pal[0] = vec3<f32>(q1) * 17.;
    pal[1] = plus(vec3<f32>(q2) * 17., d);
    pal[2] = vec3<f32>(q2) * 17.;
    pal[3] = plus(vec3<f32>(q2) * 17., -d);
    let e = fitPalette();
    if (e < bestError) {
      bestError = e;
      hi = ((q1.r >> 2u) << 27u) | ((q1.r & 3u) << 24u) | (q1.g << 20u) | (q1.b << 16u) | (q2.r << 12u) | (q2.g << 8u) | (q2.b << 4u) |
        ((bestD >> 1u) << 2u) | 2u | (bestD & 1u);
      // read as differential: R must overflow
      hi |= select(7u << 29u, 1u << 26u, (q1.r >> 2u) + (q1.r & 3u) < 4u);
      lo = paletteIndices();
    }
  }

  blocks[id.y * TILE_BLOCKS + id.x] = vec2<u32>(byteSwap(hi), byteSwap(lo));
}
