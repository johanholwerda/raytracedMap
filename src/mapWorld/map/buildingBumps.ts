import type { VectorTileLayer } from '@mapbox/vector-tile';
import { FeatureRings, readRings } from './tileGeometry';

/*
Takes the buildings out of the ground. Outside the US the elevation tiles (see ElevationService) are surface models
(SRTM and the like): the buildings are in them as bumps, blurred to the resolution of the data. Where there are towers
the bumps are large. In Hong Kong the convention centre in Wan Chai, on reclaimed land a few m above the sea, was a
mound of 47 m, and the towers behind it mounds of 60 to 100 m. The buildings stand on the lowest ground under them (see
partGrounds of worldGeometryCore.ts), so the mounds came up through them, and the roads between them went up and down.

The heights alone can't tell a bump of buildings from a hill: at 30 to 40 m per pixel a block of towers looks like a
steep hill. Every filter of the heights alone that flattened Wan Chai also took 100 to 300 m off the karst towers of Ha
Long Bay, Sugarloaf, the domes of Yosemite and the buttes of the Grand Canyon. So the buildings of the vector tiles say
where, and how much:
 - the ground estimate is a lower envelope of the heights: an opening (erode, then dilate) with a square of radius
   OPEN_RADIUS cells, about 1 km across. It keeps slopes and hollows and cuts what is narrower than the square: the
   bumps of blocks of towers, but also hilltops;
 - the cap is the most the buildings can have raised the ground: the mean height of the buildings over each pixel (the
   height of the buildings times the part of the pixel they cover, buildingVolume), dilated by DILATE cells (the data
   isn't exactly where the map is) and averaged over BLUR cells (the data is blurred), times GAIN;
 - the height comes down to the estimate (plus DH0), by at most the cap.
So the bump of a block of towers goes and a hill with houses on it stays: in Lisbon and Genoa the hilltops came down 10
m, about the height of the houses on them. Without buildings (mountains, the countryside) the heights stay as they are.
In the US the tiles are bare earth (NED), so there is not much to take out. What it can't do: a building in the data
that is gone from the map (the data is from about 2000) stays a bump, and so does one the map is missing.

Without cracks: a grid point on the edge of 2 tiles must get the same height in both. The estimate needs the heights
BUMP_RING cells around the tile, which ElevationService.getTileGrid samples, and the cap needs the buildings a few cells
around it. A vector tile has only 1 cell of buffer, so those come from the neighbour tiles: each pixel's volume comes
from the tile that pixel is in, so both tiles have the same numbers.

Measured on the tiles of Hong Kong (Wan Chai, Central), Lisbon, Genoa, Valparaiso, Rocinha, Wellington, Zermatt,
Sugarloaf, Ha Long Bay, Tokyo, Singapore and Paris.

Pure (no renderer imports): runs in the tile fetch worker.
 */

/** The radius (cells) of the opening of the ground estimate. 16: about 1.1 km across at z14, a block of towers. */
const OPEN_RADIUS = 16;
/** m on top of the estimate. */
const DH0 = 2;
/** The bump of a building, over its mean height: SRTM has the convention centre (30 m in the map) as 45 m. */
const GAIN = 2;
/** The volume is dilated by this many cells... */
const DILATE = 1;
/** ...and averaged over a square of this radius (cells). */
const BLUR = 2;
/** Subsamples per pixel side of buildingVolume. */
const SUB = 4;
/** The height (m) of a building without one, as in buildingHeights of worldGeometryCore.ts. */
const DEFAULT_HEIGHT = 8;

/** The ring (cells) around the grid of a tile that removeBuildingBumps needs, outside the ring of its result. */
export const BUMP_RING = 2 * OPEN_RADIUS;

const rings = new FeatureRings();
let crossings = new Float64Array(1024);
// the highest building on each sample of buildingVolume
let samples = new Float32Array(0);

/**
 * The buildings on each pixel of a tile: the mean height (m) of the surface over the pixel above the ground, which is
 * the height of the buildings times the part of the pixel they cover. cells x cells, row j from the south, i from the
 * west. The pixels are the cells of the height grid (ElevationService.getTileGrid). Null without buildings.
 */
export function buildingVolume(layer: VectorTileLayer | undefined, cells: number): Float32Array | null {
  if (!layer || layer.length === 0) return null;
  const extent = layer.extent || 4096;
  const rows = cells * SUB;
  const step = extent / rows;
  if (samples.length !== rows * rows) samples = new Float32Array(rows * rows);
  else samples.fill(0);
  const starts = new Int32Array(rows + 1), fill = new Int32Array(rows);
  let any = false;
  for (let f = 0; f < layer.length; f++) {
    const feature = layer.feature(f);
    if (feature.type !== 3) continue;
    let top = Number(feature.properties.render_height);
    if (!isFinite(top) || top <= 0) top = DEFAULT_HEIGHT;
    readRings(feature, rings);
    const pts = rings.points;
    // the sample rows (from the north, center y = (r + .5) * step) the rings cross, even-odd: the holes too
    let r0 = rows, r1 = -1;
    starts.fill(0);
    for (let pass = 0; pass < 2; pass++) {
      for (let ring = 0; ring < rings.ringCount; ring++) {
        const s = rings.starts[ring], n = rings.starts[ring + 1] - s;
        for (let e = 0; e < n; e++) {
          const a = (s + e) * 2, b = (s + (e + 1) % n) * 2;
          const py = pts[a + 1], qy = pts[b + 1];
          if (py === qy) continue;
          // the rows with yMin <= center < yMax
          const from = Math.max(0, Math.ceil(Math.min(py, qy) / step - .5));
          const to = Math.min(rows, Math.ceil(Math.max(py, qy) / step - .5));
          if (from >= to) continue;
          if (pass === 0) {
            for (let r = from; r < to; r++) starts[r + 1]++;
            r0 = Math.min(r0, from);
            r1 = Math.max(r1, to);
          } else {
            const px = pts[a], qx = pts[b];
            for (let r = from; r < to; r++) crossings[fill[r]++] = px + ((r + .5) * step - py) * (qx - px) / (qy - py);
          }
        }
      }
      if (r1 < 0) break;
      if (pass === 0) {
        for (let r = 0; r < rows; r++) starts[r + 1] += starts[r];
        for (let r = 0; r < rows; r++) fill[r] = starts[r];
        if (crossings.length < starts[rows]) crossings = new Float64Array(Math.max(starts[rows], crossings.length * 2));
      }
    }
    for (let r = r0; r < r1; r++) {
      const s = starts[r], e = starts[r + 1];
      if (e - s < 2) continue;
      // ascending, by insertion: a few per row
      for (let k = s + 1; k < e; k++) {
        const x = crossings[k];
        let j = k - 1;
        for (; j >= s && crossings[j] > x; j--) crossings[j + 1] = crossings[j];
        crossings[j + 1] = x;
      }
      for (let c = s; c + 1 < e; c += 2) {
        // the sample columns with their center in [x0, x1)
        const from = Math.max(0, Math.ceil(crossings[c] / step - .5));
        const to = Math.min(rows, Math.ceil(crossings[c + 1] / step - .5));
        for (let q = from; q < to; q++) {
          // the parts of a building overlap its outline: the highest
          if (samples[r * rows + q] < top) samples[r * rows + q] = top;
          any = true;
        }
      }
    }
  }
  if (!any) return null;
  const volume = new Float32Array(cells * cells);
  for (let r = 0; r < rows; r++) {
    const row = (cells - 1 - Math.floor(r / SUB)) * cells;
    for (let q = 0; q < rows; q++) volume[row + Math.floor(q / SUB)] += samples[r * rows + q];
  }
  for (let k = 0; k < volume.length; k++) volume[k] /= SUB * SUB;
  return volume;
}

/**
 * The heights of the grid of a tile without the bumps of its buildings, see above. heights: m, side cells + 1 + 2 *
 * (ring + BUMP_RING), row j from the south, from row and column -(ring + BUMP_RING) (the layout of
 * ElevationService.getTileGrid with a wider ring). volumes: the buildingVolume of the tile and its 8 neighbours,
 * volumes[(dy + 1) * 3 + dx + 1] the one dx east and dy north of it. Returns the grid with a ring of ring cells (side
 * cells + 1 + 2 * ring), the heights as they are where there are no buildings around.
 */
export function removeBuildingBumps(heights: Float32Array, cells: number, ring: number, volumes: (Float32Array | null)[]): Float32Array {
  const side = Math.round(Math.sqrt(heights.length));
  const pad = side - cells - 1 - 2 * ring >> 1;
  const outSide = cells + 1 + 2 * ring;
  const out = new Float32Array(outSide * outSide);
  for (let j = 0; j < outSide; j++) {
    for (let i = 0; i < outSide; i++) out[j * outSide + i] = heights[(j + pad) * side + i + pad];
  }
  const cap = bumpCap(cells, ring, volumes);
  if (!cap) return out;
  // the opening: right from OPEN_RADIUS * 2 cells inside the edges on, which is where the result is
  const estimate = windowFilter(windowFilter(heights, side, OPEN_RADIUS, false), side, OPEN_RADIUS, true);
  for (let j = 0; j < outSide; j++) {
    for (let i = 0; i < outSide; i++) {
      const k = j * outSide + i;
      const drop = out[k] - estimate[(j + pad) * side + i + pad] - DH0;
      if (drop > 0 && cap[k] > 0) out[k] -= Math.min(drop, cap[k]);
    }
  }
  return out;
}

/**
 * The most (m) the buildings can have raised the ground at the grid points of a tile with a ring of ring cells (side
 * cells + 1 + 2 * ring, row from the south), see above. Null where it is 0 everywhere.
 */
function bumpCap(cells: number, ring: number, volumes: (Float32Array | null)[]): Float32Array | null {
  if (volumes.every((v) => !v)) return null;
  // the volume at the grid points (the mean of the 4 pixels around each) over the result and DILATE + BLUR around it
  const m = ring + DILATE + BLUR;
  const side = cells + 1 + 2 * m;
  const pixel = (i: number, j: number): number => {
    const tx = Math.floor(i / cells), ty = Math.floor(j / cells);
    const volume = volumes[(ty + 1) * 3 + tx + 1];
    return volume ? volume[(j - ty * cells) * cells + i - tx * cells] : 0;
  };
  const point = new Float32Array(side * side);
  let any = false;
  for (let j = 0; j < side; j++) {
    for (let i = 0; i < side; i++) {
      const pi = i - m, pj = j - m;
      const v = (pixel(pi - 1, pj - 1) + pixel(pi, pj - 1) + pixel(pi - 1, pj) + pixel(pi, pj)) * .25;
      point[j * side + i] = v;
      if (v > 0) any = true;
    }
  }
  if (!any) return null;
  const mean = boxMean(windowFilter(point, side, DILATE, true), side, BLUR);
  const outSide = cells + 1 + 2 * ring;
  const cap = new Float32Array(outSide * outSide);
  for (let j = 0; j < outSide; j++) {
    for (let i = 0; i < outSide; i++) cap[j * outSide + i] = mean[(j + DILATE + BLUR) * side + i + DILATE + BLUR] * GAIN;
  }
  return cap;
}

/**
 * The min (max: the max) of each square of radius r (cells) of a grid side x side, separable, clamped at the edges. Per
 * line van Herk / Gil-Werman: the running min from the start of each block of 2r + 1 and from its end, 3 compares per
 * value whatever r is (the window of 33 compared 33 times: 20 ms per tile).
 */
function windowFilter(src: Float32Array, side: number, r: number, max: boolean): Float32Array {
  const w = 2 * r + 1;
  // the line padded by r with values that never win, to a whole number of blocks
  const length = Math.ceil((side + 2 * r) / w) * w;
  const line = new Float32Array(length), prefix = new Float32Array(length), suffix = new Float32Array(length);
  const none = max ? -Infinity : Infinity;
  const tmp = new Float32Array(src.length), dst = new Float32Array(src.length);
  const pass = (from: Float32Array, to: Float32Array, stride: number, step: number) => {
    for (let l = 0; l < side; l++) {
      const base = l * stride;
      line.fill(none);
      for (let i = 0; i < side; i++) line[i + r] = from[base + i * step];
      for (let b = 0; b < length; b += w) {
        prefix[b] = line[b];
        for (let i = b + 1; i < b + w; i++) prefix[i] = max ? Math.max(prefix[i - 1], line[i]) : Math.min(prefix[i - 1], line[i]);
        suffix[b + w - 1] = line[b + w - 1];
        for (let i = b + w - 2; i >= b; i--) suffix[i] = max ? Math.max(suffix[i + 1], line[i]) : Math.min(suffix[i + 1], line[i]);
      }
      // the window of value i is line[i, i + w): the end of one block and the start of the next
      for (let i = 0; i < side; i++) {
        to[base + i * step] = max ? Math.max(suffix[i], prefix[i + w - 1]) : Math.min(suffix[i], prefix[i + w - 1]);
      }
    }
  };
  pass(src, tmp, side, 1);
  pass(tmp, dst, 1, side);
  return dst;
}

/** The mean of each square of radius r of a grid side x side: right only r cells and more inside the edges. */
function boxMean(src: Float32Array, side: number, r: number): Float32Array {
  const tmp = new Float32Array(src.length), dst = new Float32Array(src.length);
  const n = 2 * r + 1;
  for (let j = 0; j < side; j++) {
    for (let i = r; i < side - r; i++) {
      let v = 0;
      for (let d = -r; d <= r; d++) v += src[j * side + i + d];
      tmp[j * side + i] = v / n;
    }
  }
  for (let j = r; j < side - r; j++) {
    for (let i = 0; i < side; i++) {
      let v = 0;
      for (let d = -r; d <= r; d++) v += tmp[(j + d) * side + i];
      dst[j * side + i] = v / n;
    }
  }
  return dst;
}
