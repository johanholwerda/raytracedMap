import { VectorTile } from '@mapbox/vector-tile';
import { PbfReader } from 'pbf';
import decodePngRgba8 from 'webGPU-framework/utils/image/decodePngRgba8';
import { classifyPolygons, readRings, TileFeatures, type TileProjector } from '../map/tileGeometry';
import { triangulate, Triangles } from '../map/triangulate';
import { classifyFill, classifyLine, FILL_LAYERS, LINE_LAYERS, WORLD_LAYER_KEYS, type Props } from '../map/worldGeometryCore';
import { terrariumUrl } from '../map/terrariumUrl';
import { fetchCounted, setNetReporter, type NetSnapshot } from '../debug/netStats';

/*
The far map's worker (see FarMap): what a tile of the far map is baked from, off the main thread. Fetches and builds,
several jobs at once (the fetches are what they wait for).

- vector: an OpenMapTiles tile (OpenFreeMap) as flat triangles in tile units (0 to 1, y down), x, y and the layer per
  vertex, the layers bottom first: a quad over the tile (GROUND_LAYER), WORLD_LAYER_KEYS, then the roofs of the
  buildings (ROOF_LAYER). The same classes as the 3D map (classifyFill, classifyLine of worldGeometryCore.ts), the lines
  as ribbons of their width in meters. Not draped on the ground: from above the heights don't matter. And apart from
  those the borders of the countries and the states (not the ones at sea), for the map style only: ribbons
  BORDER_TEXELS wide at the level of the tile, the layer BORDER_COUNTRY or BORDER_STATE.
- dem: a terrarium elevation tile (the same source as ElevationService) as heights in m, with a border of 1 pixel from
  its neighbours, for the normals at its edges.
 */

/** The layer of the roofs: after the ground layers. */
export const ROOF_LAYER = WORLD_LAYER_KEYS.length;
/** The quad under the layers: the ground without one. */
export const GROUND_LAYER = ROOF_LAYER + 1;
/** The layers of the borders, in their own mesh. */
export const BORDER_COUNTRY = 0;
export const BORDER_STATE = 1;
// the width of a border in texels of the tile (TILE_TEXELS across), by its layer, and the zoom the states start at
const BORDER_TEXELS = [2.4, 1.3];
const STATE_BORDER_ZOOM_MIN = 4;
const TILE_TEXELS = 256;
/** The pixels of an elevation tile across. */
export const DEM_SIZE = 256;
/** The heights of a dem job across: the tile and a pixel of its neighbours on each side. */
export const DEM_BORDERED = DEM_SIZE + 2;

// decoded elevation tiles kept (256 KB each): a tile and its 8 neighbours, for the tiles in view at 2 zoom levels
const DEM_CACHE_MAX = 96;
const EARTH_CIRCUMFERENCE_M = 40075016.686;

export type FarWorkerRequest =
  | { type: 'vector'; id: number; url: string; z: number; x: number; y: number; buildings: boolean }
  | { type: 'dem'; id: number; z: number; x: number; y: number };

/**
 * What a job took in the worker, for the overlay: ms to fetch its data (a dem job: its tile and the 8 around it, those
 * in the cache at once), ms to build from it, and the bytes of the vector tile (0 for a dem job).
 */
export type FarJobTimes = { fetchMs: number; buildMs: number; bytes: number };

/**
 * vector: vertices x, y, layer (floats), triangles in layer order; the borders the same. empty: the server has no tile
 * there.
 * dem: DEM_BORDERED^2 heights (m, row 0 the north border), null where there is no elevation tile (the sea).
 */
export type FarWorkerReply =
  | { id: number; type: 'vector'; vertices: Float32Array; indices: Uint32Array; borderVertices: Float32Array; borderIndices: Uint32Array; empty: boolean; times: FarJobTimes }
  | { id: number; type: 'dem'; heights: Float32Array | null; times: FarJobTimes }
  | { id: number; type: 'error'; error: string };
/** A reply, or the counts of the fetches of the worker (see netStats.ts). */
export type FarWorkerMessage = FarWorkerReply | { type: 'net'; net: NetSnapshot };

type WorkerCtx = {
  onmessage: ((e: MessageEvent<FarWorkerRequest>) => void) | null;
  postMessage(message: FarWorkerMessage, transfer?: Transferable[]): void;
};
const ctx = self as unknown as WorkerCtx;
setNetReporter((net) => ctx.postMessage({ type: 'net', net }));

// --- vector tiles ----------------------------------------------------------------

/** Tile units to 0..1 (x right, y down): what TileFeatures projects with instead of the map projection. */
const unitProjector = {
  project(src: Float64Array, from: number, n: number, extent: number, dst: Float64Array, to: number): void {
    const s = 1 / extent;
    for (let k = 0; k < n * 2; k++) dst[to + k] = src[from + k] * s;
  },
} as unknown as TileProjector;

/** The triangles of one layer: points x, y and indices into them. */
class LayerMesh {
  public points: number[] = [];
  public indices: number[] = [];
}

/** A quad per segment of the line, its ends pushed out by half the width (square caps: no gaps at the bends). */
function addRibbon(out: LayerMesh, line: Float64Array, n: number, halfW: number): void {
  for (let i = 0; i + 1 < n; i++) {
    const ax = line[i * 2], ay = line[i * 2 + 1], bx = line[i * 2 + 2], by = line[i * 2 + 3];
    const len = Math.hypot(bx - ax, by - ay);
    if (len === 0) continue;
    const dx = (bx - ax) / len * halfW, dy = (by - ay) / len * halfW;
    const first = out.points.length / 2;
    out.points.push(ax - dx - dy, ay - dy + dx, ax - dx + dy, ay - dy - dx, bx + dx + dy, by + dy - dx, bx + dx - dy, by + dy + dx);
    out.indices.push(first, first + 1, first + 2, first, first + 2, first + 3);
  }
}

const features = new TileFeatures();
features.projector = unitProjector;
const triangles = new Triangles();

/** The meshes of LayerMesh (in the order of the array, the index the layer) as vertices x, y, layer and triangles. */
function pack(layers: LayerMesh[], order: number[]): { vertices: Float32Array; indices: Uint32Array } {
  let vertexCount = 0, indexCount = 0;
  for (const l of layers) {
    vertexCount += l.points.length / 2;
    indexCount += l.indices.length;
  }
  const vertices = new Float32Array(vertexCount * 3);
  const indices = new Uint32Array(indexCount);
  let v = 0, o = 0;
  for (const layer of order) {
    const l = layers[layer];
    const first = v;
    for (let k = 0; k < l.points.length; k += 2) {
      vertices[v * 3] = l.points[k];
      vertices[v * 3 + 1] = l.points[k + 1];
      vertices[v * 3 + 2] = layer;
      v++;
    }
    for (const index of l.indices) indices[o++] = first + index;
  }
  return { vertices, indices };
}

function buildVector(bytes: Uint8Array, z: number, y: number, buildings: boolean):
  { vertices: Float32Array; indices: Uint32Array; borderVertices: Float32Array; borderIndices: Uint32Array } {
  const vt = new VectorTile(new PbfReader(bytes));
  const layers: LayerMesh[] = [];
  for (let i = 0; i <= GROUND_LAYER; i++) layers.push(new LayerMesh());
  const ground = layers[GROUND_LAYER];
  ground.points.push(0, 0, 1, 0, 1, 1, 0, 1);
  ground.indices.push(0, 1, 2, 0, 2, 3);
  const layerIndex = new Map(WORLD_LAYER_KEYS.map((key, i) => [key, i]));
  const rings = features.rings;

  const addPolygons = (out: LayerMesh, extent: number) => {
    classifyPolygons(rings);
    for (let p = 0; p < rings.polyCount; p++) {
      if (!features.polygonToMap(p, extent)) continue;
      const poly = features.polygon;
      const coords = poly.coords.data, length = poly.coords.length;
      triangulate(coords, length, poly.holes, triangles);
      if (triangles.length === 0) continue;
      const first = out.points.length / 2;
      for (let k = 0; k < length; k++) out.points.push(coords[k]);
      for (let t = 0; t < triangles.length; t++) out.indices.push(first + triangles.data[t]);
    }
  };

  for (const name of FILL_LAYERS) {
    const layer = vt.layers[name];
    if (!layer) continue;
    const extent = layer.extent || 4096;
    for (let i = 0; i < layer.length; i++) {
      const f = layer.feature(i);
      if (f.type !== 3) continue;
      const c = classifyFill(name, f.properties as Props);
      if (!c) continue;
      readRings(f, rings);
      addPolygons(layers[layerIndex.get(c.key)!], extent);
    }
  }

  // the width of the lines in tile units: meters over the size of the tile at its middle
  const n = Math.pow(2, z);
  const midLat = Math.atan(Math.sinh(Math.PI * (1 - 2 * (y + .5) / n)));
  const tileMeters = EARTH_CIRCUMFERENCE_M * Math.cos(midLat) / n;
  for (const name of LINE_LAYERS) {
    const layer = vt.layers[name];
    if (!layer) continue;
    const extent = layer.extent || 4096;
    for (let i = 0; i < layer.length; i++) {
      const f = layer.feature(i);
      if (f.type !== 2) continue;
      const c = classifyLine(name, f.properties as Props);
      if (!c) continue;
      const out = layers[layerIndex.get(c.key)!];
      const halfW = c.width * .5 / tileMeters;
      readRings(f, rings);
      for (let r = 0; r < rings.ringCount; r++) {
        if (rings.ringLength(r) < 2) continue;
        const pieces = features.clipLine(r, extent);
        for (let k = 0; k < pieces; k++) {
          const count = features.projectPiece(k, extent);
          addRibbon(out, features.line.data, count, halfW);
        }
      }
    }
  }

  const building = buildings ? vt.layers.building : undefined;
  if (building) {
    const extent = building.extent || 4096;
    for (let i = 0; i < building.length; i++) {
      const f = building.feature(i);
      if (f.type !== 3) continue;
      readRings(f, rings);
      addPolygons(layers[ROOF_LAYER], extent);
    }
  }

  // the borders: states under the countries
  const borders = [new LayerMesh(), new LayerMesh()];
  const boundary = vt.layers.boundary;
  if (boundary) {
    const extent = boundary.extent || 4096;
    for (let i = 0; i < boundary.length; i++) {
      const f = boundary.feature(i);
      if (f.type !== 2) continue;
      const p = f.properties as Props;
      if (Number(p.maritime) === 1) continue;
      const level = Number(p.admin_level);
      const layer = level === 2 ? BORDER_COUNTRY : level === 4 && z >= STATE_BORDER_ZOOM_MIN ? BORDER_STATE : -1;
      if (layer < 0) continue;
      const halfW = BORDER_TEXELS[layer] * .5 / TILE_TEXELS;
      readRings(f, rings);
      for (let r = 0; r < rings.ringCount; r++) {
        if (rings.ringLength(r) < 2) continue;
        // not clipped to the tile: a ribbon cut at the edge of the tile would end short of the next tile's
        const s = rings.ringStart(r), n = rings.ringLength(r);
        const line = new Float64Array(n * 2);
        for (let k = 0; k < n * 2; k++) line[k] = rings.points[s * 2 + k] / extent;
        addRibbon(borders[layer], line, n, halfW);
      }
    }
  }

  const order = [GROUND_LAYER];
  for (let i = 0; i <= ROOF_LAYER; i++) order.push(i);
  const packed = pack(layers, order);
  const border = pack(borders, [BORDER_STATE, BORDER_COUNTRY]);
  return { ...packed, borderVertices: border.vertices, borderIndices: border.indices };
}

async function vectorJob(job: Extract<FarWorkerRequest, { type: 'vector' }>): Promise<void> {
  const start = performance.now();
  const data = await fetchCounted('globeTiles', job.url, [204, 404]);
  const fetched = performance.now();
  const bytes = new Uint8Array(data ?? new ArrayBuffer(0));
  if (bytes.length === 0) {
    ctx.postMessage({ id: job.id, type: 'vector', vertices: new Float32Array(0), indices: new Uint32Array(0),
      borderVertices: new Float32Array(0), borderIndices: new Uint32Array(0), empty: true,
      times: { fetchMs: fetched - start, buildMs: 0, bytes: 0 } });
    return;
  }
  const { vertices, indices, borderVertices, borderIndices } = buildVector(bytes, job.z, job.y, job.buildings);
  const times = { fetchMs: fetched - start, buildMs: performance.now() - fetched, bytes: bytes.length };
  ctx.postMessage({ id: job.id, type: 'vector', vertices, indices, borderVertices, borderIndices, empty: false, times },
    [vertices.buffer, indices.buffer, borderVertices.buffer, borderIndices.buffer]);
}

// --- elevation -----------------------------------------------------------------

// by z/x/y, LRU: a hit moves the key to the end
const demCache = new Map<string, Promise<Float32Array | null>>();

/** The heights (m, at least 0: the sea is flat) of the terrarium tile, null where there is none. Cached. */
function loadDem(z: number, x: number, y: number): Promise<Float32Array | null> {
  const key = `${z}/${x}/${y}`;
  const cached = demCache.get(key);
  if (cached) {
    demCache.delete(key);
    demCache.set(key, cached);
    return cached;
  }
  const promise = (async () => {
    const data = await fetchCounted('globeElevation', terrariumUrl(z, x, y), [403, 404]);
    if (!data) return null;
    const png = await decodePngRgba8(data);
    if (png.width !== DEM_SIZE || png.height !== DEM_SIZE) throw new Error(`elevation tile ${key} is ${png.width} x ${png.height}`);
    const heights = new Float32Array(DEM_SIZE * DEM_SIZE);
    const d = png.data;
    for (let i = 0; i < heights.length; i++) heights[i] = Math.max(d[i * 4] * 256 + d[i * 4 + 1] + d[i * 4 + 2] / 256 - 32768, 0);
    return heights;
  })();
  demCache.set(key, promise);
  // a network error: asked for again by the next job
  promise.catch(() => { if (demCache.get(key) === promise) demCache.delete(key); });
  while (demCache.size > DEM_CACHE_MAX) demCache.delete(demCache.keys().next().value as string);
  return promise;
}

async function demJob(job: Extract<FarWorkerRequest, { type: 'dem' }>): Promise<void> {
  const start = performance.now();
  const n = 1 << job.z;
  const wrap = (x: number) => ((x % n) + n) % n;
  // the tile and its 8 neighbours, by (dy + 1) * 3 + dx + 1: none past the poles
  const tiles = await Promise.all([-1, 0, 1].flatMap((dy) => [-1, 0, 1].map((dx) => {
    const y = job.y + dy;
    return y < 0 || y >= n ? Promise.resolve(null) : loadDem(job.z, wrap(job.x + dx), y);
  })));
  const fetched = performance.now();
  const center = tiles[4];
  if (!center) {
    ctx.postMessage({ id: job.id, type: 'dem', heights: null, times: { fetchMs: fetched - start, buildMs: 0, bytes: 0 } });
    return;
  }
  const out = new Float32Array(DEM_BORDERED * DEM_BORDERED);
  for (let j = 0; j < DEM_BORDERED; j++) {
    for (let i = 0; i < DEM_BORDERED; i++) {
      // the pixel of the tile around, in tile pixels from the corner of the center one
      let px = i - 1, py = j - 1;
      const tx = px < 0 ? 0 : px >= DEM_SIZE ? 2 : 1;
      const ty = py < 0 ? 0 : py >= DEM_SIZE ? 2 : 1;
      let tile = tiles[ty * 3 + tx];
      if (tile) {
        px -= (tx - 1) * DEM_SIZE;
        py -= (ty - 1) * DEM_SIZE;
      } else {
        // past the pole, or no neighbour: the edge of the center tile
        tile = center;
        px = Math.min(Math.max(px, 0), DEM_SIZE - 1);
        py = Math.min(Math.max(py, 0), DEM_SIZE - 1);
      }
      out[j * DEM_BORDERED + i] = tile[py * DEM_SIZE + px];
    }
  }
  const times = { fetchMs: fetched - start, buildMs: performance.now() - fetched, bytes: 0 };
  ctx.postMessage({ id: job.id, type: 'dem', heights: out, times }, [out.buffer]);
}

ctx.onmessage = (e: MessageEvent<FarWorkerRequest>) => {
  const job = e.data;
  const run = job.type === 'vector' ? vectorJob(job) : demJob(job);
  run.catch((err) => ctx.postMessage({ id: job.id, type: 'error', error: String(err?.message ?? err) }));
};
