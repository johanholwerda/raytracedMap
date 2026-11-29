import { VectorTile } from '@mapbox/vector-tile';
import { PbfReader } from 'pbf';
import MapProjection from '../../mapWorld/map/MapProjection';
import type { LatLngBounds, TileCoord } from '../../mapWorld/map/geo';
import OpenFreeMapTileService from '../../mapWorld/map/OpenFreeMapTileService';
import { classifyPolygons, readRings, TileFeatures, TileProjector } from '../../mapWorld/map/tileGeometry';
import { triangulate, Triangles } from '../../mapWorld/map/triangulate';
import {
  buildWorldTile, classifyFill, classifyLine, FILL_LAYERS, LINE_LAYERS, WORLD_LAYERS,
} from '../../mapWorld/map/worldGeometryCore';

/**
 * The 8 channels of the distance field textures (2 x rgba): the ground layers of WORLD_LAYERS that share a channel are
 * merged (the union, a min of their distances). water + waterways have the same color, railways is the color of the
 * roads within 1%. urban (off by default) is left out. In the order they stack, lowest first, as WORLD_LAYERS.
 */
export const CHANNELS: { key: string; layers: string[] }[] = [
  { key: 'farmland', layers: ['farmland'] },
  { key: 'sand', layers: ['sand'] },
  { key: 'green', layers: ['green'] },
  { key: 'forest', layers: ['forest'] },
  { key: 'glacier', layers: ['glacier'] },
  { key: 'water', layers: ['water', 'waterways'] },
  { key: 'roads', layers: ['roads', 'railways'] },
  { key: 'paths', layers: ['paths'] },
];

/** The layers the current renderer draws (all but urban, which is off by default), in their order, lowest first. */
export const GEOMETRY_LAYERS = WORLD_LAYERS.filter((l) => l.defaultOn);

export function layerColor(key: string): [number, number, number] {
  const hex = WORLD_LAYERS.find((l) => l.key === key)!.color;
  const n = parseInt(hex.slice(1), 16);
  return [((n >> 16) & 255) / 255, ((n >> 8) & 255) / 255, (n & 255) / 255];
}

/** The shapes of one channel, in meters in the tile frame (x east, y north, from the south west corner of the tile). */
export type ChannelShapes = {
  /** The polygons triangulated: x, y per corner, 3 corners per triangle. */
  fill: Float32Array<ArrayBuffer>;
  /** The edges of the polygons (outer rings and holes), not the ones the clip to the tile made: ax, ay, bx, by each. */
  edges: Float32Array<ArrayBuffer>;
  /** The center lines of the line features, per segment: ax, ay, bx, by, half width. */
  lines: Float32Array<ArrayBuffer>;
};

/** A ground layer as the renderer has it now (buildWorldTile without the terrain): triangles, x, y in the tile frame. */
export type GeometryLayer = { key: string; vertices: Float32Array<ArrayBuffer>; indices: Uint32Array<ArrayBuffer> };

export type TileData = {
  tile: TileCoord;
  /** The tile in meters: the frame starts at its south west corner. */
  width: number;
  height: number;
  channels: ChannelShapes[];
  geometry: GeometryLayer[];
  /** The point to start the view on (the lat/lng the tile was picked by), in the tile frame. */
  focus: [number, number];
};

const service = new OpenFreeMapTileService();

/** Fetches the z14 tile at lat/lng and reads its ground layers both ways: as distance field input and as geometry. */
export async function loadTile(lat: number, lng: number): Promise<TileData> {
  await service.init();
  const tile = service.latLngToTile(lat, lng, 14);
  const res = await fetch(service.tileUrl(tile));
  if (!res.ok) throw new Error(`tile ${service.tileKey(tile)}: ${res.status}`);
  const bytes = new Uint8Array(await res.arrayBuffer());
  const bounds = service.tileBounds(tile);
  return readTile(bytes, tile, bounds, lat, lng);
}

function readTile(bytes: Uint8Array, tile: TileCoord, bounds: LatLngBounds, lat: number, lng: number): TileData {
  const proj = new MapProjection();
  proj.setBounds(bounds);
  const m2n = proj.metersToNorm;
  const projector = new TileProjector(tile, proj);

  // the tile rectangle in map (x, north) units, as the projector maps its corners
  const corners = new Float64Array(4);
  projector.project(new Float64Array([0, 0, 4096, 4096]), 0, 2, 4096, corners, 0);
  const west = corners[0], north = corners[1], east = corners[2], south = corners[3];
  const toX = (x: number) => (x - west) / m2n;
  const toY = (n: number) => (n - south) / m2n;
  const eps = 1e-6;
  const onBorder = (ax: number, ay: number, bx: number, by: number) =>
    (Math.abs(ax - west) < eps && Math.abs(bx - west) < eps) || (Math.abs(ax - east) < eps && Math.abs(bx - east) < eps)
    || (Math.abs(ay - north) < eps && Math.abs(by - north) < eps) || (Math.abs(ay - south) < eps && Math.abs(by - south) < eps);

  const vt = new VectorTile(new PbfReader(bytes));
  const features = new TileFeatures();
  features.projector = projector;
  const rings = features.rings;
  const tris = new Triangles();
  const fill: number[][] = CHANNELS.map(() => []);
  const edges: number[][] = CHANNELS.map(() => []);
  const lines: number[][] = CHANNELS.map(() => []);
  const channelOf = (layerKey: string) => CHANNELS.findIndex((c) => c.layers.includes(layerKey));

  for (const layerName of FILL_LAYERS) {
    const layer = vt.layers[layerName];
    if (!layer) continue;
    const extent = layer.extent || 4096;
    for (let i = 0; i < layer.length; i++) {
      const f = layer.feature(i);
      if (f.type !== 3) continue;
      const cls = classifyFill(layerName, f.properties as Record<string, string | number | boolean>);
      const c = cls ? channelOf(cls.key) : -1;
      if (c < 0) continue;
      readRings(f, rings);
      classifyPolygons(rings);
      for (let p = 0; p < rings.polyCount; p++) {
        if (!features.polygonToMap(p, extent)) continue;
        const poly = features.polygon;
        const d = poly.coords.data, length = poly.coords.length, points = length / 2;
        triangulate(d, length, poly.holes, tris);
        for (let t = 0; t < tris.length; t++) {
          const k = tris.data[t] * 2;
          fill[c].push(toX(d[k]), toY(d[k + 1]));
        }
        for (let r = 0; r < poly.ringStarts.length; r++) {
          const start = poly.ringStarts[r], end = r + 1 < poly.ringStarts.length ? poly.ringStarts[r + 1] : points;
          for (let k = start; k < end; k++) {
            const a = k * 2, b = (k + 1 < end ? k + 1 : start) * 2;
            if (onBorder(d[a], d[a + 1], d[b], d[b + 1])) continue;
            edges[c].push(toX(d[a]), toY(d[a + 1]), toX(d[b]), toY(d[b + 1]));
          }
        }
      }
    }
  }

  for (const layerName of LINE_LAYERS) {
    const layer = vt.layers[layerName];
    if (!layer) continue;
    const extent = layer.extent || 4096;
    for (let i = 0; i < layer.length; i++) {
      const f = layer.feature(i);
      if (f.type !== 2) continue;
      const cls = classifyLine(layerName, f.properties as Record<string, string | number | boolean>);
      const c = cls ? channelOf(cls.key) : -1;
      if (c < 0) continue;
      readRings(f, rings);
      for (let r = 0; r < rings.ringCount; r++) {
        if (rings.ringLength(r) < 2) continue;
        const pieces = features.clipLine(r, extent);
        for (let k = 0; k < pieces; k++) {
          const n = features.projectPiece(k, extent);
          const d = features.line.data;
          for (let s = 0; s + 1 < n; s++) {
            lines[c].push(toX(d[s * 2]), toY(d[s * 2 + 1]), toX(d[s * 2 + 2]), toY(d[s * 2 + 3]), cls!.width * 0.5);
          }
        }
      }
    }
  }

  // the geometry the renderer draws now, flat: (x, layer height, -north) in map units
  const built = buildWorldTile(bytes, tile, bounds, true, false);
  const geometry: GeometryLayer[] = GEOMETRY_LAYERS.map((l) => {
    const layer = built.terrain![l.key];
    const v = layer.vertices, stride = layer.floats;
    const vertices = new Float32Array((v.length / stride) * 2);
    for (let k = 0, o = 0; k < v.length; k += stride, o += 2) {
      vertices[o] = toX(v[k]);
      vertices[o + 1] = toY(-v[k + 2]);
    }
    return { key: l.key, vertices, indices: new Uint32Array(layer.indices) };
  });

  const [fx, fn] = proj.project(lng, lat);
  return {
    tile,
    width: toX(east),
    height: toY(north),
    channels: CHANNELS.map((_, c) => ({
      fill: new Float32Array(fill[c]), edges: new Float32Array(edges[c]), lines: new Float32Array(lines[c]),
    })),
    geometry,
    focus: [toX(fx), toY(fn)],
  };
}
