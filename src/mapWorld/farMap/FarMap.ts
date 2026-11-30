import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import Texture2D from 'webGPU-framework/renderer/texture/Texture2D';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Mesh from 'webGPU-framework/renderer/mesh/Mesh';
import Color from 'webGPU-framework/renderer/math/Color';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import Vector4 from 'webGPU-framework/renderer/math/Vector4';
import type MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import { isMobile } from 'webGPU-framework/renderer/utils/Browser';
import toneMap from 'webGPU-framework/shaders/toneMap.wgsl?raw';
import skyAtmosphere from '../rendering/sky/skyAtmosphere.wgsl?raw';
import type MapSky from '../rendering/sky/MapSky';
import type MapProjection from '../map/MapProjection';
import type OpenFreeMapTileService from '../map/OpenFreeMapTileService';
import { mercatorScale, worldToMercator } from './farMapCoords';
import FarMapWorkers from './FarMapWorkers';
import { DEM_BORDERED, DEM_SIZE, GROUND_LAYER, ROOF_LAYER } from './farMapWorker';
import { WORLD_LAYER_KEYS } from '../map/worldGeometryCore';
import albedoShader from './farTileAlbedo.wgsl?raw';
import borderShader from './farTileBorder.wgsl?raw';
import shadeShader from './farTileShade.wgsl?raw';
import compositeShader from './farMapComposite.wgsl?raw';

/** The texels of a tile across. The same as the pixels of an elevation tile: a tile at a zoom of the data is 1 to 1. */
const TILE_TEXELS = 256;
/** The finest level of the pyramid: the vector tiles end at VECTOR_ZOOM_MAX, the finer levels bake parts of those. */
const LEVEL_MAX = 17;
const VECTOR_ZOOM_MAX = 14;
// the levels the vector tiles have buildings in (OpenMapTiles), drawn as roofs. Below them the urban areas are drawn
// whatever their param, or the cities would be gone from the map
const BUILDINGS_ZOOM_MIN = 13;
// The elevation tiles: those of the level up to the one the 3D map is built on (ElevationService's ELEVATION_ZOOM)
const DEM_ZOOM_MAX = 12;
/** The levels always wanted: the whole world at a few tiles, under everything that isn't loaded yet. */
const BASE_LEVEL_MAX = 2;
// The atlas: slots of TILE_TEXELS. 512 (128 MB) on desktop, 256 on phones
const ATLAS_WIDTH = isMobile() ? 4096 : 8192;
const ATLAS_HEIGHT = 4096;
// The pixels the level of detail is chosen for at most: a larger screen gets texels of more than a pixel. The tiles in
// view are about 4.4 times its pixels over the texels of a tile (the finer level at up to 2 x 2 texels a pixel, and the
// coarser one), which have to fit the atlas with room to spare
const PIXEL_BUDGET = isMobile() ? 1280 * 720 : 2560 * 1440;
// the part of the slots the tiles in view may take: the rest keeps tiles out of view, and the base levels
const VIEW_SLOTS = .75;
// a level's grid in tiles at most, see updateGrids
const GRID_MAX = 64;
// the jobs of the workers under way at most, and the tiles baked per frame at most
const IN_FLIGHT_MAX = 16;
const BAKES_PER_FRAME = 8;
// the vector tiles (meshes) and elevation tiles (textures) kept at most
const VECTOR_CACHE_MAX = 64;
const DEM_CACHE_MAX = 48;
// ms before a source that failed to load is asked for again
const RETRY_MS = 5000;
const EARTH_CIRCUMFERENCE_M = 40075016.686;
// The heights times 1 + this per level below RELIEF_LEVEL: true to scale from it on (the band is at 15 to 17), steeper
// further out, where the slopes averaged over kilometers of a texel are too flat to see
const RELIEF_LEVEL = 11;
const RELIEF_PER_LEVEL = .5;
// the cell of a grid without a tile, see farMapComposite.wgsl
const NO_TILE = 0xffffffff;

/*
The map style: zoomed out far the tiles turn from the colors of the 3D map (hard to tell a city from the fields from
far above) into those of a map, with the borders of the countries and states and the cities in the colors of their
built-up areas (FarMapLabels names them). By the level of the tile: the 3D map's colors from MAP_STYLE_FROM in, the map
style from MAP_STYLE_TO out, between them mixed (and the 2 levels the composite mixes make it gradual).
 */
const MAP_STYLE_FROM = 11;
const MAP_STYLE_TO = 8;
// the colors of the layers in the map style (#rrggbb, as they go on the screen), the land without a layer, the borders
const MAP_COLORS: Record<string, string> = {
  urban: '#d9c3a8', farmland: '#eceed3', sand: '#f1e4c0', green: '#cde4b1', forest: '#b2cf9b', glacier: '#e9f2f5',
  water: '#9fc5de', waterways: '#9fc5de', roads: '#fbfaf7', railways: '#cfcac4', paths: '#fbfaf7', roof: '#d2c0aa',
};
const MAP_GROUND = '#efebe2';
const MAP_COUNTRY_BORDER = '#8a6c94';
const MAP_STATE_BORDER = '#b8a5be';

function hexColor(hex: string): Vector3 {
  const v = parseInt(hex.slice(1), 16);
  return new Vector3((v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255);
}

/** The part of the map style in a tile of the level (fractional: the zoom of the view), 0 to 1. */
export function mapStyleWeight(level: number): number {
  const t = Math.min(Math.max((MAP_STYLE_FROM - level) / (MAP_STYLE_FROM - MAP_STYLE_TO), 0), 1);
  return t * t * (3 - 2 * t);
}

/** The shading the tiles are baked with: what the deferred shading of the 3D map has (see MapRenderer.farShading). */
export type FarMapShading = {
  lightDirection: Vector3;
  exposure: number;
  contrast: number;
  toneMap: boolean;
  skyLight: number;
  // the distanceFog param: not baked, the composite draws the fog
  distanceFog: number;
  // MapSky.version and MapGBuffer.paletteVersion: the sky light and the albedos changed
  skyVersion: number;
  paletteVersion: number;
  // per layer of WORLD_LAYERS, whether it is on
  layers: boolean[];
};

/**
 * The palette the layers take their albedo from (MapGBuffer.paletteBuffer): per layer of WORLD_LAYERS its index, those
 * of the ground (no layer) and the roofs, and which layers are water.
 */
export type FarMapPalette = { buffer: GPUBuffer; layers: number[]; ground: number; roof: number; water: number[] };

/** A tile of the pyramid in the atlas. version: the bakeVersion it was baked with. */
type Entry = { slot: number; version: number; used: number };
/** A vector tile: its mesh, or empty (the server has none: an ancestor's is drawn instead). */
type VectorSource = { state: 'loading' | 'ready' | 'empty' | 'failed'; mesh: Mesh | null; borders: Mesh | null; used: number; failedAt: number };
/** An elevation tile: its heights (null: none there, flat). */
type DemSource = { state: 'loading' | 'ready' | 'failed'; texture: Texture2D | null; used: number; failedAt: number };
/** A level drawn this frame: its tiles from the corner (x0, y0), w x h, the pivot in tile units from that corner. */
type LevelGrid = { level: number; x0: number; y0: number; w: number; h: number; pivotX: number; pivotY: number; scale: number };

function key(z: number, x: number, y: number): string {
  return `${z}/${x}/${y}`;
}

/**
 * The far map: the map from far above, past the band where the 3D map (MapRenderer) hands over to it (see
 * farMapCoords.ts). A second renderer with none of the buildings, trees, lightmap or water reflections of the 3D map:
 * a pyramid of tiles (Web Mercator, as the slippy maps), each baked once into an atlas as the color it shows (RGB), lit
 * with the sun and the sky of the 3D map and put on the screen as its deferred shading does, so the two match in the
 * band. On the screen it is the plane at the height of the pivot, seen with the camera of the 3D map (farMapComposite.wgsl).
 *
 * The level of the tiles follows the size of a texel on the screen at the pivot: 2 levels at a time, the coarser one
 * and the next, mixed by where between them the view is (as trilinear filtering mixes 2 mips), so the tiles in view are
 * always about 4 times the pixels of the screen (PIXEL_BUDGET) whatever the distance: far out a tile covers a
 * continent. A tile that isn't baked yet shows its nearest ancestor that is (the coarse level), so a new view starts
 * blurry and sharpens. The 3 coarsest levels are always kept.
 *
 * A tile is baked from a vector tile of OpenFreeMap (up to z14, the finer levels bake a part of it) and an elevation tile
 * (terrarium, up to z12): fetched and built in the workers (farMapWorker.ts), kept as a mesh and a texture for the
 * tiles around them, then 2 passes (farTileAlbedo.wgsl: the layers, farTileShade.wgsl: the light) and a copy into its
 * slot. The tiles in view that aren't baked go first, the coarse level before the fine one, nearest to the pivot first.
 * When the light or the layers change (setShading) every tile is baked again as it is in view; until then it shows as
 * it was. The slots go to the tiles that were in view longest ago.
 */
export default class FarMap {
  public readonly atlas: RenderTexture;
  private readonly slotsPerRow = ATLAS_WIDTH / TILE_TEXELS;
  private readonly slotCount = (ATLAS_WIDTH / TILE_TEXELS) * (ATLAS_HEIGHT / TILE_TEXELS);
  private readonly freeSlots: number[] = [];
  private readonly entries = new Map<string, Entry>();
  private readonly vectors = new Map<string, VectorSource>();
  private readonly dems = new Map<string, DemSource>();
  private readonly workers = new FarMapWorkers(2);
  // the 2 passes of a bake
  private readonly albedoTarget: RenderTexture;
  private readonly shadeTarget: RenderTexture;
  private readonly albedoMaterial: VertexFragmentShader;
  private readonly borderMaterial: VertexFragmentShader;
  // per layer of the vertices its color in the map style
  private readonly mapColors: GPUBuffer;
  private readonly shadeMaterial: VertexFragmentShader;
  private readonly compositeMaterial: VertexFragmentShader;
  // per layer of the vertices (WORLD_LAYERS, then the roofs): its palette index, water, on. For the levels with
  // buildings, and the ones below (with the urban areas)
  private readonly layerInfoNear: GPUBuffer;
  private readonly layerInfoFar: GPUBuffer;
  private readonly cellBuffer: GPUBuffer;
  private readonly cells = new Uint32Array(GRID_MAX * GRID_MAX * 2);
  // bound as the heights of a tile without an elevation tile
  private readonly flatDem: Texture2D;
  private readonly clearColor = new Color(0, 0, 0, 0);
  private readonly transform = new Vector4();
  private readonly demOffset = new Vector2();
  private readonly resolution = new Vector2();
  private readonly atlasSize = new Vector2(ATLAS_WIDTH, ATLAS_HEIGHT);
  private readonly pivotScratch = { x: 0, y: 0 };

  // the tiles are baked with this, see setShading
  private bakeVersion = 1;
  private shading: FarMapShading | null = null;
  private frame = 0;
  private grids: LevelGrid[] = [];
  private levelBlend = 0;
  /** The level the view is at, fractional: the coarser of the 2 levels drawn plus the part of the finer one. */
  public zoom = 0;
  /** The tiles baked in the last update. */
  public baked = 0;
  /** The edges of the tiles drawn, see farMapComposite.wgsl. */
  public debugTiles = false;
  // where the cells of the fine level start in cellBuffer
  private gridOffset1 = 0;

  constructor(private renderer: Renderer, private projection: MapProjection, private tileService: OpenFreeMapTileService,
    sky: MapSky, private palette: FarMapPalette) {
    this.atlas = new RenderTexture(renderer, ATLAS_WIDTH, ATLAS_HEIGHT, { formats: ['rgba8unorm'], depth: false });
    for (let i = this.slotCount - 1; i >= 0; i--) this.freeSlots.push(i);
    this.albedoTarget = new RenderTexture(renderer, TILE_TEXELS * 2, TILE_TEXELS * 2, { formats: ['rgba8unorm', 'rgba8unorm'], depth: false });
    this.shadeTarget = new RenderTexture(renderer, TILE_TEXELS, TILE_TEXELS, { formats: ['rgba8unorm'], depth: false });
    this.flatDem = new Texture2D(renderer, 1, 1, { format: 'r32float' });
    this.flatDem.setData(new Float32Array(1), 1, 1);

    const layerCount = GROUND_LAYER + 1;
    this.layerInfoNear = renderer.createBuffer(layerCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farLayerInfoNear');
    this.layerInfoFar = renderer.createBuffer(layerCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farLayerInfoFar');
    this.cellBuffer = renderer.createBuffer(this.cells.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farCells');

    this.albedoMaterial = new VertexFragmentShader(renderer, 'farTileAlbedo', albedoShader);
    this.albedoMaterial.cullMode = 'none';
    this.albedoMaterial.depthWriteEnabled = false;
    this.albedoMaterial.depthCompare = 'always';
    this.albedoMaterial.setBuffer('materialPalette', palette.buffer);
    const mapColors = new Float32Array(layerCount * 4);
    WORLD_LAYER_KEYS.forEach((key, i) => mapColors.set([...hexColor(MAP_COLORS[key]).array, 1], i * 4));
    mapColors.set([...hexColor(MAP_COLORS.roof).array, 1], ROOF_LAYER * 4);
    mapColors.set([...hexColor(MAP_GROUND).array, 1], GROUND_LAYER * 4);
    this.mapColors = renderer.createBuffer(mapColors.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farMapColors');
    renderer.writeBuffer(this.mapColors, mapColors);
    this.albedoMaterial.setBuffer('mapColors', this.mapColors);

    // only the rgb of the map style
    this.borderMaterial = new VertexFragmentShader(renderer, 'farTileBorder', borderShader);
    this.borderMaterial.cullMode = 'none';
    this.borderMaterial.depthWriteEnabled = false;
    this.borderMaterial.depthCompare = 'always';
    this.borderMaterial.setTargetWriteMask(0, 0);
    this.borderMaterial.setTargetWriteMask(1, GPUColorWrite.RED | GPUColorWrite.GREEN | GPUColorWrite.BLUE);
    this.borderMaterial.setVector3('countryColor', hexColor(MAP_COUNTRY_BORDER));
    this.borderMaterial.setVector3('stateColor', hexColor(MAP_STATE_BORDER));

    this.shadeMaterial = new VertexFragmentShader(renderer, 'farTileShade', shadeShader, { includes: [toneMap, skyAtmosphere] });
    this.shadeMaterial.depthWriteEnabled = false;
    this.shadeMaterial.depthCompare = 'always';
    this.shadeMaterial.setBuffer('materialPalette', palette.buffer);
    this.shadeMaterial.setTexture('albedoTexture', this.albedoTarget.getView(0));
    this.shadeMaterial.setTexture('mapTexture', this.albedoTarget.getView(1));
    this.shadeMaterial.setFloat('groundIndex', palette.ground);
    this.shadeMaterial.setVector3('mapGround', hexColor(MAP_GROUND));
    sky.bind(this.shadeMaterial);

    this.compositeMaterial = new VertexFragmentShader(renderer, 'farMapComposite', compositeShader, { includes: [toneMap, skyAtmosphere] });
    sky.bind(this.compositeMaterial);
    this.compositeMaterial.depthWriteEnabled = false;
    this.compositeMaterial.depthCompare = 'always';
    this.compositeMaterial.setAlphaBlending();
    this.compositeMaterial.setTexture('atlas', this.atlas);
    this.compositeMaterial.setSampler('atlasSampler', renderer.device.createSampler({
      magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    }));
    this.compositeMaterial.setBuffer('cells', this.cellBuffer);
    this.compositeMaterial.setFloat('slotsPerRow', this.slotsPerRow);
    this.compositeMaterial.setVector2('atlasSize', this.atlasSize);
    this.compositeMaterial.setVector3('background', new Vector3(.16, .19, .23));
  }

  /**
   * The shading of the 3D map, every frame: when it changed since the tiles were baked, they are baked again (as they
   * come into view), see the class.
   */
  public setShading(shading: FarMapShading): void {
    this.compositeMaterial.setFloat('distanceFog', shading.distanceFog);
    this.compositeMaterial.setVector3('lightDirection', shading.lightDirection);
    const last = this.shading;
    const same = last != null && last.lightDirection.x === shading.lightDirection.x && last.lightDirection.y === shading.lightDirection.y &&
      last.lightDirection.z === shading.lightDirection.z && last.exposure === shading.exposure && last.contrast === shading.contrast &&
      last.toneMap === shading.toneMap && last.skyLight === shading.skyLight && last.skyVersion === shading.skyVersion &&
      last.paletteVersion === shading.paletteVersion && last.layers.every((on, i) => on === shading.layers[i]);
    if (same) return;
    this.shading = { ...shading, lightDirection: shading.lightDirection.clone(), layers: [...shading.layers] };
    this.bakeVersion++;
    const m = this.shadeMaterial;
    m.setVector3('lightDirection', shading.lightDirection);
    m.setFloat('skyLight', shading.skyLight);
    m.setFloat('exposure', shading.exposure);
    m.setFloat('contrast', shading.contrast);
    m.setFloat('toneMap', shading.toneMap ? 1 : 0);
    // the layers: near the levels with buildings (roofs), far the ones below them (urban areas always)
    const p = this.palette;
    const info = (urban: boolean) => {
      const data = new Uint32Array(GROUND_LAYER + 1);
      p.layers.forEach((index, i) => {
        const on = shading.layers[i] || (urban && i === 0);
        data[i] = index | (p.water.includes(i) ? 1 << 16 : 0) | (on ? 1 << 17 : 0);
      });
      data[ROOF_LAYER] = p.roof | (1 << 17);
      data[GROUND_LAYER] = p.ground | (1 << 17);
      return data;
    };
    this.renderer.writeBuffer(this.layerInfoNear, info(false));
    this.renderer.writeBuffer(this.layerInfoFar, info(true));
  }

  /**
   * The tiles of the view of the camera: the 2 levels, their grids, what is asked of the workers and what is baked.
   * Returns whether what draw shows changed: new tiles, or the view.
   */
  public update(camera: MapCamera, canvasWidth: number, canvasHeight: number): boolean {
    this.frame++;
    const k = mercatorScale(this.projection);
    const worldUnitsPerTileAt0 = 2 * Math.PI * k;
    const pivot = camera.pivot.worldPosition;
    worldToMercator(this.projection, pivot.x, pivot.z, this.pivotScratch);
    const pivotX = this.pivotScratch.x, pivotY = this.pivotScratch.y;

    // the world units of a pixel at the pivot, for at most PIXEL_BUDGET pixels
    const tanHalf = Math.tan(camera.projection.FOV * .5);
    const budgetScale = Math.min(1, Math.sqrt(PIXEL_BUDGET / Math.max(canvasWidth * canvasHeight, 1)));
    const unitsPerPixel = 2 * camera.distance * tanHalf / Math.max(canvasHeight * budgetScale, 1);
    let zoom = Math.log2(worldUnitsPerTileAt0 / (TILE_TEXELS * unitsPerPixel));

    // the part of the plane in view, relative to the pivot
    const extent = this.viewExtent(camera, pivot);
    let grids: LevelGrid[] = [];
    for (let attempt = 0; attempt < 8; attempt++) {
      const z = Math.min(Math.max(zoom, 0), LEVEL_MAX);
      const l0 = Math.min(Math.floor(z), LEVEL_MAX - 1);
      this.levelBlend = Math.min(z - l0, 1);
      this.zoom = l0 + this.levelBlend;
      grids = [l0, l0 + 1].map((level) => {
        const scale = Math.pow(2, level) / worldUnitsPerTileAt0;
        const px = pivotX * Math.pow(2, level), py = pivotY * Math.pow(2, level);
        const x0 = Math.floor(px + extent.minX * scale), x1 = Math.floor(px + extent.maxX * scale);
        const y0 = Math.floor(py + extent.minZ * scale), y1 = Math.floor(py + extent.maxZ * scale);
        return { level, x0, y0, w: x1 - x0 + 1, h: y1 - y0 + 1, pivotX: px - x0, pivotY: py - y0, scale };
      });
      const count = grids[0].w * grids[0].h + grids[1].w * grids[1].h;
      if (count <= this.slotCount * VIEW_SLOTS && grids.every((g) => g.w <= GRID_MAX && g.h <= GRID_MAX)) break;
      // too many tiles: a coarser level
      zoom -= .5;
    }
    for (const g of grids) {
      // what doesn't fit the grid is left out around the pivot (only with the camera looking at the horizon)
      if (g.w > GRID_MAX) { const cut = g.w - GRID_MAX; g.x0 += cut >> 1; g.pivotX -= cut >> 1; g.w = GRID_MAX; }
      if (g.h > GRID_MAX) { const cut = g.h - GRID_MAX; g.y0 += cut >> 1; g.pivotY -= cut >> 1; g.h = GRID_MAX; }
    }
    this.grids = grids;

    // the tiles wanted, in the order they are asked for and baked
    const wanted: [number, number, number][] = [];
    for (let z = 0; z <= BASE_LEVEL_MAX; z++) {
      const n = 1 << z;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) wanted.push([z, x, y]);
    }
    for (const g of grids) {
      const n = Math.pow(2, g.level);
      const cells: [number, number, number, number][] = [];
      for (let j = 0; j < g.h; j++) {
        const y = g.y0 + j;
        if (y < 0 || y >= n) continue;
        for (let i = 0; i < g.w; i++) {
          const d = (i + .5 - g.pivotX) ** 2 + (j + .5 - g.pivotY) ** 2;
          cells.push([g.level, ((g.x0 + i) % n + n) % n, y, d]);
        }
      }
      cells.sort((a, b) => a[3] - b[3]);
      for (const c of cells) if (c[0] > BASE_LEVEL_MAX) wanted.push([c[0], c[1], c[2]]);
    }
    for (const [z, x, y] of wanted) {
      const entry = this.entries.get(key(z, x, y));
      if (entry) entry.used = this.frame;
    }

    this.baked = 0;
    // first the tiles that have none, then the ones baked with another shading
    for (const pass of [0, 1]) {
      for (const [z, x, y] of wanted) {
        const entry = this.entries.get(key(z, x, y));
        if (pass === 0 ? entry !== undefined : !entry || entry.version === this.bakeVersion) continue;
        if (!this.prepare(z, x, y)) continue;
        if (this.baked >= BAKES_PER_FRAME) continue;
        if (this.bake(z, x, y)) this.baked++;
      }
    }
    this.evictSources();
    this.writeCells();
    return this.baked > 0;
  }

  /**
   * The rect of the plane at the pivot's height in view (xz, relative to the pivot): where the rays of the corners and
   * the edge midpoints of the screen hit it, up to 4 camera distances away for a ray toward the horizon.
   */
  private viewExtent(camera: MapCamera, pivot: Vector3): { minX: number; maxX: number; minZ: number; maxZ: number } {
    const eye = camera.worldPosition;
    const ex = eye.x - pivot.x, ey = eye.y - pivot.y, ez = eye.z - pivot.z;
    const right = camera.worldRight, up = camera.worldUp, back = camera.worldForward;
    const tanHalf = Math.tan(camera.projection.FOV * .5), aspect = camera.projection.aspectRatio;
    const reach = camera.distance * 4;
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    for (const sx of [-1, 0, 1]) {
      for (const sy of [-1, 0, 1]) {
        const dx = -back.x + right.x * sx * tanHalf * aspect + up.x * sy * tanHalf;
        const dy = -back.y + right.y * sx * tanHalf * aspect + up.y * sy * tanHalf;
        const dz = -back.z + right.z * sx * tanHalf * aspect + up.z * sy * tanHalf;
        const horizontal = Math.hypot(dx, dz);
        // the distance along the ray in xz to the plane, at most reach
        const t = dy < -1e-6 ? Math.min(ey / -dy * horizontal, reach) : reach;
        const hx = horizontal > 1e-9 ? ex + dx / horizontal * t : ex;
        const hz = horizontal > 1e-9 ? ez + dz / horizontal * t : ez;
        minX = Math.min(minX, hx); maxX = Math.max(maxX, hx);
        minZ = Math.min(minZ, hz); maxZ = Math.max(maxZ, hz);
      }
    }
    return { minX, maxX, minZ, maxZ };
  }

  /** The source of the vector layers of tile z/x/y: its own up to VECTOR_ZOOM_MAX, else of its ancestor there. */
  private vectorSource(z: number, x: number, y: number): [number, number, number] {
    const shift = Math.max(z - VECTOR_ZOOM_MAX, 0);
    return [z - shift, x >> shift, y >> shift];
  }

  /**
   * Whether tile z/x/y can be baked: its vector tile (or the ancestor's that stands in for an empty one) and its
   * elevation tile are loaded. Asks the workers for what isn't (while fewer than IN_FLIGHT_MAX jobs are under way).
   */
  private prepare(z: number, x: number, y: number): boolean {
    let ready = true;
    let [vz, vx, vy] = this.vectorSource(z, x, y);
    for (;;) {
      const source = this.vectors.get(key(vz, vx, vy));
      if (source?.state === 'empty' && vz > 0) {
        vz--; vx >>= 1; vy >>= 1;
        continue;
      }
      if (!source || (source.state === 'failed' && performance.now() - source.failedAt > RETRY_MS)) {
        this.requestVector(vz, vx, vy);
        ready = false;
      } else if (source.state !== 'ready' && source.state !== 'empty') {
        ready = false;
      }
      break;
    }
    const shift = Math.max(z - DEM_ZOOM_MAX, 0);
    const dk = key(z - shift, x >> shift, y >> shift);
    const dem = this.dems.get(dk);
    if (!dem || (dem.state === 'failed' && performance.now() - dem.failedAt > RETRY_MS)) {
      this.requestDem(z - shift, x >> shift, y >> shift);
      ready = false;
    } else if (dem.state !== 'ready') {
      ready = false;
    }
    return ready;
  }

  private requestVector(z: number, x: number, y: number): void {
    if (this.workers.inFlight >= IN_FLIGHT_MAX) return;
    const k = key(z, x, y);
    const source: VectorSource = { state: 'loading', mesh: null, borders: null, used: this.frame, failedAt: 0 };
    this.vectors.set(k, source);
    const url = this.tileService.tileUrl({ z, x, y });
    void this.workers.run({ type: 'vector', url, z, x, y, buildings: z >= BUILDINGS_ZOOM_MIN }).then((reply) => {
      if (this.vectors.get(k) !== source) return;
      if (reply.type !== 'vector') {
        source.state = 'failed';
        source.failedAt = performance.now();
        return;
      }
      if (reply.empty || reply.indices.length === 0) {
        source.state = reply.empty ? 'empty' : 'ready';
        return;
      }
      const mesh = (vertices: Float32Array, indices: Uint32Array) => {
        const m = new Mesh(this.renderer);
        m.setAttribute('position', 3, vertices);
        m.setIndices(indices, 'uint32');
        return m;
      };
      source.mesh = mesh(reply.vertices, reply.indices);
      if (reply.borderIndices.length) source.borders = mesh(reply.borderVertices, reply.borderIndices);
      source.state = 'ready';
    });
  }

  private requestDem(z: number, x: number, y: number): void {
    if (this.workers.inFlight >= IN_FLIGHT_MAX) return;
    const k = key(z, x, y);
    const source: DemSource = { state: 'loading', texture: null, used: this.frame, failedAt: 0 };
    this.dems.set(k, source);
    void this.workers.run({ type: 'dem', z, x, y }).then((reply) => {
      if (this.dems.get(k) !== source) return;
      if (reply.type !== 'dem') {
        source.state = 'failed';
        source.failedAt = performance.now();
        return;
      }
      if (reply.heights) {
        const texture = new Texture2D(this.renderer, DEM_BORDERED, DEM_BORDERED, { format: 'r32float' });
        texture.setData(reply.heights as Float32Array<ArrayBuffer>, DEM_BORDERED, DEM_BORDERED);
        source.texture = texture;
      }
      source.state = 'ready';
    });
  }

  /** Bakes tile z/x/y into its slot (prepare said its sources are there). False when no slot is free. */
  private bake(z: number, x: number, y: number): boolean {
    const k = key(z, x, y);
    let entry = this.entries.get(k);
    if (!entry) {
      const slot = this.takeSlot();
      if (slot < 0) return false;
      entry = { slot, version: 0, used: this.frame };
      this.entries.set(k, entry);
    }
    entry.version = this.bakeVersion;
    const renderer = this.renderer;

    // the layers
    renderer.startRenderPass(this.albedoTarget, { colorClear: true, clearColor: this.clearColor, depthClear: false }, 0, 'farTileAlbedo');
    let [vz, vx, vy] = this.vectorSource(z, x, y);
    let source = this.vectors.get(key(vz, vx, vy));
    while (source?.state === 'empty' && vz > 0) {
      vz--; vx >>= 1; vy >>= 1;
      source = this.vectors.get(key(vz, vx, vy));
    }
    if (source?.mesh) {
      source.used = this.frame;
      const levels = z - vz;
      const size = Math.pow(2, -levels);
      const mask = (1 << levels) - 1;
      this.transform.setValues((x & mask) * size, (y & mask) * size, size, size);
      this.albedoMaterial.setVector4('transform', this.transform);
      this.albedoMaterial.setBuffer('layerInfo', z >= BUILDINGS_ZOOM_MIN ? this.layerInfoNear : this.layerInfoFar);
      renderer.draw(source.mesh, this.albedoMaterial);
      if (source.borders && mapStyleWeight(z) > 0) {
        this.borderMaterial.setVector4('transform', this.transform);
        renderer.draw(source.borders, this.borderMaterial);
      }
    }

    // the light
    const shift = Math.max(z - DEM_ZOOM_MAX, 0);
    const dem = this.dems.get(key(z - shift, x >> shift, y >> shift))!;
    dem.used = this.frame;
    const m = this.shadeMaterial;
    const demScale = Math.pow(2, -shift);
    const mask = (1 << shift) - 1;
    m.setTexture('demTexture', dem.texture ?? this.flatDem);
    m.setFloat('demValid', dem.texture ? 1 : 0);
    m.setVector2('demOffset', this.demOffset.setValues((x & mask) * DEM_SIZE * demScale, (y & mask) * DEM_SIZE * demScale));
    m.setFloat('demScale', demScale);
    m.setFloat('relief', 1 + Math.max(RELIEF_LEVEL - z, 0) * RELIEF_PER_LEVEL);
    m.setFloat('mapStyle', mapStyleWeight(z));
    m.setFloat('demPixelMeters', EARTH_CIRCUMFERENCE_M / (DEM_SIZE * Math.pow(2, z - shift)));
    m.setFloat('mercatorY', y / Math.pow(2, z));
    m.setFloat('mercatorYStep', 1 / (TILE_TEXELS * Math.pow(2, z)));
    renderer.blit(null, this.shadeTarget, m);
    renderer.endPasses();

    const slotX = (entry.slot % this.slotsPerRow) * TILE_TEXELS, slotY = Math.floor(entry.slot / this.slotsPerRow) * TILE_TEXELS;
    renderer.start().copyTextureToTexture(
      { texture: this.shadeTarget.gpuTexture }, { texture: this.atlas.gpuTexture, origin: [slotX, slotY, 0] }, [TILE_TEXELS, TILE_TEXELS, 1],
    );
    return true;
  }

  /**
   * A free slot, else the one of the tile used longest ago that isn't wanted in this frame nor shown in the last (an
   * ancestor in place of a tile not baked yet, see writeCells). -1 for none.
   */
  private takeSlot(): number {
    const free = this.freeSlots.pop();
    if (free !== undefined) return free;
    let oldestKey: string | null = null, oldest = this.frame - 1;
    for (const [k, entry] of this.entries) {
      if (entry.used < oldest) {
        oldest = entry.used;
        oldestKey = k;
      }
    }
    if (oldestKey === null) return -1;
    const slot = this.entries.get(oldestKey)!.slot;
    this.entries.delete(oldestKey);
    return slot;
  }

  /** The vector and elevation tiles over their caps out, the ones used longest ago first (not the ones loading). */
  private evictSources(): void {
    const evict = <T extends { state: string; used: number }>(map: Map<string, T>, max: number, destroy: (source: T) => void) => {
      if (map.size <= max) return;
      const done = [...map.entries()].filter(([, s]) => s.state !== 'loading' && s.used < this.frame).sort((a, b) => a[1].used - b[1].used);
      for (let i = 0; i < done.length && map.size > max; i++) {
        destroy(done[i][1]);
        map.delete(done[i][0]);
      }
    };
    evict(this.vectors, VECTOR_CACHE_MAX, (s) => {
      if (s.mesh) this.renderer.destroyAfterSubmit({ destroy: () => s.mesh!.destruct() });
      if (s.borders) this.renderer.destroyAfterSubmit({ destroy: () => s.borders!.destruct() });
    });
    evict(this.dems, DEM_CACHE_MAX, (s) => s.texture && this.renderer.destroyAfterSubmit({ destroy: () => s.texture!.destruct() }));
  }

  /**
   * The grids of the 2 levels for the composite: per cell its tile, the coarse level an ancestor where the tile isn't
   * baked, the fine one only its own (where it has none the coarse one shows).
   */
  private writeCells(): void {
    const cells = this.cells;
    let offset = 0;
    this.grids.forEach((g, gi) => {
      const n = Math.pow(2, g.level);
      for (let j = 0; j < g.h; j++) {
        const y = g.y0 + j;
        for (let i = 0; i < g.w; i++) {
          let value = NO_TILE;
          if (y >= 0 && y < n) {
            const x = ((g.x0 + i) % n + n) % n;
            const ups = gi === 0 ? Math.min(g.level, 8) : 0;
            for (let up = 0; up <= ups; up++) {
              const entry = this.entries.get(key(g.level - up, x >> up, y >> up));
              if (!entry) continue;
              // shown: not a slot for another tile (takeSlot)
              entry.used = this.frame;
              const mask = (1 << up) - 1;
              value = (entry.slot | (up << 12) | ((x & mask) << 16) | ((y & mask) << 24)) >>> 0;
              break;
            }
          }
          cells[offset + j * g.w + i] = value;
        }
      }
      if (gi === 0) offset = g.w * g.h;
    });
    this.gridOffset1 = this.grids[0].w * this.grids[0].h;
    this.renderer.writeBuffer(this.cellBuffer, cells.subarray(0, offset + this.grids[1].w * this.grids[1].h));
  }

  /**
   * The far map onto the screen (over what is there), with alpha fade. update first, with the same camera.
   * fogStrength: the part of the distance fog of the 3D map drawn over it, see farMapComposite.wgsl.
   */
  public draw(camera: MapCamera, fade: number, fogStrength: number): void {
    const m = this.compositeMaterial;
    m.setFloat('fogStrength', fogStrength);
    const pivot = camera.pivot.worldPosition;
    const eye = camera.worldPosition;
    const back = camera.worldForward;
    m.setVector2('resolution', this.resolution.setValues(this.renderer.canvas.width, this.renderer.canvas.height));
    m.setVector3('cameraRight', camera.worldRight);
    m.setVector3('cameraUp', camera.worldUp);
    m.setVector3('cameraForward', new Vector3(-back.x, -back.y, -back.z));
    m.setFloat('tanHalfFov', Math.tan(camera.projection.FOV * .5));
    m.setFloat('aspect', camera.projection.aspectRatio);
    m.setVector3('eye', new Vector3(eye.x - pivot.x, eye.y - pivot.y, eye.z - pivot.z));
    const [g0, g1] = this.grids;
    m.setVector2('pivot0', new Vector2(g0.pivotX, g0.pivotY));
    m.setVector2('pivot1', new Vector2(g1.pivotX, g1.pivotY));
    m.setFloat('tileScale0', g0.scale);
    m.setFloat('tileScale1', g1.scale);
    m.setVector2('grid0', new Vector2(g0.w, g0.h));
    m.setVector2('grid1', new Vector2(g1.w, g1.h));
    m.setFloat('gridOffset1', this.gridOffset1);
    m.setFloat('levelBlend', this.levelBlend);
    m.setFloat('fade', fade);
    m.setFloat('debugTiles', this.debugTiles ? 1 : 0);
    this.renderer.blit(null, null, m, false);
  }

  public destruct(): void {
    this.workers.destroy();
    for (const s of this.vectors.values()) {
      s.mesh?.destruct();
      s.borders?.destruct();
    }
    for (const s of this.dems.values()) s.texture?.destruct();
    this.atlas.destruct();
    this.albedoTarget.destruct();
    this.shadeTarget.destruct();
    this.flatDem.destruct();
    this.layerInfoNear.destroy();
    this.layerInfoFar.destroy();
    this.cellBuffer.destroy();
    this.albedoMaterial.destruct();
    this.borderMaterial.destruct();
    this.mapColors.destroy();
    this.shadeMaterial.destruct();
    this.compositeMaterial.destruct();
  }
}
