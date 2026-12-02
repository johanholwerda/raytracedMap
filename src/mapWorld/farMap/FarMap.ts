import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import Texture2D from 'webGPU-framework/renderer/texture/Texture2D';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import ComputeShader from 'webGPU-framework/renderer/material/ComputeShader';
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
import {
  EARTH_CIRCUMFERENCE_M, globeRadius, latLngToUnit, mercatorLat, mercatorY, smoothstep, TILE_TEXELS, type GlobeFrame, type Vec3,
} from './farMapCoords';
import FarMapWorkers from './FarMapWorkers';
import { DEM_BORDERED, DEM_SIZE, GROUND_LAYER, ROOF_LAYER, type FarWorkerReply } from './farMapWorker';
import type { FarJobRecord, FarMapStats } from '../debug/TileStreamerOverlay';
import { WORLD_LAYER_KEYS } from '../map/worldGeometryCore';
import albedoShader from './farTileAlbedo.wgsl?raw';
import borderShader from './farTileBorder.wgsl?raw';
import shadeShader from './farTileShade.wgsl?raw';
import compositeShader from './farMapComposite.wgsl?raw';
import bc1Shader from './farTileBc1.wgsl?raw';
import etc2Shader from './farTileEtc2.wgsl?raw';
import lightEncoding from './farLightEncoding.wgsl?raw';

// TILE_TEXELS (farMapCoords.ts): the same as the pixels of an elevation tile, a tile at a zoom of the data is 1 to 1
/** The finest level of the pyramid: the vector tiles end at VECTOR_ZOOM_MAX, the finer levels bake parts of those. */
const LEVEL_MAX = 17;
const VECTOR_ZOOM_MAX = 14;
// The vector tiles are made for 512 pixels across (OpenMapTiles, as MapLibre draws them): one of zoom z has the detail
// of a tile of TILE_TEXELS at level z + 1. A level bakes the vector tile of its zoom less this: its own had 4 times the
// tiles (and the bytes) for detail finer than its texels
const VECTOR_LEVEL_OFFSET = 1;
// the zooms the vector tiles have buildings in (OpenMapTiles), drawn as roofs. Below them the urban areas are drawn
// whatever their param, or the cities would be gone from the map
const BUILDINGS_ZOOM_MIN = 13;
// The elevation tiles: those of the level from DEM_ZOOM_MIN up to the one the 3D map is built on (ElevationService's
// ELEVATION_ZOOM). The coarser levels are flat (see reliefScale): the elevation tiles were most of what the far map
// downloaded (55 of 78 MB for a view down on Amsterdam, mostly z8 to z11 toward the horizon)
const DEM_ZOOM_MAX = 12;
const DEM_ZOOM_MIN = 10;
/** The levels always wanted: the whole world at a few tiles, under everything that isn't loaded yet. */
const BASE_LEVEL_MAX = 2;
// The atlas: slots of TILE_TEXELS. 1024 on desktop, 256 on phones. With 512 a view of the globe tilted toward the
// horizon needed more tiles than fit, and took coarser ones (see lodBias). 2 of them (lit and the map style), BC1 where
// the device has the feature (desktop, Adreno, see FarMap.compressAtlas): 2 x 32 MB on desktop, 2 x 8 MB on phones, else
// rgba8: 2 x 256 MB on desktop, 2 x 64 MB on phones. ETC2 only on request (FarMap.useEtc2)
const ATLAS_WIDTH = isMobile() ? 4096 : 8192;
const ATLAS_HEIGHT = isMobile() ? 4096 : 8192;
// The tiles of the place a flight goes to (see update): the one it is in at the levels from above the base ones to
// the band's (DESTINATION_LEVEL_MAX), and from DESTINATION_RING_LEVEL on the 8 around it too, which the view of the
// band spans
const DESTINATION_LEVEL_MAX = 16;
const DESTINATION_RING_LEVEL = 14;
// The pixels the level of detail is chosen for at most: a larger screen gets texels of more than a pixel. The tiles in
// view (with their ancestors, see update) have to fit the atlas with room to spare
const PIXEL_BUDGET = isMobile() ? 1280 * 720 : 2560 * 1440;
// the part of the slots the tiles in view may take: the rest keeps tiles out of view, the parents and the base levels
const VIEW_SLOTS = .6;
// the hash table of the tiles in the atlas (see writeHash): entries (a power of 2, 4 times the slots and more), and
// the entries a lookup tries at most. In the shaders too (FAR_CONSTANTS)
const HASH_SIZE = 4096;
const HASH_PROBES = 16;
// the jobs of the workers under way at most, and the tiles baked per frame at most
const IN_FLIGHT_MAX = 16;
const BAKES_PER_FRAME = 8;
// The tiles of the view this many levels coarser (texels of 2^this pixels) during a flight, and while the far map is
// held over the 3D map after one (see update). The level of a flight changes by 3 to 4 a second: the tiles of a level
// were in view for a fraction of one, under the zoom blur, most came after it, and they were 2 thirds of the bytes of
// a trip (Bogota, Amsterdam, Kathmandu). The places it leaves and goes to (destinationTiles) load as fine as before.
// Held, the tiles came after the second or 2 it lasts as well
const FLIGHT_VIEW_BIAS = 2;
// A tile in view whose sources aren't loaded yet is baked from those of its nearest ancestors that are, the parts of
// them it covers (a stand-in), and baked again when its own are there. Each level has its own look (the light and the
// relief, see reliefScale): an ancestor shown in its place instead had the look of a level
// coarser, the tiles still loading stood out from the others in another tint. These stand-ins per frame at most: 32
// took 2 to 4.6 ms of the GPU (RTX 3080), for half a second after a jump
const STAND_INS_PER_FRAME = isMobile() ? 8 : 32;
// the vector tiles (meshes) and elevation tiles (textures) kept at most
const VECTOR_CACHE_MAX = 64;
const DEM_CACHE_MAX = 48;
// ms before a source that failed to load is asked for again
const RETRY_MS = 5000;
// The heights times 1 + this per level below RELIEF_LEVEL: true to scale from it on (the band is at 15 to 17), steeper
// further out, where the slopes averaged over kilometers of a texel are too flat to see
const RELIEF_LEVEL = 11;
const RELIEF_PER_LEVEL = .5;
// The relief fades out from RELIEF_FADE_FROM (all of it) to the level below DEM_ZOOM_MIN (flat, no elevation tiles): not
// a step between the levels with relief and those without (the composite mixes 2 levels)
const RELIEF_FADE_FROM = 12;
// the space around the globe, and the poles past the Mercator tiles (85.05 degrees), as they go on the screen
const SPACE_COLOR = '#05070d';
const NORTH_POLE_COLOR = '#c9dce6';
const SOUTH_POLE_COLOR = '#edf2f5';

/*
The map style: zoomed out far the tiles turn from the colors of the 3D map (hard to tell a city from the fields from
far above) into those of a map, with the borders of the countries and states and the cities in the colors of their
built-up areas (FarMapLabels names them). By the zoom of the view (mapStyle), the same in every tile: the 3D map's
colors from MAP_STYLE_FROM in, the map style from MAP_STYLE_TO out, between them mixed. Each tile is baked in both, into
2 atlases (by the level of the tile, the tiles of a view were at different points of the change).
 */
const MAP_STYLE_FROM = 15;
const MAP_STYLE_TO = 12;
// the colors of the layers in the map style (#rrggbb, as they go on the screen), the land without a layer, the borders
const MAP_COLORS: Record<string, string> = {
  urban: '#d9c3a8', farmland: '#eceed3', sand: '#f1e4c0', green: '#cde4b1', forest: '#b2cf9b', glacier: '#e9f2f5',
  water: '#9fc5de', waterways: '#9fc5de', roads: '#fbfaf7', railways: '#cfcac4', paths: '#fbfaf7', roof: '#d2c0aa',
};
const MAP_GROUND = '#efebe2';
const MAP_COUNTRY_BORDER = '#8a6c94';
const MAP_STATE_BORDER = '#b8a5be';
// the borders on or off. Baked into the color of a tile: where a tile shows in place of a finer one not loaded yet,
// they are as many times wider as it is coarser
const MAP_BORDERS = false;

function hexColor(hex: string): Vector3 {
  const v = parseInt(hex.slice(1), 16);
  return new Vector3((v >> 16 & 255) / 255, (v >> 8 & 255) / 255, (v & 255) / 255);
}

/*
The light of the tiles: of the time of day (where they meet the 3D map they have to match it). By the zoom of the view
(boost, the same in every tile, see mapStyle), from BOOST_FROM out to BOOST_TO, it is brighter, up to BOOST_MAX times
the exposure: past the band the fog of the 3D map that lightens it is gone. The tiles hold linear light (times the
exposure, see farLightEncoding.wgsl), the composite puts it on the screen as the 3D map does (toDisplay), with the boost.
The map style takes the time of day away as the view zooms out. (A neutral light for the coarse levels, a high sun from
the north west in the sky of noon, was tried: a view had tiles of either look side by side, with a sharp edge between
them.)
 */
const BOOST_FROM = 15;
const BOOST_TO = 13;
const BOOST_MAX = 1.8;

/** The boost of the exposure at the zoom of the view (fractional level), see BOOST_FROM. */
function boostAt(zoom: number): number {
  return 1 + (BOOST_MAX - 1) * smoothstep(BOOST_FROM, BOOST_TO, zoom);
}

/** The heights of a tile of the level times this, see RELIEF_LEVEL and RELIEF_FADE_FROM. */
function reliefScale(level: number): number {
  return (1 + Math.max(RELIEF_LEVEL - level, 0) * RELIEF_PER_LEVEL) * (1 - smoothstep(RELIEF_FADE_FROM, DEM_ZOOM_MIN - 1, level));
}

/** The elevation tile of tile z/x/y: its own up to DEM_ZOOM_MAX, else its ancestor's there. Null below DEM_ZOOM_MIN. */
function demSource(z: number, x: number, y: number): [number, number, number] | null {
  if (z < DEM_ZOOM_MIN) return null;
  const shift = Math.max(z - DEM_ZOOM_MAX, 0);
  return [z - shift, x >> shift, y >> shift];
}

/** The part of the map style in a tile of the level (fractional: the zoom of the view), 0 to 1. */
export function mapStyleWeight(level: number): number {
  return smoothstep(MAP_STYLE_FROM, MAP_STYLE_TO, level);
}

/** The constants the shaders share with this file, put in front of them (an include), see farMapComposite.wgsl. */
const FAR_CONSTANTS = `
const TILE_TEXELS = ${TILE_TEXELS.toFixed(1)};
const TILE_BLOCKS = ${TILE_TEXELS / 4}u;
const LEVEL_MAX = ${LEVEL_MAX};
const HASH_SIZE = ${HASH_SIZE}u;
const HASH_PROBES = ${HASH_PROBES}u;
const EARTH_CIRCUMFERENCE_M = ${EARTH_CIRCUMFERENCE_M};
const DEM_BORDERED = ${DEM_BORDERED};
`;

// the tiles of LEVEL_MAX across: x and y of a tile are less, see key
const TILE_KEY_SPAN = 2 ** LEVEL_MAX;

/**
 * The key of tile z/x/y in the maps of the tiles and their sources: a number (exact in a double, see TILE_KEY_SPAN),
 * cheaper to make and hash than a string.
 */
function key(z: number, x: number, y: number): number {
  return (z * TILE_KEY_SPAN + y) * TILE_KEY_SPAN + x;
}

/** The z, x, y of a key, see key. */
function unkey(k: number): [number, number, number] {
  const x = k % TILE_KEY_SPAN, rest = (k - x) / TILE_KEY_SPAN;
  const y = rest % TILE_KEY_SPAN;
  return [(rest - y) / TILE_KEY_SPAN, x, y];
}

/** The shading the tiles are baked with: what the deferred shading of the 3D map has (see MapRenderer.updateFarShading). */
export type FarMapShading = {
  lightDirection: Vector3;
  exposure: number;
  contrast: number;
  toneMap: boolean;
  skyLight: number;
  // the distanceFog and viewDistanceMax params: not baked, the composite draws the fog
  distanceFog: number;
  viewDistanceMax: number;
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

/**
 * A tile of the pyramid in the atlas. version: the bakeVersion it was baked with. stand-in: baked from the sources of
 * ancestors while its own load (see update), the levels of the vector and elevation tiles it was baked from; null when
 * baked from its own.
 */
type Entry = { slot: number; version: number; used: number; standIn: { vector: number; dem: number } | null };
/** The sources a tile is baked from: the vector tile and the elevation tile (z, x, y), null for none (flat). */
type Sources = { vector: [number, number, number]; dem: [number, number, number] | null };
/** A vector tile: its mesh, or empty (the server has none: an ancestor's is drawn instead). bytes: of the meshes. */
type VectorSource = {
  state: 'loading' | 'ready' | 'empty' | 'failed'; mesh: Mesh | null; borders: Mesh | null; used: number; failedAt: number; bytes: number;
};
/** An elevation tile: its heights (null: none there, flat). */
type DemSource = { state: 'loading' | 'ready' | 'failed'; texture: Texture2D | null; used: number; failedAt: number };
/**
 * A flight under way (MapCameraRig.flyTo), for the order the tiles load in (see update). destination: where it goes.
 * origin: the place it leaves while it climbs out of the 3D map (null after): what the 3D map fades into. viewFirst:
 * the tiles of the view before the destination's (in the crossfade, where the view is the one faded into).
 * relightAtTop: the light changes at the top of the flight (the time of day, the sun of the destination's latitude, see
 * MapWorld.flyTo and MapCameraRig.relightPending): until
 * then the destination's tiles out of view are loaded, not baked (they would be baked again with the new light).
 */
export type FarFlight = {
  destination: { lat: number; lng: number }; origin: { lat: number; lng: number } | null; viewFirst: boolean; relightAtTop: boolean;
};
/** The camera of a frame relative to the pivot on the globe (see setView). */
type FarView = {
  globe: GlobeFrame; eye: Vec3; forward: Vec3; right: Vec3; up: Vec3; tanHalf: number; aspect: number; radius: number;
  pixelAngle: number; metersPerUnit: number;
};
/** What update is asked for besides the camera, see there. */
export type FarUpdateOptions = { flight?: FarFlight | null; viewTiles?: boolean; held?: boolean };

/** The slot of tile z/x/y in the hash table, before the mask: the same sums in u32 as hashTile of farMapComposite.wgsl. */
function hashTile(z: number, x: number, y: number): number {
  return (Math.imul(x, 73856093) ^ Math.imul(y, 19349663) ^ Math.imul(z + 1, 83492791)) >>> 0;
}

/**
 * The far map: the map from far above, past the band where the 3D map (MapRenderer) hands over to it (see
 * farMapCoords.ts). A second renderer with none of the buildings, trees, lightmap or water reflections of the 3D map:
 * a pyramid of tiles (Web Mercator, as the slippy maps), each baked once into an atlas as the color it shows (RGB), lit
 * with the sun and the sky of the 3D map and put on the screen as its deferred shading does, so the two match in the
 * band. On the screen it is a globe touching the 3D map at the pivot, seen with the camera of the 3D map
 * (farMapComposite.wgsl, farMapCoords.ts).
 *
 * The level of a tile follows the size of its texels on the screen: the quadtree of the pyramid is split down to where
 * a texel is about a pixel where the tile is nearest to the eye (selectTiles), so the tiles in view stay about as many
 * as the pixels of the screen (PIXEL_BUDGET) allow, whatever the distance and the tilt: under the camera fine ones,
 * toward the horizon coarse ones, far out a tile covers a continent. The composite finds them in a hash table (per
 * pixel the 2 levels around the size of the pixel, mixed as trilinear filtering mixes 2 mips); a tile that isn't baked
 * yet shows its nearest ancestor that is. A tile whose sources aren't loaded yet is baked from those of its ancestors
 * (a stand-in, see STAND_INS_PER_FRAME): with the look of its own level, so a new view starts blurry and sharpens. The
 * 3 coarsest levels are always kept.
 *
 * A tile is baked from a vector tile of OpenFreeMap (up to z14, the finer levels bake a part of it) and an elevation tile
 * (terrarium, z10 to z12, the coarser levels flat): fetched and built in the workers (farMapWorker.ts), kept as a mesh and a texture for the
 * tiles around them, then 2 passes (farTileAlbedo.wgsl: the layers, farTileShade.wgsl: the light) and a copy into its
 * slot. The tiles in view that aren't baked go first, nearest to the eye first, coarse before fine.
 * When the light or the layers change (setShading) every tile is baked again as it is in view; until then it shows as
 * it was. The slots go to the tiles that were in view longest ago.
 */
export default class FarMap {
  /**
   * Whether the atlas is compressed, BC1 or ETC2 (see ATLAS_WIDTH); false on the URL with ?farRgba, for comparing.
   */
  public static compressAtlas = true;
  /**
   * ETC2 for the atlas, even where the device has BC1 too (Adreno has both): on the URL with ?farEtc2. Off by default:
   * the encoding is too slow (see encoder: on the S23 a zoom out hitched, 35 frames over 50 ms against BC1's 12), the
   * devices without BC1 (iPhone) take rgba8.
   */
  public static useEtc2 = false;
  // the tiles lit like the 3D map, and in the map style (at the same slots), see mapStyle
  private readonly atlas: Texture2D | RenderTexture;
  private readonly styleAtlas: Texture2D | RenderTexture;
  // BC1 or ETC2: the encoder of a shaded tile (farTileBc1.wgsl, farTileEtc2.wgsl) and the blocks it writes, copied into
  // the slot: per atlas. Both 8 bytes per block of 4 x 4. The cost of a tile of the atlas (RTX 3080, 128 tiles of a
  // zoom out from z9 to z16, the error against the shaded tile in PSNR): BC1 .0027 ms, 37.5 dB. ETC2 .060 ms, 38.2 dB,
  // the modes (part of the blocks, rms) planar 47% (1.1), differential 39% (3.9), T 7% (4.6), H 5% (5.0), individual 2%
  // (5.2). Every mode tried for every block: .061 ms, the same error (the skips of farTileEtc2.wgsl save little). Without
  // T and H: .042 ms, 37.7 dB. On a Galaxy S23 (Adreno 740, which has BC1 too, see useEtc2; 64 tiles from z12 to z15):
  // BC1 .024 ms, 38.6 dB; ETC2 1.97 ms, 38.9 dB, of which the plane .13 ms, ETC1 most of the rest; ETC1 with one step
  // (not 2) 1.18 ms, 38.6 dB; without T and H 1.51 ms, 38.2 dB
  private readonly encoder: { shader: ComputeShader; blocks: GPUBuffer[] } | null = null;
  private readonly slotsPerRow = ATLAS_WIDTH / TILE_TEXELS;
  private readonly slotCount = (ATLAS_WIDTH / TILE_TEXELS) * (ATLAS_HEIGHT / TILE_TEXELS);
  private readonly freeSlots: number[] = [];
  // by key
  private readonly entries = new Map<number, Entry>();
  private readonly vectors = new Map<number, VectorSource>();
  private readonly dems = new Map<number, DemSource>();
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
  private readonly hashBuffer: GPUBuffer;
  private readonly hash = new Uint32Array(HASH_SIZE * 4);
  // the entries changed since the table was written, see writeHash
  private hashDirty = true;
  // bound as the heights of a tile without an elevation tile
  private readonly flatDem: Texture2D;
  // bound as the gBuffer of the composite when there is none (see draw)
  private readonly noHoles: Texture2D;
  private readonly clearColor = new Color(0, 0, 0, 0);
  private readonly transform = new Vector4();
  private readonly demOffset = new Vector2();
  private readonly resolution = new Vector2();
  private readonly atlasSize = new Vector2(ATLAS_WIDTH, ATLAS_HEIGHT);
  // for setting vector uniforms (they copy the values), not new ones every frame
  private readonly scratch3 = new Vector3();
  private readonly scratch2 = new Vector2();
  private readonly view = {} as FarView;
  // log2 of the pixels a texel may be on the screen: up when the tiles in view don't fit the atlas, see update
  private lodBias = 0;
  // the levels coarser the view's tiles are asked for, on top of lodBias (see FLIGHT_VIEW_BIAS)
  private viewBias = 0;
  // What the tiles wanted were worked out for in the last update where it changed (see viewChanged), and the keys of
  // those tiles (lastWanted). A camera at rest wants the same tiles: they aren't selected again
  private readonly viewKey: number[] = [];
  private wantedKeys: number[] = [];
  // the keys of the tiles wanted whose sources are loaded but that aren't baked yet (see FarFlight.relightAtTop)
  private readonly loadOnly = new Set<number>();
  // all the tiles wanted are baked from their own sources with the shading of now: nothing to load or bake until the
  // tiles wanted or the shading change
  private settled = false;

  // the tiles are baked with this, see setShading
  private bakeVersion = 1;
  private shading: FarMapShading | null = null;
  private frame = 0;
  /** The level the view is at around the pivot, fractional (see levelAt). */
  public zoom = 0;
  /**
   * The part of the map style on the screen, by the zoom of the view (without lodBias: not with the tiles that fit the
   * atlas), the same in every tile, see mapStyleWeight.
   */
  public mapStyle = 0;
  // the exposure of the tiles' light times this, by the zoom of the view as mapStyle, see BOOST_FROM
  private boost = 1;
  /** The tiles baked in the last update. */
  public baked = 0;
  /** The edges of the tiles drawn, see farMapComposite.wgsl. */
  public debugTiles = false;

  // --- for the overlay (getOverlayStats): the tiles in view and wanted in the last update, its time, the jobs that
  // came back
  private lastLeaves: [number, number, number, number][] = [];
  private lastWanted: [number, number, number, number][] = [];
  private lastUpdate = -Infinity;
  private bakedTotal = 0;
  private jobCounts = { vector: 0, dem: 0, failed: 0 };
  private lastJob: FarJobRecord | null = null;
  private recentJobs: FarJobRecord[] = [];
  private static readonly RECENT_JOBS = 32;

  constructor(private renderer: Renderer, private projection: MapProjection, private tileService: OpenFreeMapTileService,
    sky: MapSky, private palette: FarMapPalette) {
    const features = renderer.device.features;
    const etc2 = FarMap.useEtc2 && features.has('texture-compression-etc2');
    const bc1 = features.has('texture-compression-bc') && !etc2;
    if (FarMap.compressAtlas && (bc1 || etc2)) {
      const name = bc1 ? 'farTileBc1' : 'farTileEtc2';
      const atlas = () => new Texture2D(renderer, ATLAS_WIDTH, ATLAS_HEIGHT, {
        format: bc1 ? 'bc1-rgba-unorm' : 'etc2-rgb8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.atlas = atlas();
      this.styleAtlas = atlas();
      const shader = new ComputeShader(renderer, name, bc1 ? bc1Shader : etc2Shader, { kernel: 'main', includes: [FAR_CONSTANTS] });
      // 8 bytes per block of 4 x 4
      const blocks = () => renderer.createBuffer(TILE_TEXELS * TILE_TEXELS / 2, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC, false, name);
      this.encoder = { shader, blocks: [blocks(), blocks()] };
    } else {
      this.atlas = new RenderTexture(renderer, ATLAS_WIDTH, ATLAS_HEIGHT, { formats: ['rgba8unorm'], depth: false });
      this.styleAtlas = new RenderTexture(renderer, ATLAS_WIDTH, ATLAS_HEIGHT, { formats: ['rgba8unorm'], depth: false });
    }
    for (let i = this.slotCount - 1; i >= 0; i--) this.freeSlots.push(i);
    this.albedoTarget = new RenderTexture(renderer, TILE_TEXELS * 2, TILE_TEXELS * 2, { formats: ['rgba8unorm', 'rgba8unorm'], depth: false });
    // lit, and the map style
    this.shadeTarget = new RenderTexture(renderer, TILE_TEXELS, TILE_TEXELS, { formats: ['rgba8unorm', 'rgba8unorm'], depth: false });
    this.flatDem = new Texture2D(renderer, 1, 1, { format: 'r32float' });
    this.flatDem.setData(new Float32Array(1), 1, 1);
    this.noHoles = new Texture2D(renderer, 1, 1, { format: 'rg32uint' });

    const layerCount = GROUND_LAYER + 1;
    this.layerInfoNear = renderer.createBuffer(layerCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farLayerInfoNear');
    this.layerInfoFar = renderer.createBuffer(layerCount * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farLayerInfoFar');
    this.hashBuffer = renderer.createBuffer(this.hash.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'farTiles');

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

    this.shadeMaterial = new VertexFragmentShader(renderer, 'farTileShade', shadeShader, { includes: [FAR_CONSTANTS, toneMap, skyAtmosphere, lightEncoding] });
    this.shadeMaterial.depthWriteEnabled = false;
    this.shadeMaterial.depthCompare = 'always';
    this.shadeMaterial.setBuffer('materialPalette', palette.buffer);
    this.shadeMaterial.setTexture('albedoTexture', this.albedoTarget.getView(0));
    this.shadeMaterial.setTexture('mapTexture', this.albedoTarget.getView(1));
    this.shadeMaterial.setFloat('groundIndex', palette.ground);
    this.shadeMaterial.setVector3('mapGround', hexColor(MAP_GROUND));
    sky.bind(this.shadeMaterial);

    this.compositeMaterial = new VertexFragmentShader(renderer, 'farMapComposite', compositeShader, { includes: [FAR_CONSTANTS, toneMap, skyAtmosphere, lightEncoding] });
    sky.bind(this.compositeMaterial);
    this.compositeMaterial.depthWriteEnabled = false;
    this.compositeMaterial.depthCompare = 'always';
    this.compositeMaterial.setAlphaBlending();
    this.compositeMaterial.setTexture('atlas', this.atlas);
    this.compositeMaterial.setTexture('styleAtlas', this.styleAtlas);
    this.compositeMaterial.setSampler('atlasSampler', renderer.device.createSampler({
      magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge',
    }));
    this.compositeMaterial.setBuffer('tiles', this.hashBuffer);
    this.compositeMaterial.setFloat('slotsPerRow', this.slotsPerRow);
    this.compositeMaterial.setVector2('atlasSize', this.atlasSize);
    this.compositeMaterial.setVector3('spaceColor', hexColor(SPACE_COLOR));
    this.compositeMaterial.setVector3('northPoleColor', hexColor(NORTH_POLE_COLOR));
    this.compositeMaterial.setVector3('southPoleColor', hexColor(SOUTH_POLE_COLOR));
  }

  /**
   * The shading of the 3D map, every frame: when it changed since the tiles were baked, they are baked again (as they
   * come into view), see the class. Not for the contrast and the tone mapping: the composite applies them (the tiles hold
   * linear light, see farLightEncoding.wgsl).
   */
  public setShading(shading: FarMapShading): void {
    this.compositeMaterial.setFloat('distanceFog', shading.distanceFog);
    this.compositeMaterial.setFloat('viewDistanceMax', shading.viewDistanceMax);
    this.compositeMaterial.setFloat('displayContrast', shading.contrast);
    this.compositeMaterial.setFloat('displayToneMap', shading.toneMap ? 1 : 0);
    this.compositeMaterial.setVector3('lightDirection', shading.lightDirection);
    const last = this.shading;
    const same = last != null && last.lightDirection.x === shading.lightDirection.x && last.lightDirection.y === shading.lightDirection.y &&
      last.lightDirection.z === shading.lightDirection.z && last.exposure === shading.exposure &&
      last.skyLight === shading.skyLight && last.skyVersion === shading.skyVersion &&
      last.paletteVersion === shading.paletteVersion && last.layers.every((on, i) => on === shading.layers[i]);
    if (same) return;
    this.shading = { ...shading, lightDirection: shading.lightDirection.clone(), layers: [...shading.layers] };
    this.bakeVersion++;
    this.settled = false;
    const m = this.shadeMaterial;
    m.setVector3('lightDirection', shading.lightDirection);
    m.setFloat('skyLight', shading.skyLight);
    m.setFloat('exposure', shading.exposure);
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
   * The tiles of the view of the camera on the globe (selectTiles), what is asked of the workers, what is baked, and
   * the table the composite finds them in. Returns whether what draw shows changed: new tiles.
   * flight: a flight under way. The tiles of the place it leaves first (before the base levels: those are 42 jobs, the
   * crossfade came before they were done and showed only them), while it climbs out of the 3D map: the crossfade fades
   * into them, and they are few. Then the base levels, those of the view in the crossfade (viewFirst),
   * then those of the destination, coarse before fine (the way the camera comes down), so they are there when it
   * arrives, then the rest of the view.
   * viewTiles (default true): false before the band (the 3D map only, a flight on its way up): only the base levels and
   * the flight's tiles, the view there would want the finest level all over the 3D map.
   * held: the far map stays over the 3D map while its tiles load (FarMapLayer.updateBand), for a second or 2. The view
   * of a flight, and the held one, is asked for coarser (FLIGHT_VIEW_BIAS).
   * A camera at rest wants the same tiles: they are selected again only when the view changed (viewChanged), and once
   * they are all baked (settled) nothing is asked for or baked until it or the shading changes.
   */
  public update(camera: MapCamera, globe: GlobeFrame, canvasWidth: number, canvasHeight: number, options: FarUpdateOptions = {}): boolean {
    const flight = options.flight ?? null, view = options.viewTiles ?? true;
    this.frame++;
    this.viewBias = flight || options.held ? FLIGHT_VIEW_BIAS : 0;
    this.setView(camera, globe, canvasWidth, canvasHeight);
    if (this.viewChanged(flight, view)) {
      this.lastLeaves = view ? this.selectTiles() : [];
      this.lastWanted = this.wantedOrder(this.lastLeaves, flight);
      this.wantedKeys = this.lastWanted.map(([z, x, y]) => key(z, x, y));
      this.settled = false;
    }
    const leaves = this.lastLeaves;
    // too many tiles for the atlas: coarser ones from the next frame on, back to the finest when there is room again
    if (leaves.length > this.slotCount * VIEW_SLOTS) this.lodBias += .25;
    else if (view && leaves.length < this.slotCount * VIEW_SLOTS * .5) this.lodBias = Math.max(this.lodBias - .05, 0);

    // in use: not the ones a slot is taken from (see takeSlot)
    for (const k of this.wantedKeys) {
      const entry = this.entries.get(k);
      if (entry) entry.used = this.frame;
    }
    this.baked = 0;
    if (!this.settled) this.bakeWanted();
    this.bakedTotal += this.baked;
    this.lastUpdate = performance.now();
    this.evictSources();
    this.writeHash();
    return this.baked > 0;
  }

  /**
   * Whether the view, the flight or the biases differ from the last update's (what selectTiles and wantedOrder work
   * from), and remembers them.
   */
  private viewChanged(flight: FarFlight | null, view: boolean): boolean {
    const v = this.view;
    const destination = flight?.destination, origin = flight?.origin;
    const now = [
      ...v.eye, ...v.forward, ...v.right, ...v.up, v.tanHalf, v.aspect, v.radius, v.pixelAngle, v.metersPerUnit,
      v.globe.lat, v.globe.lng, this.lodBias, this.viewBias, view ? 1 : 0,
      flight ? 1 : 0, destination?.lat ?? 0, destination?.lng ?? 0, origin ? 1 : 0, origin?.lat ?? 0, origin?.lng ?? 0,
      flight?.viewFirst ? 1 : 0, flight?.relightAtTop ? 1 : 0,
    ];
    const last = this.viewKey;
    if (now.length === last.length && now.every((value, i) => value === last[i])) return false;
    last.length = 0;
    last.push(...now);
    return true;
  }

  /**
   * The tiles wanted for the leaves in view and the flight, in the order they are asked for and baked (see update).
   * Sets loadOnly: the destination's tiles out of view while the light is still to change (FarFlight.relightAtTop).
   */
  private wantedOrder(leaves: [number, number, number, number][], flight: FarFlight | null): [number, number, number, number][] {
    // the tiles wanted, in the order they are asked for and baked: the base levels, then nearest first, coarse before
    // fine at the same distance (the ancestors of the tiles in view, with the distance of their nearest one: the
    // composite mixes the levels around the one a pixel wants). Not all of a level before the next: the many
    // coarse tiles toward the horizon each need their own elevation tile, and held back the ones under the camera for
    // 12 s after zooming out of the band (Beijing; 1.5 s now)
    const wanted = new Map<number, [number, number, number, number]>();
    for (let z = 0; z <= BASE_LEVEL_MAX; z++) {
      const n = 1 << z;
      for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) wanted.set(key(z, x, y), [z, x, y, 0]);
    }
    // all the ancestors: a tile not loaded yet is baked from the nearest one's sources (see STAND_INS_PER_FRAME), and
    // they are few. Up to one wanted at a distance as near already: so are its ancestors
    for (const [z, x, y, d] of leaves) {
      for (let up = 0; z - up > BASE_LEVEL_MAX; up++) {
        const k = key(z - up, x >> up, y >> up);
        const known = wanted.get(k);
        if (known && known[3] <= d) break;
        wanted.set(k, [z - up, x >> up, y >> up, d]);
      }
    }
    let order = [...wanted.values()].sort((a, b) => a[3] - b[3] || a[0] - b[0]);
    this.loadOnly.clear();
    if (flight) {
      const base = order.filter((t) => t[0] <= BASE_LEVEL_MAX);
      const rest = order.filter((t) => t[0] > BASE_LEVEL_MAX);
      const origin = flight.origin ? this.destinationTiles(flight.origin.lat, flight.origin.lng) : [];
      const destination = this.destinationTiles(flight.destination.lat, flight.destination.lng);
      if (flight.relightAtTop) {
        // the ones in view (or of the place left, shown in the climb) are baked: they show now
        const shown = new Set(origin.map(([z, x, y]) => key(z, x, y)));
        for (const [z, x, y] of destination) {
          const k = key(z, x, y);
          if (!wanted.has(k) && !shown.has(k)) this.loadOnly.add(k);
        }
      }
      const groups = flight.viewFirst ? [origin, base, rest, destination] : [origin, base, destination, rest];
      // each tile once, where it first comes
      const seen = new Set<number>();
      order = [];
      for (const group of groups) {
        for (const t of group) {
          const k = key(t[0], t[1], t[2]);
          if (seen.has(k)) continue;
          seen.add(k);
          order.push(t);
        }
      }
    }
    return order;
  }

  /**
   * Bakes what it can of the tiles wanted (lastWanted), and asks the workers for the sources they wait for. First the
   * tiles that have none or a stand-in, from their own sources, else a stand-in from those of ancestors (one from nearer
   * ancestors than the one it has); then the ones baked with another shading. Settled when none of them was left to do.
   */
  private bakeWanted(): void {
    const order = this.lastWanted, keys = this.wantedKeys;
    let standIns = 0, pending = 0;
    for (const pass of [0, 1]) {
      for (let i = 0; i < order.length; i++) {
        const [z, x, y] = order[i];
        const entry = this.entries.get(keys[i]);
        if (pass === 0 ? entry !== undefined && !entry.standIn : !entry || entry.version === this.bakeVersion) continue;
        pending++;
        const ready = this.prepare(z, x, y);
        // its sources only (prepare keeps them), see FarFlight.relightAtTop
        if (this.loadOnly.has(keys[i])) continue;
        if (ready && this.baked < BAKES_PER_FRAME) {
          if (this.bake(z, x, y, this.sources(z, x, y)!, false)) this.baked++;
          continue;
        }
        if (pass === 1 || standIns >= STAND_INS_PER_FRAME) continue;
        // out of bakes: one with its own sources, as a stand-in would be
        if (ready) {
          if (this.bake(z, x, y, this.sources(z, x, y)!, false)) standIns++;
          continue;
        }
        const sources = this.sources(z, x, y);
        if (!sources) continue;
        const was = entry?.standIn;
        const dem = sources.dem ? sources.dem[0] : -1;
        if (was && entry.version === this.bakeVersion && sources.vector[0] <= was.vector && dem <= was.dem) continue;
        if (this.bake(z, x, y, sources, true)) standIns++;
      }
    }
    this.baked += standIns;
    this.settled = pending === 0;
  }

  /** What the overlay shows (TileStreamerOverlay), see the class. Goes over the tiles wanted, so only for it. */
  public getOverlayStats(): FarMapStats {
    let inViewBaked = 0, inViewStandIn = 0, inViewMissing = 0;
    for (const [z, x, y] of this.lastLeaves) {
      const entry = this.entries.get(key(z, x, y));
      if (!entry) inViewMissing++;
      else if (entry.standIn) inViewStandIn++;
      else inViewBaked++;
    }
    let queued = 0, retry = 0, loading = 0, toBake = 0, stale = 0;
    for (let i = 0; i < this.lastWanted.length; i++) {
      const [z, x, y] = this.lastWanted[i];
      const entry = this.entries.get(this.wantedKeys[i]);
      if (entry && !entry.standIn) {
        if (entry.version !== this.bakeVersion) stale++;
        continue;
      }
      const state = this.sourceState(z, x, y);
      if (state === 'unrequested') queued++;
      else if (state === 'failed') retry++;
      else if (state === 'loading') loading++;
      else toBake++;
    }
    const vectors = { ready: 0, empty: 0, loading: 0, failed: 0, max: VECTOR_CACHE_MAX, bytes: 0 };
    for (const s of this.vectors.values()) {
      vectors[s.state]++;
      vectors.bytes += s.bytes;
    }
    const dems = { ready: 0, flat: 0, loading: 0, failed: 0, max: DEM_CACHE_MAX, bytes: 0 };
    for (const s of this.dems.values()) {
      if (s.state === 'ready' && !s.texture) dems.flat++;
      else dems[s.state]++;
      if (s.texture) dems.bytes += DEM_BORDERED * DEM_BORDERED * 4;
    }
    return {
      active: performance.now() - this.lastUpdate < 1000,
      zoom: this.zoom,
      lodBias: this.lodBias,
      inView: this.lastLeaves.length, inViewBaked, inViewStandIn, inViewMissing,
      wanted: this.lastWanted.length, queued, retry, loading, toBake, stale,
      jobs: this.workers.inFlight,
      jobsMax: IN_FLIGHT_MAX,
      workers: this.workers.size,
      baked: this.baked,
      bakedTotal: this.bakedTotal,
      slots: [this.entries.size, this.slotCount],
      // the 2 atlases, BC1 or ETC2: half a byte per texel
      atlasBytes: 2 * ATLAS_WIDTH * ATLAS_HEIGHT * (this.encoder ? .5 : 4),
      vectors, dems,
      vectorJobs: this.jobCounts.vector,
      demJobs: this.jobCounts.dem,
      failedJobs: this.jobCounts.failed,
      last: this.lastJob,
      recent: this.recentJobs,
    };
  }

  /**
   * For the overlay: whether the sources tile z/x/y is baked from (as prepare has them) are all loaded, one is loading,
   * one failed and waits to be asked for again, or one isn't asked for yet. Asks for none.
   */
  private sourceState(z: number, x: number, y: number): 'ready' | 'loading' | 'failed' | 'unrequested' {
    const dem = demSource(z, x, y);
    const states = [this.vectorFor(z, x, y).source?.state, dem ? this.dems.get(key(...dem))?.state : 'ready'];
    if (states.includes(undefined)) return 'unrequested';
    if (states.includes('failed')) return 'failed';
    if (states.includes('loading')) return 'loading';
    return 'ready';
  }

  /** A job that came back, for the overlay. started: performance.now() when it was asked for. */
  private recordJob(k: number, kind: 'vector' | 'dem', started: number, reply: FarWorkerReply): void {
    const failed = reply.type === 'error';
    if (failed) this.jobCounts.failed++;
    else this.jobCounts[kind]++;
    const result = failed ? 'failed'
      : reply.type === 'vector' ? (reply.empty ? 'empty' : 'ready')
      : reply.type === 'dem' && !reply.heights ? 'flat' : 'ready';
    const record: FarJobRecord = { key: unkey(k).join('/'), kind, result, ms: performance.now() - started, times: failed ? null : reply.times };
    this.lastJob = record;
    this.recentJobs.push(record);
    if (this.recentJobs.length > FarMap.RECENT_JOBS) this.recentJobs.shift();
  }

  /** The tiles of the place a flight goes to (or leaves), coarse before fine (see DESTINATION_LEVEL_MAX). z, x, y and 0. */
  private destinationTiles(lat: number, lng: number): [number, number, number, number][] {
    const tiles: [number, number, number, number][] = [];
    const mx = (lng + 180) / 360, my = mercatorY(Math.max(Math.min(lat, 85.05), -85.05) * Math.PI / 180);
    for (let z = BASE_LEVEL_MAX + 1; z <= DESTINATION_LEVEL_MAX; z++) {
      const n = 1 << z;
      const cx = Math.floor(mx * n), cy = Math.floor(my * n);
      const ring = z >= DESTINATION_RING_LEVEL ? 1 : 0;
      for (let dy = -ring; dy <= ring; dy++) {
        const y = cy + dy;
        if (y < 0 || y >= n) continue;
        for (let dx = -ring; dx <= ring; dx++) tiles.push([z, ((cx + dx) % n + n) % n, y, 0]);
      }
    }
    return tiles;
  }

  /** The camera of this frame relative to the pivot on the globe, for selectTiles, draw and project. */
  private setView(camera: MapCamera, globe: GlobeFrame, canvasWidth: number, canvasHeight: number): void {
    const v = this.view;
    const back = camera.worldForward, right = camera.worldRight, up = camera.worldUp;
    const d = camera.distance;
    v.globe = globe;
    v.eye = [back.x * d, back.y * d, back.z * d];
    v.forward = [-back.x, -back.y, -back.z];
    v.right = [right.x, right.y, right.z];
    v.up = [up.x, up.y, up.z];
    v.tanHalf = Math.tan(camera.projection.FOV * .5);
    v.aspect = camera.projection.aspectRatio;
    v.radius = globeRadius(this.projection);
    // the radians of a pixel, for at most PIXEL_BUDGET pixels
    const budgetScale = Math.min(1, Math.sqrt(PIXEL_BUDGET / Math.max(canvasWidth * canvasHeight, 1)));
    v.pixelAngle = 2 * v.tanHalf / Math.max(canvasHeight * budgetScale, 1);
    v.metersPerUnit = this.projection.metersPerUnit;
    // the level at the pivot, as the composite has it (levelAt)
    this.zoom = Math.max(this.levelAt(d, globe.lat), 0);
    const viewZoom = this.levelAt(d, globe.lat, 0);
    this.mapStyle = mapStyleWeight(viewZoom);
    this.boost = boostAt(viewZoom);
  }

  /** The level whose texels are a pixel (times the bias) at the distance (world units) at the latitude. */
  private levelAt(distance: number, lat: number, lodBias = this.lodBias): number {
    const v = this.view;
    const texelMeters = distance * v.pixelAngle * v.metersPerUnit * Math.pow(2, lodBias);
    return Math.log2(EARTH_CIRCUMFERENCE_M * Math.cos(lat * Math.PI / 180) / (TILE_TEXELS * texelMeters));
  }

  /**
   * The tiles the view needs: down the quadtree of the pyramid from the world, a tile is split while its texels are
   * larger than a pixel (times the bias) where it is nearest to the eye, and left out when it is all past the horizon
   * (its angle from the point under the eye less its own angular radius is more than the horizon's) or out of the view
   * (its 3 x 3 points all past one edge of it; not for the 3 coarsest levels, they curve too much for that). Returns
   * the leaves, z, x, y and the distance.
   */
  private selectTiles(): [number, number, number, number][] {
    const v = this.view;
    const { eye, forward, right, up, tanHalf, aspect, radius: r, globe } = v;
    const leaves: [number, number, number, number][] = [];
    // the point of the globe under the eye, and the eye's height over it
    const nadir = globe.localToUnit(eye, r);
    const nadirLat = Math.asin(nadir[2]), nadirLng = Math.atan2(nadir[1], nadir[0]);
    const nadirX = (nadirLng + Math.PI) / (2 * Math.PI), nadirY = mercatorY(nadirLat);
    const height = Math.hypot(eye[0], eye[1] + r, eye[2]) - r;
    // the angle from the point under the eye to its horizon
    const horizon = Math.acos(r / (r + Math.max(height, 0)));
    const angle = (a: Vec3, b: Vec3) => Math.acos(Math.max(-1, Math.min(1, a[0] * b[0] + a[1] * b[1] + a[2] * b[2])));
    // the composite has only lodBias: where the view's tiles are coarser (viewBias) it shows them in place of the finer
    const threshold = Math.pow(2, this.lodBias + this.viewBias);
    const stack: [number, number, number][] = [[0, 0, 0]];
    const points: Vec3[] = [];
    while (stack.length) {
      const [z, x, y] = stack.pop()!;
      const n = 1 << z;
      points.length = 0;
      const units: Vec3[] = [];
      for (let j = 0; j <= 2; j++) {
        const lat = mercatorLat((y + j / 2) / n) * 180 / Math.PI;
        for (let i = 0; i <= 2; i++) {
          const u = latLngToUnit(lat, (x + i / 2) / n * 360 - 180);
          units.push(u);
          points.push(globe.unitToLocal(u, r));
        }
      }
      // the middle point, and the tile's angular radius around it
      let tileRadius = 0;
      for (const u of units) tileRadius = Math.max(tileRadius, angle(units[4], u));
      const front = angle(units[4], nadir) - tileRadius < horizon + 1e-4;
      let dist = Infinity, behind = false;
      let left = true, rightOut = true, below = true, above = true;
      for (const p of points) {
        const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
        dist = Math.min(dist, Math.hypot(dx, dy, dz));
        const depth = dx * forward[0] + dy * forward[1] + dz * forward[2];
        if (depth <= 0) {
          behind = true;
          continue;
        }
        const sx = (dx * right[0] + dy * right[1] + dz * right[2]) / (depth * tanHalf * aspect);
        const sy = (dx * up[0] + dy * up[1] + dz * up[2]) / (depth * tanHalf);
        left &&= sx < -1; rightOut &&= sx > 1; below &&= sy < -1; above &&= sy > 1;
      }
      if (z > BASE_LEVEL_MAX && (!front || (!behind && (left || rightOut || below || above)))) continue;
      // the eye over the tile: its nearest point is the one under it
      if (nadirX * n >= x && nadirX * n < x + 1 && nadirY * n >= y && nadirY * n < y + 1) dist = Math.min(dist, height);
      const lat = mercatorLat((y + .5) / n);
      const texelUnits = EARTH_CIRCUMFERENCE_M * Math.cos(lat) / (n * TILE_TEXELS) / v.metersPerUnit;
      if (z < LEVEL_MAX && texelUnits > threshold * Math.max(dist, 1e-6) * v.pixelAngle) {
        for (let k = 0; k < 4; k++) stack.push([z + 1, x * 2 + (k & 1), y * 2 + (k >> 1)]);
      } else {
        leaves.push([z, x, y, dist]);
      }
    }
    return leaves;
  }

  /**
   * Where lat / lng is on the screen (NDC, y up), null where it isn't in view: behind the horizon of the globe or the
   * camera. With the view of the last update.
   */
  public project(lat: number, lng: number): { x: number; y: number } | null {
    const { eye, forward, right, up, tanHalf, aspect, radius: r, globe } = this.view;
    const p = globe.unitToLocal(latLngToUnit(lat, lng), r);
    const dx = p[0] - eye[0], dy = p[1] - eye[1], dz = p[2] - eye[2];
    if (dx * p[0] + dy * (p[1] + r) + dz * p[2] >= 0) return null;
    const depth = dx * forward[0] + dy * forward[1] + dz * forward[2];
    if (depth <= 0) return null;
    return {
      x: (dx * right[0] + dy * right[1] + dz * right[2]) / (depth * tanHalf * aspect),
      y: (dx * up[0] + dy * up[1] + dz * up[2]) / (depth * tanHalf),
    };
  }

  /**
   * The source of the vector layers of tile z/x/y: the vector tile of its ancestor VECTOR_LEVEL_OFFSET levels up, at
   * most at VECTOR_ZOOM_MAX.
   */
  private vectorSource(z: number, x: number, y: number): [number, number, number] {
    const shift = z - Math.min(Math.max(z - VECTOR_LEVEL_OFFSET, 0), VECTOR_ZOOM_MAX);
    return [z - shift, x >> shift, y >> shift];
  }

  /**
   * The vector tile tile z/x/y waits for: its vectorSource, or over the empty ones (the server has none there) the
   * nearest ancestor's that isn't, and that tile's source (undefined: not asked for yet). use: marks the sources on the
   * way used (see prepare).
   */
  private vectorFor(z: number, x: number, y: number, use = false): { tile: [number, number, number]; source: VectorSource | undefined } {
    let [vz, vx, vy] = this.vectorSource(z, x, y);
    let source = this.vectors.get(key(vz, vx, vy));
    if (use && source) source.used = this.frame;
    while (source?.state === 'empty' && vz > 0) {
      vz--; vx >>= 1; vy >>= 1;
      source = this.vectors.get(key(vz, vx, vy));
      if (use && source) source.used = this.frame;
    }
    return { tile: [vz, vx, vy], source };
  }

  /**
   * Whether tile z/x/y can be baked: its vector tile (or the ancestor's that stands in for an empty one) and its
   * elevation tile are loaded. Asks the workers for what isn't (while fewer than IN_FLIGHT_MAX jobs are under way).
   * Marks the ones it has used: what a tile waits for stays (evictSources), also when it isn't baked in this frame.
   */
  private prepare(z: number, x: number, y: number): boolean {
    let ready = true;
    const { tile, source } = this.vectorFor(z, x, y, true);
    if (!source || (source.state === 'failed' && performance.now() - source.failedAt > RETRY_MS)) {
      this.requestVector(...tile);
      ready = false;
    } else if (source.state !== 'ready' && source.state !== 'empty') {
      ready = false;
    }
    const ds = demSource(z, x, y);
    if (!ds) return ready;
    const dem = this.dems.get(key(...ds));
    if (dem) dem.used = this.frame;
    if (!dem || (dem.state === 'failed' && performance.now() - dem.failedAt > RETRY_MS)) {
      this.requestDem(...ds);
      ready = false;
    } else if (dem.state !== 'ready') {
      ready = false;
    }
    return ready;
  }

  /**
   * The sources tile z/x/y is baked from: of the vector tiles its own (or the ancestor's at VECTOR_ZOOM_MAX) or the
   * nearest loaded ancestor's (over the empty ones), of the elevation tiles likewise, null for none (flat). Null when
   * no vector tile is there: no stand-in. Marks them used: the ancestors of the tiles that wait for theirs stay.
   */
  private sources(z: number, x: number, y: number): Sources | null {
    let [vz, vx, vy] = this.vectorSource(z, x, y);
    for (;; vz--, vx >>= 1, vy >>= 1) {
      const source = this.vectors.get(key(vz, vx, vy));
      if (source?.state === 'ready') {
        source.used = this.frame;
        break;
      }
      if (vz === 0) return null;
    }
    let dem: [number, number, number] | null = null;
    for (let dz = Math.min(z, DEM_ZOOM_MAX); dz >= DEM_ZOOM_MIN; dz--) {
      const shift = z - dz;
      const source = this.dems.get(key(dz, x >> shift, y >> shift));
      if (source?.state === 'ready') {
        source.used = this.frame;
        dem = [dz, x >> shift, y >> shift];
        break;
      }
    }
    return { vector: [vz, vx, vy], dem };
  }

  private requestVector(z: number, x: number, y: number): void {
    if (this.workers.inFlight >= IN_FLIGHT_MAX) return;
    const k = key(z, x, y);
    const source: VectorSource = { state: 'loading', mesh: null, borders: null, used: this.frame, failedAt: 0, bytes: 0 };
    this.vectors.set(k, source);
    const url = this.tileService.tileUrl({ z, x, y });
    const started = performance.now();
    void this.workers.run({ type: 'vector', url, z, x, y, buildings: z >= BUILDINGS_ZOOM_MIN, borders: MAP_BORDERS }).then((reply) => {
      this.recordJob(k, 'vector', started, reply);
      if (this.vectors.get(k) !== source) return;
      if (reply.type !== 'vector') {
        source.state = 'failed';
        source.failedAt = performance.now();
        return;
      }
      // (a tile that isn't empty has the quad of the ground at least)
      if (reply.empty) {
        source.state = 'empty';
        return;
      }
      const mesh = (vertices: Float32Array, indices: Uint32Array) => {
        const m = new Mesh(this.renderer);
        m.setAttribute('position', 3, vertices);
        m.setIndices(indices, 'uint32');
        return m;
      };
      source.mesh = mesh(reply.vertices, reply.indices);
      source.bytes = reply.vertices.byteLength + reply.indices.byteLength;
      if (reply.borderIndices.length) {
        source.borders = mesh(reply.borderVertices, reply.borderIndices);
        source.bytes += reply.borderVertices.byteLength + reply.borderIndices.byteLength;
      }
      source.state = 'ready';
    });
  }

  private requestDem(z: number, x: number, y: number): void {
    if (this.workers.inFlight >= IN_FLIGHT_MAX) return;
    const k = key(z, x, y);
    const source: DemSource = { state: 'loading', texture: null, used: this.frame, failedAt: 0 };
    this.dems.set(k, source);
    const started = performance.now();
    void this.workers.run({ type: 'dem', z, x, y }).then((reply) => {
      this.recordJob(k, 'dem', started, reply);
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

  /**
   * Bakes tile z/x/y into its slot from the sources (see sources). standIn: those of ancestors (see update), without
   * the borders (drawn from an ancestor they would be as many times wider). False when no slot is free.
   */
  private bake(z: number, x: number, y: number, sources: Sources, standIn: boolean): boolean {
    const k = key(z, x, y);
    let entry = this.entries.get(k);
    if (!entry) {
      const slot = this.takeSlot();
      if (slot < 0) return false;
      entry = { slot, version: 0, used: this.frame, standIn: null };
      this.entries.set(k, entry);
      this.hashDirty = true;
    }
    entry.version = this.bakeVersion;
    entry.standIn = standIn ? { vector: sources.vector[0], dem: sources.dem ? sources.dem[0] : -1 } : null;
    const renderer = this.renderer;

    // the layers
    renderer.startRenderPass(this.albedoTarget, { colorClear: true, clearColor: this.clearColor, depthClear: false }, 0, 'farTileAlbedo');
    const [vz, vx, vy] = sources.vector;
    const source = this.vectors.get(key(vz, vx, vy))!;
    if (source.mesh) {
      const levels = z - vz;
      const size = Math.pow(2, -levels);
      const mask = (1 << levels) - 1;
      this.transform.setValues((x & mask) * size, (y & mask) * size, size, size);
      this.albedoMaterial.setVector4('transform', this.transform);
      // by the zoom of the vector tile: the one the buildings are in or not
      this.albedoMaterial.setBuffer('layerInfo', vz >= BUILDINGS_ZOOM_MIN ? this.layerInfoNear : this.layerInfoFar);
      renderer.draw(source.mesh, this.albedoMaterial);
      if (MAP_BORDERS && !standIn && source.borders) {
        this.borderMaterial.setVector4('transform', this.transform);
        renderer.draw(source.borders, this.borderMaterial);
      }
    }

    // the light
    const shift = sources.dem ? z - sources.dem[0] : 0;
    const dem = sources.dem ? this.dems.get(key(...sources.dem))! : null;
    const m = this.shadeMaterial;
    const demScale = Math.pow(2, -shift);
    const mask = (1 << shift) - 1;
    m.setTexture('demTexture', dem?.texture ?? this.flatDem);
    m.setFloat('demValid', dem?.texture ? 1 : 0);
    m.setVector2('demOffset', this.demOffset.setValues((x & mask) * DEM_SIZE * demScale, (y & mask) * DEM_SIZE * demScale));
    m.setFloat('demScale', demScale);
    m.setFloat('relief', reliefScale(z));
    m.setFloat('demPixelMeters', EARTH_CIRCUMFERENCE_M / (DEM_SIZE * Math.pow(2, z - shift)));
    m.setFloat('mercatorY', y / Math.pow(2, z));
    m.setFloat('mercatorYStep', 1 / (TILE_TEXELS * Math.pow(2, z)));
    renderer.blit(null, this.shadeTarget, m);

    // into the slot of each atlas: compressed to BC1 or ETC2 (the blocks buffers are used again by the next bake, after
    // these copies in the same command encoder), or copied
    const slotX = (entry.slot % this.slotsPerRow) * TILE_TEXELS, slotY = Math.floor(entry.slot / this.slotsPerRow) * TILE_TEXELS;
    const atlases = [this.atlas, this.styleAtlas];
    const compress = this.encoder;
    if (compress) {
      for (let i = 0; i < 2; i++) {
        compress.shader.setTexture('source', this.shadeTarget.getView(i));
        compress.shader.setBuffer('blocks', compress.blocks[i]);
        // workgroups of 8 x 8 blocks of 4 x 4 texels
        renderer.dispatchCompute(compress.shader, TILE_TEXELS / 4 / 8, TILE_TEXELS / 4 / 8);
      }
      renderer.endPasses();
      const encoder = renderer.start();
      for (let i = 0; i < 2; i++) {
        encoder.copyBufferToTexture(
          { buffer: compress.blocks[i], bytesPerRow: TILE_TEXELS / 4 * 8, rowsPerImage: TILE_TEXELS / 4 },
          { texture: atlases[i].gpuTexture, origin: [slotX, slotY, 0] }, [TILE_TEXELS, TILE_TEXELS, 1],
        );
      }
    } else {
      renderer.endPasses();
      const encoder = renderer.start();
      for (let i = 0; i < 2; i++) {
        encoder.copyTextureToTexture(
          { texture: this.shadeTarget.getGPUTexture(i) }, { texture: atlases[i].gpuTexture, origin: [slotX, slotY, 0] }, [TILE_TEXELS, TILE_TEXELS, 1],
        );
      }
    }
    return true;
  }

  /**
   * A free slot, else the one of the tile used longest ago that isn't wanted in this frame nor shown in the last (an
   * ancestor in place of a tile not baked yet, see writeHash). -1 for none.
   */
  private takeSlot(): number {
    const free = this.freeSlots.pop();
    if (free !== undefined) return free;
    let oldestKey: number | null = null, oldest = this.frame - 1;
    for (const [k, entry] of this.entries) {
      if (entry.used < oldest) {
        oldest = entry.used;
        oldestKey = k;
      }
    }
    if (oldestKey === null) return -1;
    const slot = this.entries.get(oldestKey)!.slot;
    this.entries.delete(oldestKey);
    this.hashDirty = true;
    return slot;
  }

  /** The vector and elevation tiles over their caps out, the ones used longest ago first (not the ones loading). */
  private evictSources(): void {
    const evict = <T extends { state: string; used: number }>(map: Map<number, T>, max: number, destroy: (source: T) => void) => {
      if (map.size <= max) return;
      // not those of the base levels: the stand-ins of last resort (see STAND_INS_PER_FRAME)
      const done = [...map.entries()].filter(([k, s]) => s.state !== 'loading' && s.used < this.frame &&
        unkey(k)[0] > BASE_LEVEL_MAX).sort((a, b) => a[1].used - b[1].used);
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
   * The tiles in the atlas into the hash table the composite finds them in (farMapComposite.wgsl): per entry the
   * level + 1 (0: empty), x, y and the slot, at hashTile of the tile with linear probing. Only when an entry came or
   * went (hashDirty): a tile baked again keeps its slot.
   */
  private writeHash(): void {
    if (!this.hashDirty) return;
    this.hashDirty = false;
    const table = this.hash;
    table.fill(0);
    const mask = HASH_SIZE - 1;
    for (const [k, entry] of this.entries) {
      const [z, x, y] = unkey(k);
      let i = hashTile(z, x, y) & mask;
      for (let probe = 0; probe < HASH_PROBES && table[i * 4] !== 0; probe++) i = (i + 1) & mask;
      if (table[i * 4] !== 0) continue;
      table.set([z + 1, x, y, entry.slot], i * 4);
    }
    this.renderer.writeBuffer(this.hashBuffer, table);
  }

  /**
   * The far map onto the screen (over what is there), with alpha fade. update first, with the same camera.
   * fogStrength: the part of the distance fog of the 3D map drawn over it; atmosphere: of the haze of the globe's air,
   * see farMapComposite.wgsl. holes: the gBuffer of the 3D map under it (this frame's): where it has no surface (tiles
   * still loading) the far map is drawn whole, not with the fade, with the fog the 3D map would have there.
   */
  public draw(fade: number, fogStrength: number, atmosphere: number, holes: GPUTextureView | null = null): void {
    const m = this.compositeMaterial;
    m.setTexture('gBufferTexture', holes ?? this.noHoles);
    m.setFloat('holes', holes ? 1 : 0);
    const v = this.view;
    const vec = (a: Vec3) => this.scratch3.setValues(a[0], a[1], a[2]);
    m.setFloat('fogStrength', fogStrength);
    m.setFloat('atmosphere', atmosphere);
    m.setVector2('resolution', this.resolution.setValues(this.renderer.canvas.width, this.renderer.canvas.height));
    m.setVector3('cameraRight', vec(v.right));
    m.setVector3('cameraUp', vec(v.up));
    m.setVector3('cameraForward', vec(v.forward));
    m.setFloat('tanHalfFov', v.tanHalf);
    m.setFloat('aspect', v.aspect);
    m.setVector3('eye', vec(v.eye));
    m.setFloat('radius', v.radius);
    m.setFloat('pivotLat', v.globe.lat * Math.PI / 180);
    // the pivot in tiles of LEVEL_MAX, the whole tiles and the part of one apart (an f32 can't hold both)
    const n = Math.pow(2, LEVEL_MAX);
    const px = (v.globe.lng + 180) / 360 * n, py = mercatorY(v.globe.lat * Math.PI / 180) * n;
    m.setVector2('pivotTile', this.scratch2.setValues(Math.floor(px), Math.floor(py)));
    m.setVector2('pivotTileFraction', this.scratch2.setValues(px - Math.floor(px), py - Math.floor(py)));
    m.setFloat('metersPerUnit', v.metersPerUnit);
    m.setFloat('pixelAngle', v.pixelAngle);
    m.setFloat('lodBias', this.lodBias);
    m.setFloat('fade', fade);
    m.setFloat('mapStyle', this.mapStyle);
    m.setFloat('boost', this.boost);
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
    this.styleAtlas.destruct();
    this.albedoTarget.destruct();
    this.shadeTarget.destruct();
    this.flatDem.destruct();
    this.noHoles.destruct();
    this.layerInfoNear.destroy();
    this.layerInfoFar.destroy();
    this.hashBuffer.destroy();
    this.albedoMaterial.destruct();
    this.borderMaterial.destruct();
    this.mapColors.destroy();
    this.shadeMaterial.destruct();
    this.compositeMaterial.destruct();
    this.encoder?.shader.destruct();
    this.encoder?.blocks.forEach((b) => b.destroy());
  }
}
