import LogGL from 'webGPU-framework/renderer/core/LogGL';
import Renderer from 'webGPU-framework/renderer/render/Renderer';
import Mesh from 'webGPU-framework/renderer/mesh/Mesh';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import AABox from 'webGPU-framework/renderer/math/AABox';
import MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import Camera from 'webGPU-framework/renderer/camera/Camera';
import Transform from 'webGPU-framework/renderer/scene/Transform';
import Frustum from 'webGPU-framework/utils/camera/Frustum';
import Matrix4x4 from 'webGPU-framework/renderer/math/Matrix4x4';
import ParamGroup from 'webGPU-framework/utils/params/ParamGroup';
import ParamFloat from 'webGPU-framework/utils/params/ParamFloat';
import ParamBool from 'webGPU-framework/utils/params/ParamBool';
import { isMobile } from 'webGPU-framework/renderer/utils/Browser';
import MapProjection from './MapProjection';
import type { LatLngBounds, TileCoord } from './geo';
import type { BuildingInfo } from './worldGeometryCore';
import type { LayerRuntime } from '../rendering/layerDefs';
import type { WorldBuildingResult, WorldTileResult } from './worldGeometryCore';
import { createFullTerrainGrid } from './worldGeometryCore';
import type { WallAtlasMeshData } from '../debug/WallAtlasView';
import OpenFreeMapTileService from './OpenFreeMapTileService';
import WorldWorkerPool from './WorldWorkerPool';
import type ElevationClient from './ElevationClient';
import type TerrainHeightField from './TerrainHeightField';
import CityScene, { type TileRect } from '../city/CityScene';
import type TerrainLayerBuffer from '../rendering/TerrainLayerBuffer';
import { jobClock } from './jobTimes';
import type { JobTimes } from './jobTimes';
import { GRID_VERTEX_FLOATS, TERRAIN_LOD_MAX } from './terrainGrid';
import TileStreamerOverlay, { type FarMapStats, type TileJobRecord, type TileStreamerStats } from '../debug/TileStreamerOverlay';
import { netTotals } from '../debug/netStats';

/** What the streamer needs to request tiles and have them built: nothing of the GPU, see WorldTileStreamer.prefetch. */
export type WorldTileStreamerConfig = {
  projection: MapProjection;
  workerPool: WorldWorkerPool;
  tileService: OpenFreeMapTileService;
  onTileError?: (message: string) => void;
  /** Gets the heights of the terrain tiles, for what moves over the ground. */
  heightField?: TerrainHeightField;
};

/** Where the built tiles go, and the camera they are streamed around: see WorldTileStreamer.attach. */
export type WorldTileStreamerTargets = {
  renderer: Renderer;
  camera: MapCamera;
  layers: LayerRuntime[];
  meshBounds: Map<Mesh, AABox>;
  /** Gets the ray tracing data of the building tiles that come and go, see VirtualLightmap. */
  cityScene?: CityScene;
  /** Gets the road center lines of the terrain tiles that come and go, see CarTraffic. */
  roads?: RoadTileSink;
  /** Gets the ground meshes of the terrain tiles with heights (see setElevation). */
  ground?: TerrainLayerBuffer;
  /**
   * Gets the ground of the terrain tiles with heights at the full grid of their heights (createFullTerrainGrid), the same
   * at every level of detail: what TerrainSunMap draws, so the shadows of the hills don't change where a tile switches
   * its level (by up to the tolerance of that level, TERRAIN_TOLERANCE_M, which a low sun stretches many times along
   * the ground).
   */
  sunGround?: TerrainLayerBuffer;
  /**
   * Whether the far tiles (FLAT_LEVEL) may get their layers flat, for GroundAtlas to bake (see buildWorldTile
   * flatLayers): only while the atlas is on. Asked every frame, a change builds those tiles again.
   */
  flatLayers?: () => boolean;
};

// the level of detail of the ground (see WorldTileStreamer.terrainLevel) from which a tile gets its layers flat
const FLAT_LEVEL = TERRAIN_LOD_MAX;
// added to the level in terrainLevels, terrainWanted and QueuedTile.terrainLevel when the layers are flat: a tile then
// is built again when that changes, like for another level. Draped is finer: asked for before flat (see streamTiles)
const FLAT = 100;

/** The camera the tiles are streamed around: a MapCamera, or a PreviewCamera before there is one. */
export type StreamCamera = Camera & { pivot: Transform; distance: number };

/**
 * A camera at a distance from a pivot it looks at, as a PivotCamera has it, without a renderer or input: the view the
 * map will start with, for WorldTileStreamer.prefetch.
 */
export class PreviewCamera extends Camera {
  public readonly pivot = new Transform();

  /** pitch, yaw: the euler x and y of the pivot (radians). aspect: width / height of the view. */
  constructor(fov: number, near: number, far: number, public readonly distance: number, pitch: number, yaw: number, aspect: number) {
    super({ fov, nearPlane: near, farPlane: far });
    this.parent = this.pivot;
    this.setPositionValues(0, 0, distance);
    this.pivot.euler = new Vector3(pitch, yaw, 0);
    this.projection.aspectRatio = aspect;
  }
}

/** Takes the road center lines of the terrain tiles (WorldTileResult.roads), by tile key. */
export interface RoadTileSink {
  addTile(key: string, roads: Float32Array): void;
  removeTile(key: string): void;
  clear(): void;
}

/** margin: asked for ahead of the view, not in it (see PREFETCH_MARGIN): not a tile the view waits for. */
// terrainLevel: of the ground, see WorldTileStreamer.terrainLevel, + FLAT for flat layers. relevel: the tile has its
// ground, at another level
// record: of its job, for the overlay (see setOverlay)
type QueuedTile = {
  tile: TileCoord; key: string; terrain: boolean; city: boolean; margin: boolean; terrainLevel: number; relevel: boolean; timing?: TileTiming;
  record?: TileJobRecord;
};

/**
 * The way of a tile from wanted to drawn, see WorldTileStreamer.timings. All times in ms since the epoch (jobClock), 0:
 * not reached. A tile that was dropped on the way (cancelled, out of view) stays without the later ones.
 */
export type TileTiming = {
  key: string;
  // what the job was asked to build
  terrain: boolean;
  city: boolean;
  // the first frame the streamer wanted it (in view or in the margin ahead of it, and missing), it asked a worker for it
  wanted: number;
  requested: number;
  // the first frame it was seen in view while missing (wanted when it was asked for in view), 0: it came in before
  visible: number;
  // the steps in the workers (null for a job the fetch worker ended: no data), its result on the main thread
  times: JobTimes | null;
  arrived: number;
  // onTileResult: the ground uploaded, the buildings queued for finalizeCityMeshes, in the frame that started at applyFrame
  applyFrame: number;
  applyStart: number;
  applyEnd: number;
  // the frame that drew the ground first: submitted, its GPU work done
  groundSubmitted: number;
  groundGpu: number;
  // finalizeCityMeshes, in the frame that started at finalizeFrame, and the frame that drew the buildings first
  finalizeFrame: number;
  finalizeStart: number;
  finalizeEnd: number;
  citySubmitted: number;
  cityGpu: number;
};

/** A frame while the timings record, see WorldTileStreamer.frameTimings: its start, its submit and its GPU work done. */
export type FrameTiming = { start: number; submitted: number; gpu: number; ground: number; city: number };

/**
 * Streams OpenFreeMap vector tiles around the camera for {@link MapWorld}.
 *
 * Each z14 tile holds both ground layers and buildings, so a tile is fetched
 * once and the worker builds whatever is still missing for it (terrain and/or
 * buildings). Terrain goes into the shared per-layer {@link TerrainLayerBuffer}s;
 * buildings become one Mesh per tile with a recycled picking slot (for the
 * picking and the selection highlight).
 *
 * Requesting the tiles and building them (the fetches and the workers) needs no GPU: {@link prefetch} starts on the
 * tiles of the first view while the page still waits for its WebGPU device (half a second or more), {@link attach} then
 * gives the streamer where the built tiles go, and {@link update} runs it per frame from there on.
 */
export default class WorldTileStreamer {
  public static readonly FEATURE_STRIDE = 65536;
  private static readonly KEEP_MARGIN_TILES = 1;
  private static readonly RETRY_COOLDOWN_MS = 10000;
  private static readonly MAX_CITY_FINALIZE_PER_FRAME = 1;
  // The budget of applyTileResults per frame: the bytes of the ground uploaded, and the main thread time
  private static readonly RESULT_BYTES_PER_FRAME = 4 * 1048576;
  private static readonly RESULT_MS_PER_FRAME = 3;
  // The budgets times this while the map of a place first loads (see filling): the screen is empty, tiles on it sooner
  // are worth more than short frames. With the tiles of prefetch waiting for the first frame, 1 building tile per frame
  // took longer than building them did
  private static readonly FILL_BUDGET_SCALE = 4;
  // the load distance param before init made it (see prefetch), and its default
  private static readonly LOAD_DISTANCE = isMobile() ? 1.5 : 2;
  /**
   * The tiles in the view widened by this (the tangents of its half angles this many times larger) are asked for too,
   * after the ones in view: a drag or a turn of the camera finds most tiles it brings into view loaded or under way.
   * Asked for in view, a tile took 150 to 250 ms to be drawn (fetch, build, upload) while the view showed the ground
   * without it. 1: none. The view doesn't wait for them, see isViewIdle. Measured (video/tileLatency.mjs, Amsterdam),
   * the seconds tiles were in view while missing, ground + buildings: a drag of 5 camera distances per second 11.3 s
   * without, 2.9 with 1.5, 1.0 with 2; a turn in 3 s 18.5, 8.4 and 5.0. The tiles built: on the first load 20, 40
   * and 42, in the drag 53, 135 and 149.
   */
  public static PREFETCH_MARGIN = 1.5;
  /**
   * The level of detail of the ground of a tile, see terrainLevel: from this distance from the eye (in tile sizes, the
   * terrainLod param) on at level 1, from TERRAIN_LOD_STEP times it on at level 2 (TERRAIN_LOD_MAX of terrainGrid.ts).
   * Since the far layers come from the ground atlas, the level no longer shows in the gBuffer pass (4K, RTX 3080,
   * dist=1700 pitch=1.2): Amsterdam .296 ms with every tile at level 0, .294 at 1/2.5, .296 at 1.5/2; San Francisco
   * .184 / .184 / .183. What the coarser levels still save: the worker time of the draped layers (level 2 is built
   * flat, about 5.5 ms less per tile), and in Amsterdam the water reflections (.607 ms at level 0 against .54). A view
   * close to the ground has the tiles in it at level 0.
   */
  private static readonly TERRAIN_LOD_DISTANCE = 1.5;
  private static readonly TERRAIN_LOD_STEP = 2;
  // a tile keeps its level until its distance is this part past the threshold: the camera moving to and fro over it
  // doesn't build it again and again
  private static readonly TERRAIN_LOD_HYSTERESIS = .15;
  // Tallest buildings we expect, used for the tile-vs-frustum test.
  private static readonly MAX_BUILDING_HEIGHT_M = 400;
  // The range of the ground (m, relative to the projection center's) of the tile-vs-frustum test while its elevation tile
  // isn't loaded
  private static readonly UNKNOWN_GROUND_M: [number, number] = [-1000, 1000];

  // from attach on
  private renderer!: Renderer;
  private camera!: MapCamera;
  private layers: LayerRuntime[] = [];
  private meshBounds: Map<Mesh, AABox> = new Map();
  private projection: MapProjection;
  private pool: WorldWorkerPool;
  private tiles: OpenFreeMapTileService;
  private onTileError?: (message: string) => void;
  private cityScene?: CityScene;
  private roads?: RoadTileSink;
  private ground?: TerrainLayerBuffer;
  private sunGround?: TerrainLayerBuffer;
  // see WorldTileStreamerTargets.flatLayers. Before attach (prefetch): on, as the atlas is by default
  private flatLayersOn: () => boolean = () => true;
  private flatLayers = true;
  private heightField?: TerrainHeightField;
  // the heights of the ground, null: the flat ground at 0. See setElevation
  private elevation: ElevationClient | null = null;

  // --- tile state ---
  private loadedTerrainTiles: Set<string> = new Set();
  // the level of detail of the ground of the loaded tiles (see terrainLevel), and the one each tile in view wants. + FLAT
  // when the layers are flat
  private terrainLevels: Map<string, number> = new Map();
  private terrainWanted: Map<string, number> = new Map();
  // streamTiles left out tiles that want a coarser ground (see there): it runs again once the streamer is idle
  private coarserHeldBack = false;
  // bytes: of its mesh, vertices and indices
  private loadedCityTiles: Map<string, {
    mesh: Mesh | null; slot: number; wallTile: [number, number]; quantization: number[]; treeIndexStart: number; treeSize: number; bytes: number;
  }> = new Map();
  // the tiles the workers are at, with the job of the pool (see loadTile)
  private inFlight: Map<string, { terrain: boolean; city: boolean; job: number; entry: QueuedTile }> = new Map();
  private fetchQueue: QueuedTile[] = [];
  private failedTiles: Map<string, number> = new Map();
  private cityReadyQueue: { key: string; result: WorldBuildingResult; margin: boolean; timing?: TileTiming; record?: TileJobRecord }[] = [];
  // The tiles the workers finished, applied a few per frame (see applyTileResults), by key
  private resultQueue: Map<string, { entry: QueuedTile; result: WorldTileResult | null; heights: Float32Array | null }> = new Map();
  // Bumped on every clear so results of requests made for an old region (or an
  // old projection center) are dropped when they arrive.
  private generation = 0;
  private terrainDesired: Set<string> = new Set();
  private cityDesired: Set<string> = new Set();
  private needsRestream = false;
  // The map of a place is loading from nothing (from a clear until the streamer is idle): the results are applied with
  // FILL_BUDGET_SCALE times the budget per frame
  private filling = true;

  // --- picking slots ---
  private slotBuildings: (BuildingInfo[] | null)[] = [];
  private freeSlots: number[] = [];
  private nextSlot = 0;

  public cityMeshes: Mesh[] = [];
  public cityMeshSlots: number[] = [];
  // per mesh the map tile of its wall atlas, x and y after each other: the uniform wallTile of the gBuffer
  public cityMeshTiles: number[] = [];
  // per mesh the decoding of its unorm16 vertices, 8 numbers (see setMeshQuantization)
  public cityMeshQuantization: number[] = [];
  // per mesh the indices to draw: without its trees when they are too small on the screen, see cullTrees
  public cityMeshIndexCounts: number[] = [];
  // per mesh where its trees start in the indices and their size, see WorldBuildingResult.treeIndexStart
  private cityMeshTreeStarts: number[] = [];
  private cityMeshTreeSizes: number[] = [];
  // the meshes whose trees cullTrees left out
  public culledTreeMeshes = 0;
  // The mesh data of the last finalized city tile with walls: the wallAtlas drawMode, see WallAtlasView, which makes a
  // mesh of its own from it
  public lastCityTile: { key: string; result: WallAtlasMeshData } | null = null;
  private cityTilesChanged = false;
  // a ground mesh came or went: the sun's views of the ground are stale, see consumeGroundChanged
  private groundChanged = false;
  // a ground of sunGround came or went, see consumeSunGroundChanged
  private sunGroundChanged = false;

  // --- streaming state ---
  private frustum: Frustum = new Frustum();
  // the frustum of the view widened by PREFETCH_MARGIN, and its view projection
  private wideFrustum: Frustum = new Frustum();
  private wideMatrix = new Matrix4x4();
  private minScratch = new Vector3();
  private maxScratch = new Vector3();
  private swScratch = new Vector3();
  private neScratch = new Vector3();
  private lastStreamPos: Vector3 = new Vector3(Infinity, 0, Infinity);
  private lastStreamDist = 0;
  private lastStreamEuler: Vector3 = new Vector3(Infinity, Infinity, Infinity);
  private terrainStreamingEnabled = false;
  private cityStreamingEnabled = false;
  private treesEnabled = true;

  // --- batch timing ---
  private batchStart = 0;
  private batchTiles = 0;

  // --- tile timings (?tileTimings, for video/tileLatency.mjs) ---
  /** Null: not recorded. A record per job, see TileTiming (the oldest dropped beyond TIMINGS_MAX). */
  public timings: TileTiming[] | null = null;
  public frameTimings: FrameTiming[] = [];
  private static readonly TIMINGS_MAX = 20000;
  // the tiles the streamer wants and hasn't asked a worker for yet: since when
  private wantedAt: Map<string, number> = new Map();
  // the start of this frame (update), the tiles it put on the GPU
  private frameStart = 0;
  private drawnGround: TileTiming[] = [];
  private drawnCity: TileTiming[] = [];

  // The direction to the sun, see setSunDirection
  private sunDirection: Vector3 | null = null;

  // --- the overlay (see setOverlay) ---
  private overlay: TileStreamerOverlay | null = null;
  // the last job that came back, and the last ones while the overlay is on
  private lastJob: TileJobRecord | null = null;
  private recentJobs: TileJobRecord[] = [];
  private static readonly RECENT_JOBS = 32;
  /** The globe's part of the overlay (FarMap.getOverlayStats), set by MapWorld: it has its own tiles and workers. */
  public farMapStats: (() => FarMapStats | null) | null = null;
  // of the last streamTiles: the tile around the pivot and the rings of the buildings, for the tiles in view
  private streamCenter: TileCoord | null = null;
  private cityRadius = 0;

  private radiusScaleParam!: ParamFloat;
  private loadOnlyInFrustum!: ParamBool;
  // see TERRAIN_LOD_DISTANCE, 0: the ground of every tile at its finest
  private terrainLod: ParamFloat | null = null;
  // How far from the camera the ground loads, in world units: the tiles that reach into the circle around the camera
  // (xz). The buildings load as far as the load distance, but not beyond it. See setViewDistanceMax
  private viewDistanceMax = 8;

  constructor(config: WorldTileStreamerConfig) {
    this.projection = config.projection;
    this.pool = config.workerPool;
    this.tiles = config.tileService;
    this.onTileError = config.onTileError;
    this.heightField = config.heightField;
  }

  /**
   * Where the built tiles go and the camera they are streamed around, before the first update. The tiles prefetch
   * asked for are kept: the ones that are built wait for the first update.
   */
  public attach(targets: WorldTileStreamerTargets): void {
    this.renderer = targets.renderer;
    this.camera = targets.camera;
    this.layers = targets.layers;
    this.meshBounds = targets.meshBounds;
    this.cityScene = targets.cityScene;
    this.roads = targets.roads;
    this.ground = targets.ground;
    this.sunGround = targets.sunGround;
    if (targets.flatLayers) this.flatLayersOn = targets.flatLayers;
  }

  /**
   * Requests the tiles of the view of camera (a PreviewCamera of the view the map starts with) and has them built,
   * before attach: the first update then finds them built or under way. With the streaming enabled, the projection and
   * the tile service set up, and the view distance of the quality the map starts with (setViewDistanceMax). A tile the
   * real camera doesn't want after all is dropped when it comes in.
   */
  public prefetch(camera: StreamCamera): void {
    this.streamTiles(camera);
    this.pumpFetchQueue();
  }

  public init(paramGroup: ParamGroup): void {
    const pg = paramGroup.addGroup('TileStreamer');
    const params = { callback: () => this.resetStreamingPosition() };
    // the buildings (and trees): times the view footprint of the camera height, see streamRadiusTiles. The ground loads
    // as far as viewDistanceMax, see setViewDistanceMax
    this.radiusScaleParam = pg.addParamFloat('load distance', WorldTileStreamer.LOAD_DISTANCE, 0.1, 8, params);
    this.loadOnlyInFrustum = pg.addParamBool('loadOnlyInFrustum', true, params);
    this.terrainLod = pg.addParamFloat('terrainLod', WorldTileStreamer.TERRAIN_LOD_DISTANCE, 0, 4, params);
    // an overview of the streaming as text in the top left, see setOverlay
    pg.addParamBool('overlay', false, { callback: (on: boolean) => this.setOverlay(on) });
  }

  /**
   * The overview of the tile streaming in the top left (TileStreamerOverlay): the tiles waiting, under way, in view and
   * loaded, their GPU memory, and the times of the last tiles. Off it is not there, and nothing is counted for it but
   * the last job that came back.
   */
  public setOverlay(on: boolean): void {
    if (on === (this.overlay !== null)) return;
    this.overlay?.destruct();
    this.overlay = on ? new TileStreamerOverlay() : null;
    this.recentJobs = this.lastJob ? [this.lastJob] : [];
  }

  /**
   * The level of detail of the ground of a tile (TERRAIN_LOD_MAX of terrainGrid.ts), by the distance of the eye to it in
   * tile sizes: distance in xz to its nearest point, height of the eye over the pivot (which is on the ground). See
   * TERRAIN_LOD_DISTANCE. current: the level the tile has, kept while the distance is within TERRAIN_LOD_HYSTERESIS of
   * the threshold. 0 on the flat ground (no grid) and with the terrainLod param at 0.
   */
  private terrainLevel(distance: number, height: number, tileSize: number, current?: number): number {
    const start = this.terrainLod?.value ?? WorldTileStreamer.TERRAIN_LOD_DISTANCE;
    if (!this.elevation || start <= 0) return 0;
    const d = Math.hypot(distance, height) / tileSize;
    const levelAt = (x: number) => {
      let level = 0;
      while (level < TERRAIN_LOD_MAX && x > start * WorldTileStreamer.TERRAIN_LOD_STEP ** level) level++;
      return level;
    };
    const level = levelAt(d);
    if (current === undefined || current === level) return level;
    const h = WorldTileStreamer.TERRAIN_LOD_HYSTERESIS;
    return current >= levelAt(d * (1 - h)) && current <= levelAt(d * (1 + h)) ? current : level;
  }

  // --- control -----------------------------------------------------------------

  public setTerrainStreamingEnabled(enabled: boolean): void {
    this.terrainStreamingEnabled = enabled;
  }

  public setCityStreamingEnabled(enabled: boolean): void {
    this.cityStreamingEnabled = enabled;
  }

  /**
   * The heights of the ground the tiles are built on (null: flat at 0). Takes effect for the tiles requested from now
   * on: the host clears the loaded ones.
   */
  public setElevation(elevation: ElevationClient | null): void {
    this.elevation = elevation;
  }

  /**
   * The direction to the sun (normalized, y up): the tile-vs-frustum test then also counts a tile whose building shadows
   * fall into the view, so a building just outside the view casts its shadow as soon as the shadow can be seen.
   */
  public setSunDirection(dir: Vector3): void {
    const prev = this.sunDirection;
    if (prev && Math.abs(prev.x - dir.x) + Math.abs(prev.y - dir.y) + Math.abs(prev.z - dir.z) < 0.01) return;
    this.sunDirection = dir.clone();
    this.needsRestream = true;
  }

  /** The distance from the camera where the map ends (world units, see MapRenderer.viewDistanceMax): the tiles reload. */
  public setViewDistanceMax(distance: number): void {
    if (this.viewDistanceMax === distance) return;
    this.viewDistanceMax = distance;
    this.resetStreamingPosition();
  }

  public resetStreamingPosition(): void {
    this.lastStreamPos = new Vector3(Infinity, 0, Infinity);
  }

  /**
   * The tiles asked for and not in yet: cancelled (their fetches aborted, not built), the waiting ones dropped. The loaded
   * tiles stay. For when the streaming stops with the map kept (MapManager.setStreaming3D): without this the queue still
   * fed the workers, and onTileResult threw away what came in.
   */
  public cancelRequests(): void {
    for (const request of this.inFlight.values()) this.pool.cancel(request.job);
    this.inFlight.clear();
    this.fetchQueue = [];
    this.wantedAt.clear();
    this.needsRestream = true;
  }

  /** The trees of the wood areas in the building tiles (see worldTrees.ts): the building tiles load again. */
  public setTreesEnabled(enabled: boolean): void {
    if (this.treesEnabled === enabled) return;
    this.treesEnabled = enabled;
    this.clearAllCityTiles();
  }

  public consumeCityTilesChanged(): boolean {
    const changed = this.cityTilesChanged;
    this.cityTilesChanged = false;
    return changed;
  }

  /** Whether a ground mesh came or went since the last call. */
  public consumeGroundChanged(): boolean {
    const changed = this.groundChanged;
    this.groundChanged = false;
    return changed;
  }

  /** Whether a ground of sunGround came or went since the last call: not when a tile only switched its level. */
  public consumeSunGroundChanged(): boolean {
    const changed = this.sunGroundChanged;
    this.sunGroundChanged = false;
    return changed;
  }

  public get activeWorkers(): number {
    return this.pool.activeJobs;
  }

  public isIdle(): boolean {
    return this.inFlight.size === 0 && this.fetchQueue.length === 0 && this.resultQueue.size === 0 && this.cityReadyQueue.length === 0;
  }

  /** Whether all tiles of the view are in: only tiles ahead of it (see PREFETCH_MARGIN) may still be on their way. */
  public isViewIdle(): boolean {
    for (const entry of this.fetchQueue) if (!entry.margin) return false;
    for (const request of this.inFlight.values()) if (!request.entry.margin) return false;
    for (const { entry } of this.resultQueue.values()) if (!entry.margin) return false;
    for (const entry of this.cityReadyQueue) if (!entry.margin) return false;
    return true;
  }

  // --- lifecycle ---------------------------------------------------------------

  public clearAllTerrainTiles(): void {
    for (const layer of this.layers) layer.buffer.clear();
    this.ground?.clear();
    this.groundChanged = true;
    this.sunGround?.clear();
    this.sunGroundChanged = true;
    this.heightField?.clear();
    this.roads?.clear();
    this.loadedTerrainTiles.clear();
    this.terrainLevels.clear();
    this.dropStale();
  }

  public clearAllCityTiles(): void {
    for (const tile of this.loadedCityTiles.values()) {
      if (tile.mesh) { this.meshBounds.delete(tile.mesh); tile.mesh.destruct(); }
    }
    this.loadedCityTiles.clear();
    this.lastCityTile = null;
    this.cityReadyQueue = [];
    this.cityMeshes.length = 0;
    this.cityMeshSlots.length = 0;
    this.cityMeshTiles.length = 0;
    this.cityMeshQuantization.length = 0;
    this.cityMeshIndexCounts.length = 0;
    this.cityMeshTreeStarts.length = 0;
    this.cityMeshTreeSizes.length = 0;
    this.slotBuildings.length = 0;
    this.freeSlots.length = 0;
    this.nextSlot = 0;
    this.cityTilesChanged = true;
    this.cityScene?.clear();
    this.dropStale();
  }

  /** Forget queued / in-flight requests; their results will be ignored. */
  private dropStale(): void {
    this.generation++;
    // the workers don't build them: the tiles of the next place are waiting
    for (const request of this.inFlight.values()) this.pool.cancel(request.job);
    this.inFlight.clear();
    this.resultQueue.clear();
    this.fetchQueue = [];
    this.failedTiles.clear();
    this.wantedAt.clear();
    // Requests for still-wanted tiles may have been dropped; re-evaluate.
    this.needsRestream = true;
    this.filling = true;
  }

  /**
   * The global id (slot * FEATURE_STRIDE + feature id) of the building the ray hits first, -1 for none: traced on the
   * CPU through the BVHs of the city scene (see CityScene.pick). Without a city scene nothing is picked.
   */
  public pickBuilding(ro: Vector3, rd: Vector3): number {
    const hit = this.cityScene?.pick(ro, rd);
    if (!hit || hit.featureId < 0) return -1;
    const tile = this.loadedCityTiles.get(hit.key);
    return tile ? tile.slot * WorldTileStreamer.FEATURE_STRIDE + hit.featureId : -1;
  }

  public lookupBuilding(globalId: number): BuildingInfo | null {
    if (globalId < 0) return null;
    const slot = Math.floor(globalId / WorldTileStreamer.FEATURE_STRIDE);
    const featureId = globalId - slot * WorldTileStreamer.FEATURE_STRIDE;
    const buildings = this.slotBuildings[slot];
    return buildings ? buildings[featureId] ?? null : null;
  }

  // --- per frame ---------------------------------------------------------------

  public update(_dt: number): void {
    if (this.timings) this.frameStart = jobClock();
    const flat = this.flatLayersOn();
    if (flat !== this.flatLayers) {
      // the far tiles are built again, with their layers draped or flat
      this.flatLayers = flat;
      this.needsRestream = true;
    }
    const pivotPos = this.camera.pivot.position;
    const euler = this.camera.euler;
    const moveDist = Vector3.distance(pivotPos, this.lastStreamPos);
    const elevChanged = Math.abs(this.camera.distance - this.lastStreamDist) > 0.01;
    const rotChanged =
      Math.abs(euler.x - this.lastStreamEuler.x) > 0.01 ||
      Math.abs(euler.y - this.lastStreamEuler.y) > 0.01;

    if (moveDist > 0.01 || elevChanged || rotChanged || this.needsRestream) {
      this.lastStreamPos = pivotPos.clone();
      this.lastStreamDist = this.camera.distance;
      this.lastStreamEuler = euler;
      this.needsRestream = false;
      this.streamTiles();
    }

    this.pumpFetchQueue();
    this.applyTileResults();
    this.finalizeCityMeshes();
    if (this.isIdle()) {
      this.filling = false;
      // the coarser grounds streamTiles held back for the tiles that were missing
      if (this.coarserHeldBack) this.needsRestream = true;
    }
    if (this.overlay?.due) this.overlay.update(this.getOverlayStats());
  }

  /** What the overlay shows, see setOverlay. Counts the tiles in view, so only for the overlay. */
  private getOverlayStats(): TileStreamerStats {
    const queued = this.fetchQueue.filter(e => e.margin).length;
    let inFlightMargin = 0;
    for (const request of this.inFlight.values()) if (request.entry.margin) inFlightMargin++;
    // in the frustum of the last streamTiles: the ground in the view distance (terrainWanted), the buildings in their
    // rings too
    let groundInView = 0, groundMissing = 0, cityInView = 0, cityMissing = 0;
    const tileOf = (key: string): TileCoord => {
      const [z, x, y] = key.split('/').map(Number);
      return { z, x, y };
    };
    for (const key of this.terrainWanted.keys()) {
      const tile = tileOf(key);
      if (!this.tileVisible(tile, this.tiles.tileBounds(tile), 1)) continue;
      groundInView++;
      if (!this.loadedTerrainTiles.has(key)) groundMissing++;
    }
    const center = this.streamCenter;
    const eye = this.camera.worldPosition;
    for (const key of this.cityDesired) {
      const tile = tileOf(key);
      if (!center || Math.max(Math.abs(tile.x - center.x), Math.abs(tile.y - center.y)) > this.cityRadius) continue;
      const bounds = this.tiles.tileBounds(tile);
      if (this.tileDistance(bounds, eye) > this.viewDistanceMax) continue;
      if (!this.tileVisible(tile, bounds, WorldTileStreamer.MAX_BUILDING_HEIGHT_M)) continue;
      cityInView++;
      if (!this.loadedCityTiles.has(key)) cityMissing++;
    }
    // the level of each ground, the flat layers last
    const groundLevels = new Array(TERRAIN_LOD_MAX + 2).fill(0);
    for (const level of this.terrainLevels.values()) groundLevels[level >= FLAT ? TERRAIN_LOD_MAX + 1 : level]++;
    const bytes = (buffers: (TerrainLayerBuffer | undefined)[]): [number, number] => {
      let used = 0, capacity = 0;
      for (const b of buffers) {
        used += b?.usedBytes ?? 0;
        capacity += b?.capacityBytes ?? 0;
      }
      return [used, capacity];
    };
    let cityMeshes = 0;
    for (const tile of this.loadedCityTiles.values()) cityMeshes += tile.bytes;
    return {
      streaming: this.terrainStreamingEnabled || this.cityStreamingEnabled,
      idle: this.isIdle(),
      filling: this.filling,
      queuedView: this.fetchQueue.length - queued,
      queuedMargin: queued,
      inFlightView: this.inFlight.size - inFlightMargin,
      inFlightMargin,
      jobsMax: this.pool.capacity,
      workers: this.pool.size,
      activeWorkers: this.pool.activeLimit,
      results: this.resultQueue.size,
      cityReady: this.cityReadyQueue.length,
      failed: this.failedTiles.size,
      groundInView, groundMissing, cityInView, cityMissing,
      groundLoaded: this.loadedTerrainTiles.size,
      groundLevels,
      cityLoaded: this.loadedCityTiles.size,
      groundWanted: this.terrainDesired.size,
      cityWanted: this.cityDesired.size,
      layers: bytes(this.layers.map(l => l.buffer)),
      ground: bytes([this.ground]),
      sunGround: bytes([this.sunGround]),
      cityMeshes,
      cityTrace: [(this.cityScene?.usedVec4s ?? 0) * 16, this.cityScene?.capacityBytes ?? 0],
      last: this.lastJob,
      recent: this.recentJobs,
      far: this.farMapStats?.() ?? null,
      net: netTotals(),
    };
  }

  /**
   * The tiles the workers finished, oldest first, until this frame has uploaded RESULT_BYTES_PER_FRAME or spent
   * RESULT_MS_PER_FRAME on them (at least 1 per frame): many arrive together when the map moves fast, and uploading
   * them all at once stalls the frame (the uploads, the roads and heights on the main thread).
   */
  private applyTileResults(): void {
    const start = performance.now();
    const scale = this.filling ? WorldTileStreamer.FILL_BUDGET_SCALE : 1;
    const bytesMax = WorldTileStreamer.RESULT_BYTES_PER_FRAME * scale, msMax = WorldTileStreamer.RESULT_MS_PER_FRAME * scale;
    let bytes = 0;
    for (const [key, { entry, result, heights }] of this.resultQueue) {
      if (bytes > 0 && (bytes >= bytesMax || performance.now() - start >= msMax)) break;
      this.resultQueue.delete(key);
      const timing = entry.timing;
      if (timing) {
        timing.applyFrame = this.frameStart;
        timing.applyStart = jobClock();
      }
      const applyStart = this.overlay ? performance.now() : 0;
      bytes += this.onTileResult(key, entry, result, heights) || 1;
      if (this.overlay && entry.record) entry.record.applyMs = performance.now() - applyStart;
      if (timing) timing.applyEnd = jobClock();
      this.maybeLogBatch();
    }
  }

  /**
   * After the frame is submitted, while the timings record (see timings): the tiles this frame put on the GPU were drawn
   * in it, their GPU work done when the queue is.
   */
  public frameSubmitted(): void {
    if (!this.timings) return;
    const submitted = jobClock();
    const ground = this.drawnGround, city = this.drawnCity;
    this.drawnGround = [];
    this.drawnCity = [];
    for (const t of ground) t.groundSubmitted = submitted;
    for (const t of city) t.citySubmitted = submitted;
    const frame: FrameTiming = { start: this.frameStart, submitted, gpu: 0, ground: ground.length, city: city.length };
    this.frameTimings.push(frame);
    if (this.frameTimings.length > WorldTileStreamer.TIMINGS_MAX) this.frameTimings.splice(0, this.frameTimings.length >> 1);
    void this.renderer.device.queue.onSubmittedWorkDone().then(() => {
      const gpu = jobClock();
      frame.gpu = gpu;
      for (const t of ground) t.groundGpu = gpu;
      for (const t of city) t.cityGpu = gpu;
    });
  }

  // --- streaming ---------------------------------------------------------------

  private streamRadiusTiles(camera: StreamCamera, zoom: number): number {
    const elevationWorld = camera.distance;
    const fov = camera.projection.FOV;
    const aspect = camera.projection.aspectRatio;
    const halfW = elevationWorld * Math.tan(fov * 0.5) * aspect;
    const halfH = elevationWorld * Math.tan(fov * 0.5);
    const maxDimMeters = Math.max(halfW, halfH) * this.projection.metersPerUnit;
    const scale = this.radiusScaleParam ? this.radiusScaleParam.value : WorldTileStreamer.LOAD_DISTANCE;
    return Math.ceil((scale * maxDimMeters) / this.projection.tileSizeMeters(zoom)) + 1;
  }

  /** The distance from p to the nearest point of the tile, in the xz plane (world units). */
  private tileDistance(bounds: LatLngBounds, p: Vector3): number {
    const sw = this.swScratch, ne = this.neScratch;
    this.projection.latLngToWorldInto(bounds.south, bounds.west, sw);
    this.projection.latLngToWorldInto(bounds.north, bounds.east, ne);
    const dx = Math.max(Math.min(sw.x, ne.x) - p.x, 0, p.x - Math.max(sw.x, ne.x));
    const dz = Math.max(Math.min(sw.z, ne.z) - p.z, 0, p.z - Math.max(sw.z, ne.z));
    return Math.sqrt(dx * dx + dz * dz);
  }

  // the ground of the city tile x, y in world x and z, for the grid of CityScene
  private tileRect(x: number, y: number): TileRect {
    const bounds = this.tiles.tileBounds({ z: this.tiles.maxZoom, x, y });
    const sw = this.swScratch, ne = this.neScratch;
    this.projection.latLngToWorldInto(bounds.south, bounds.west, sw);
    this.projection.latLngToWorldInto(bounds.north, bounds.east, ne);
    return [Math.min(sw.x, ne.x), Math.min(sw.z, ne.z), Math.max(sw.x, ne.x), Math.max(sw.z, ne.z)];
  }

  private tileVisible(tile: TileCoord, bounds: LatLngBounds, maxHeightMeters: number, frustum: Frustum = this.frustum): boolean {
    const sw = this.swScratch, ne = this.neScratch;
    this.projection.latLngToWorldInto(bounds.south, bounds.west, sw);
    this.projection.latLngToWorldInto(bounds.north, bounds.east, ne);
    const h = maxHeightMeters / this.projection.metersPerUnit;
    // the ground: from the elevation tile around it, a wide range until that is loaded
    let ground: [number, number] = [0, 0];
    if (this.elevation) ground = this.elevation.tileRange(tile) ?? WorldTileStreamer.UNKNOWN_GROUND_M;
    const lo = ground[0] / this.projection.metersPerUnit, hi = ground[1] / this.projection.metersPerUnit;
    const min = this.minScratch.setValues(Math.min(sw.x, ne.x), lo, Math.min(sw.z, ne.z));
    const max = this.maxScratch.setValues(Math.max(sw.x, ne.x), hi + h, Math.max(sw.z, ne.z));
    const sun = this.sunDirection;
    if (sun && sun.y > 0) {
      // the box grown by the shadow on the ground of its top, away from the sun. Its length is capped (the sun at
      // ~15 degrees): at a sunset the shadows of the tallest building reach many tiles away
      const length = h / Math.max(sun.y, 0.25);
      const dx = -sun.x * length, dz = -sun.z * length;
      if (dx < 0) min.x += dx; else max.x += dx;
      if (dz < 0) min.z += dz; else max.z += dz;
    }
    return frustum.boxInFrustum(min, max);
  }

  /**
   * Whether buildings in the box min, max (world units) can change what the view shows: the box grown by the sky they
   * hide (CityScene.CHANGE_REACH times their height around it) and by their shadow away from the sun, in the frustum.
   */
  private reachesView(min: number[], max: number[]): boolean {
    const height = max[1] - min[1];
    const reach = height * CityScene.CHANGE_REACH;
    const lo = this.minScratch.setValues(min[0] - reach, min[1], min[2] - reach);
    const hi = this.maxScratch.setValues(max[0] + reach, max[1], max[2] + reach);
    const sun = this.sunDirection;
    if (sun && sun.y > 0) {
      // as tileVisible has it
      const length = height / Math.max(sun.y, 0.25);
      const dx = -sun.x * length, dz = -sun.z * length;
      if (dx < 0) lo.x += dx; else hi.x += dx;
      if (dz < 0) lo.z += dz; else hi.z += dz;
    }
    return this.frustum.boxInFrustum(lo, hi);
  }

  /**
   * The frustum of the view widened by PREFETCH_MARGIN: the tangents of its half angles that many times larger, the
   * clip x and y of the view divided by it.
   */
  private setWideFrustum(camera: StreamCamera): void {
    const vp = camera.viewProjection.m, wide = this.wideMatrix.m;
    const scale = 1 / WorldTileStreamer.PREFETCH_MARGIN;
    for (let k = 0; k < 16; k++) wide[k] = (k & 3) < 2 ? vp[k] * scale : vp[k];
    this.wideFrustum.setFromViewProjectionMatrix(this.wideMatrix);
  }

  /** Recompute the wanted tile rings around the camera, evict what fell out, queue what's missing. */
  private streamTiles(camera: StreamCamera = this.camera): void {
    const terrainOn = this.terrainStreamingEnabled;
    const cityOn = this.cityStreamingEnabled;
    if (!terrainOn && !cityOn) return;

    this.frustum.setFromCamera(camera);
    const prefetch = WorldTileStreamer.PREFETCH_MARGIN > 1;
    if (prefetch) this.setWideFrustum(camera);
    const pivot = camera.pivot.position;
    const { lat, lng } = this.projection.worldToLatLng(pivot.x, pivot.z);
    const zoom = this.tiles.maxZoom;
    const cityRadius = this.streamRadiusTiles(camera, zoom);
    // The ground: the tiles that reach into viewDistanceMax around the camera (xz), the rings around the pivot that
    // hold that circle. The pivot is anywhere in the center tile: 1 ring more
    const eye = camera.worldPosition;
    const tileSize = this.projection.tileSizeMeters(zoom) / this.projection.metersPerUnit;
    const viewDistance = this.viewDistanceMax;
    const eyeOffset = Math.hypot(eye.x - pivot.x, eye.z - pivot.z);
    const eyeHeight = Math.abs(eye.y - pivot.y);
    const terrainRadius = Math.ceil((viewDistance + eyeOffset) / tileSize) + 1;
    const keep = WorldTileStreamer.KEEP_MARGIN_TILES;
    const keepDistance = viewDistance + keep * tileSize;
    const outer = Math.max(terrainOn ? terrainRadius : 0, cityOn ? cityRadius : 0) + keep;
    const center = this.tiles.latLngToTile(lat, lng, zoom);
    this.streamCenter = center;
    this.cityRadius = cityRadius;
    const now = performance.now();
    const frustumOnly = this.loadOnlyInFrustum?.value ?? true;

    this.terrainDesired.clear();
    this.cityDesired.clear();
    // rank: 0 missing, 1 a finer ground for a tile, 2 a coarser one
    const candidates: (QueuedTile & { visible: number; rank: number; distSq: number })[] = [];
    this.terrainWanted.clear();

    for (let dx = -outer; dx <= outer; dx++) {
      for (let dy = -outer; dy <= outer; dy++) {
        const tile: TileCoord = { z: zoom, x: center.x + dx, y: center.y + dy };
        if (!this.tiles.isValid(tile)) continue;
        const key = this.tiles.tileKey(tile);
        const ring = Math.max(Math.abs(dx), Math.abs(dy));
        const bounds = this.tiles.tileBounds(tile);
        // the distance from the camera to the nearest point of the tile, in xz
        const distance = this.tileDistance(bounds, eye);
        const inView = distance <= viewDistance;
        const kept = distance <= keepDistance;
        if (terrainOn && kept) this.terrainDesired.add(key);
        if (cityOn && ring <= cityRadius + keep && kept) this.cityDesired.add(key);

        // the ground at the level of detail its distance wants (see terrainLevel): missing, or built again at it
        // + FLAT for flat layers (the farthest level, while the atlas is on): finer than draped at the same level
        const loadedLevel = this.terrainLevels.get(key);
        const level = terrainOn && inView ? this.terrainLevel(distance, eyeHeight, tileSize, loadedLevel === undefined ? undefined : loadedLevel % FLAT) : 0;
        const terrainLevel = level + (this.flatLayers && level >= FLAT_LEVEL ? FLAT : 0);
        if (terrainOn && inView) this.terrainWanted.set(key, terrainLevel);
        const missingTerrain = terrainOn && inView && !this.loadedTerrainTiles.has(key);
        const relevel = loadedLevel !== undefined && terrainOn && inView && loadedLevel !== terrainLevel;
        const needTerrain = missingTerrain || relevel;
        const needCity = cityOn && ring <= cityRadius && inView && !this.loadedCityTiles.has(key) && !this.cityReadyQueued(key);
        if (!needTerrain && !needCity) continue;
        const request = this.inFlight.get(key);
        if (request || this.resultQueue.has(key)) {
          // asked for ahead of the view, and in it now: the view waits for it. Not for another level of a ground it has
          if (request?.entry.margin && !request.entry.relevel &&
            this.tileVisible(tile, bounds, request.city ? WorldTileStreamer.MAX_BUILDING_HEIGHT_M : 1)) {
            request.entry.margin = false;
            this.pool.prioritize(request.job);
            if (request.entry.timing) request.entry.timing.visible = jobClock();
          }
          continue;
        }
        const failedAt = this.failedTiles.get(key);
        if (failedAt && now - failedAt < WorldTileStreamer.RETRY_COOLDOWN_MS) continue;

        // 0: in view, 1: in the margin around it (see PREFETCH_MARGIN), 2: neither
        const height = needCity ? WorldTileStreamer.MAX_BUILDING_HEIGHT_M : 1;
        const visible = this.tileVisible(tile, bounds, height) ? 0 : prefetch && this.tileVisible(tile, bounds, height, this.wideFrustum) ? 1 : 2;
        if (frustumOnly && visible === 2) continue;
        // only another level of the ground it has: the view isn't missing anything, so it goes after the tiles that are
        // (as margin: fetched at a low priority, and the view counts as complete without it)
        const onlyRelevel = relevel && !needCity;
        const rank = !onlyRelevel ? 0 : terrainLevel < loadedLevel! ? 1 : 2;
        candidates.push({
          tile, key, terrain: needTerrain, city: needCity, margin: visible > 0 || onlyRelevel, terrainLevel, relevel: onlyRelevel,
          visible, rank, distSq: dx * dx + dy * dy,
        });
      }
    }
    // A coarser ground only saves GPU time: not while tiles are missing or need a finer one, which compete for the workers
    this.coarserHeldBack = false;
    if (candidates.some((c) => c.rank < 2)) {
      for (let i = candidates.length - 1; i >= 0; i--) {
        if (candidates[i].rank !== 2) continue;
        candidates.splice(i, 1);
        this.coarserHeldBack = true;
      }
    }

    // Evict tiles outside the keep rings.
    const terrainRemove: string[] = [];
    for (const key of this.loadedTerrainTiles) if (!this.terrainDesired.has(key)) terrainRemove.push(key);
    if (terrainRemove.length) {
      for (const layer of this.layers) layer.buffer.removeTiles(terrainRemove);
      this.ground?.removeTiles(terrainRemove);
      this.groundChanged = true;
      if (this.sunGround) {
        this.sunGround.removeTiles(terrainRemove);
        this.sunGroundChanged = true;
      }
      for (const key of terrainRemove) {
        this.heightField?.removeTile(key);
        this.loadedTerrainTiles.delete(key);
        this.terrainLevels.delete(key);
        this.roads?.removeTile(key);
      }
    }
    for (const key of [...this.loadedCityTiles.keys()]) {
      if (!this.cityDesired.has(key)) this.removeCityTile(key);
    }
    this.cityReadyQueue = this.cityReadyQueue.filter((e) => this.cityDesired.has(e.key));
    // The tiles the workers are at that fell out too (the camera moved on before they came): cancelled, so a worker
    // that hasn't started on one builds a tile of the view instead. In a fast drag most of the tiles asked for at its
    // start are behind the camera when their turn comes
    for (const [key, request] of this.inFlight) {
      if ((request.terrain && this.terrainDesired.has(key)) || (request.city && this.cityDesired.has(key))) continue;
      this.pool.cancel(request.job);
      this.inFlight.delete(key);
    }

    // Missing in view first, then a finer ground, then missing in the margin around the view, then a coarser ground. Each
    // nearest first. Replaces the old queue so tiles the camera moved away from are never fetched.
    const order = (c: { rank: number; visible: number }) => c.rank === 0 ? c.visible * 2 : c.rank === 1 ? 1 : 5;
    candidates.sort((a, b) => (order(a) !== order(b) ? order(a) - order(b) : a.distSq - b.distSq));
    this.fetchQueue = candidates.map(({ tile, key, terrain, city, margin, terrainLevel, relevel }) => ({ tile, key, terrain, city, margin, terrainLevel, relevel }));
    if (this.timings) {
      // since when each tile that waits for its request is wanted: from the first frame it was, until it isn't
      const wantedAt = new Map<string, number>();
      const stamp = jobClock();
      for (const c of candidates) wantedAt.set(c.key, this.wantedAt.get(c.key) ?? stamp);
      this.wantedAt = wantedAt;
    }
    if (this.fetchQueue.length && this.batchTiles === 0) this.batchStart = performance.now();
  }

  private cityReadyQueued(key: string): boolean {
    for (const e of this.cityReadyQueue) if (e.key === key) return true;
    return false;
  }

  private pumpFetchQueue(): void {
    // As many as the workers take (see WorldWorkerPool.capacity): the ones beyond that wait here, where the next
    // streamTiles can still replace them when the camera moves away
    const max = this.pool.capacity;
    while (this.fetchQueue.length > 0 && this.inFlight.size < max) {
      const entry = this.fetchQueue.shift()!;
      if (this.inFlight.has(entry.key) || this.resultQueue.has(entry.key)) continue;
      this.loadTile(entry);
    }
  }

  /** Has a worker make the tile: it fetches the vector tile, gets the heights of the ground and builds (see worldMapWorker.ts). */
  private loadTile(entry: QueuedTile): void {
    const { tile, key } = entry;
    const generation = this.generation;
    const url = this.tiles.tileUrl(tile);
    const job = this.pool.start({
      url, tile, bounds: this.projection.bounds, wantTerrain: entry.terrain, wantBuildings: entry.city, wantTrees: this.treesEnabled,
      elevation: this.elevation !== null, margin: entry.margin, terrainLevel: entry.terrainLevel % FLAT, flatLayers: entry.terrainLevel >= FLAT,
    });
    this.inFlight.set(key, { terrain: entry.terrain, city: entry.city, job: job.id, entry });
    // not after a clear, and not when the job was cancelled (the tile may be asked for again by then, as another job)
    const current = () => generation === this.generation && this.inFlight.get(key)?.job === job.id;
    if (this.timings) {
      const requested = jobClock();
      entry.timing = {
        key, terrain: entry.terrain, city: entry.city, wanted: this.wantedAt.get(key) ?? requested, requested, visible: 0, times: null, arrived: 0,
        applyFrame: 0, applyStart: 0, applyEnd: 0, groundSubmitted: 0, groundGpu: 0,
        finalizeFrame: 0, finalizeStart: 0, finalizeEnd: 0, citySubmitted: 0, cityGpu: 0,
      };
      if (!entry.margin) entry.timing.visible = entry.timing.wanted;
      this.wantedAt.delete(key);
      this.timings.push(entry.timing);
      if (this.timings.length > WorldTileStreamer.TIMINGS_MAX) this.timings.splice(0, this.timings.length >> 1);
    }

    job.done
      .then(({ result, heights, times, arrived }) => {
        if (entry.timing) {
          entry.timing.times = times;
          entry.timing.arrived = arrived;
        }
        if (!current()) return;
        if (times) {
          const record: TileJobRecord = { key, terrain: entry.terrain, city: entry.city, times, arrived, applyMs: 0, finalizeMs: 0 };
          entry.record = record;
          this.lastJob = record;
          if (this.overlay) {
            this.recentJobs.push(record);
            if (this.recentJobs.length > WorldTileStreamer.RECENT_JOBS) this.recentJobs.shift();
          }
        }
        this.inFlight.delete(key);
        this.failedTiles.delete(key);
        this.batchTiles++;
        // heights: the ones the tile is built on, for the height field
        this.resultQueue.set(key, { entry, result, heights });
        // the next request right away, not at the next frame (which a busy GPU can hold up)
        this.pumpFetchQueue();
      })
      .catch((e) => {
        if (!current()) return;
        this.inFlight.delete(key);
        this.failedTiles.set(key, performance.now());
        LogGL.warn(`[MapWorld] failed tile ${key}:`, e);
        this.onTileError?.(`Tile service error: GET ${url} - ${e?.message ?? e}`);
        this.maybeLogBatch();
        this.pumpFetchQueue();
      });
  }

  /** Returns the bytes of the ground it uploaded. */
  private onTileResult(key: string, entry: QueuedTile, result: WorldTileResult | null, heights: Float32Array | null): number {
    let bytes = 0;
    // A tile without its ground takes any level, a tile with it only the level it wants now: a request made before the
    // camera moved on can come in after it, a coarse ground near the camera
    const loaded = this.loadedTerrainTiles.has(key);
    const replace = loaded && this.terrainLevels.get(key) !== entry.terrainLevel && this.terrainWanted.get(key) === entry.terrainLevel;
    if (entry.terrain && this.terrainStreamingEnabled && this.terrainDesired.has(key) && (!loaded || replace)) {
      if (replace) {
        // the ground of the other level out, of every layer (a layer may be empty at the new one). The roads stay: they
        // are the same lines at every level, on whatever ground the height field has
        for (const layer of this.layers) layer.buffer.removeTile(key);
        this.ground?.removeTile(key);
      }
      const terrain = result?.terrain;
      if (terrain) {
        for (const layer of this.layers) {
          const l = terrain[layer.def.key];
          if (!l || !l.indices.length) continue;
          layer.buffer.addTile(key, l.vertices, l.indices, l.floats);
          bytes += l.vertices.byteLength + l.indices.byteLength;
        }
      }
      if (result?.ground && this.ground) {
        // with the rect of the tile: GroundAtlas bakes the layers of a far tile into it, a tile with flat layers always
        this.ground.addTile(key, result.ground.vertices, result.ground.indices, result.ground.floats, this.tileRect(entry.tile.x, entry.tile.y),
          result.flatLayers === true);
        this.groundChanged = true;
        bytes += result.ground.vertices.byteLength + result.ground.indices.byteLength;
      }
      if (heights) this.heightField?.addTile(entry.tile, heights, result?.groundFlags ?? null);
      // the same heights at every level: built once, a relevel keeps it
      if (heights && result?.ground && this.sunGround && !this.sunGround.has(key)) {
        const mesh = createFullTerrainGrid(entry.tile, this.projection, heights).buildMesh();
        this.sunGround.addTile(key, mesh.vertices, mesh.indices, GRID_VERTEX_FLOATS);
        this.sunGroundChanged = true;
        bytes += mesh.vertices.byteLength + mesh.indices.byteLength;
      }
      if (terrain && LogGL.ENABLED) this.logGroundMemory(key);
      if (result?.roads?.length && !replace) this.roads?.addTile(key, result.roads);
      // Empty tiles are recorded too, so they aren't re-requested.
      this.loadedTerrainTiles.add(key);
      this.terrainLevels.set(key, entry.terrainLevel);
      if (entry.timing) this.drawnGround.push(entry.timing);
    }

    if (entry.city && this.cityStreamingEnabled && this.cityDesired.has(key) && !this.loadedCityTiles.has(key)) {
      const buildings = result?.buildings ?? {
        vertexCount: 0, interleaved: new ArrayBuffer(0), indices: new Uint16Array(0), trace: null, buildings: [], min: [0, 0, 0], max: [0, 0, 0],
      };
      this.cityReadyQueue.push({ key, result: buildings as WorldBuildingResult, margin: entry.margin, timing: entry.timing, record: entry.record });
    }

    // Something toggled on while this request was in flight, or the ground came at a level the tile no longer wants:
    // stream again.
    const wanted = this.terrainWanted.get(key);
    if (
      (this.terrainStreamingEnabled && this.terrainDesired.has(key) && !this.loadedTerrainTiles.has(key)) ||
      (this.terrainStreamingEnabled && wanted !== undefined && this.terrainLevels.get(key) !== wanted) ||
      (this.cityStreamingEnabled && this.cityDesired.has(key) && !this.loadedCityTiles.has(key) && !this.cityReadyQueued(key))
    ) {
      this.needsRestream = true;
    }
    return bytes;
  }

  /** The GPU memory of the ground of a tile that came in, and of all of them. */
  private logGroundMemory(key: string): void {
    const buffers = this.layers.map((l) => l.buffer);
    if (this.ground) buffers.push(this.ground);
    let tile = 0, used = 0, capacity = 0;
    for (const b of buffers) {
      tile += b.tileBytes(key);
      used += b.usedBytes;
      capacity += b.capacityBytes;
    }
    const groundTile = this.ground?.tileBytes(key) ?? 0;
    const mb = (bytes: number) => (bytes / 1048576).toFixed(2);
    LogGL.log(`[MapWorld] ground tile ${key}: ${mb(tile)} MB (layers ${mb(tile - groundTile)}, ground mesh ${mb(groundTile)}), ` +
      `all ${this.loadedTerrainTiles.size + 1} ground tiles ${mb(used)} MB in ${mb(capacity)} MB of buffers`);
  }

  private maybeLogBatch(): void {
    if (this.batchTiles > 0 && this.isIdleExceptFinalize()) {
      LogGL.log(`[MapWorld] batch: ${this.batchTiles} tiles in ${(performance.now() - this.batchStart).toFixed()}ms`);
      this.batchTiles = 0;
    }
  }

  private isIdleExceptFinalize(): boolean {
    return this.inFlight.size === 0 && this.fetchQueue.length === 0;
  }

  /** Upload at most a few finished building tiles per frame. */
  private finalizeCityMeshes(): void {
    let budget = WorldTileStreamer.MAX_CITY_FINALIZE_PER_FRAME * (this.filling ? WorldTileStreamer.FILL_BUDGET_SCALE : 1);
    while (budget-- > 0 && this.cityReadyQueue.length > 0) {
      const { key, result, margin, timing, record } = this.cityReadyQueue.shift()!;
      if (this.loadedCityTiles.has(key)) continue;
      const finalizeStart = this.overlay ? performance.now() : 0;
      if (timing) {
        timing.finalizeFrame = this.frameStart;
        timing.finalizeStart = jobClock();
      }

      let mesh: Mesh | null = null;
      if (result.vertexCount > 0) {
        mesh = new Mesh(this.renderer);
        // The layout of the vertex buffer the worker interleaved (WorldBuildingResult.interleaved): the quantized
        // position, and the lightmap chart per vertex, read by the materials that declare it (see VirtualLightmap)
        mesh.setAttribute('position', 4, new Uint16Array(0));
        mesh.setAttribute('lightmap', 2, new Float32Array(0));
        const vertexBuffer = this.renderer.device.createBuffer({
          size: result.interleaved.byteLength,
          usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
          label: `cityTile ${key}`,
        });
        this.renderer.device.queue.writeBuffer(vertexBuffer, 0, result.interleaved);
        mesh.setVertexBuffer(vertexBuffer, result.vertexCount);
        // Indexed, see buildBuildings; 16 bit when they fit
        mesh.setIndices(result.indices, result.indices instanceof Uint16Array ? 'uint16' : 'uint32');
        const { interleaved, vertexCount, indices, atlasSize } = result;
        if (atlasSize) this.lastCityTile = { key, result: { interleaved, vertexCount, quantization: result.quantization, indices, atlasSize } };
        this.meshBounds.set(mesh, new AABox(
          new Vector3(result.min[0], result.min[1], result.min[2]),
          new Vector3(result.max[0], result.max[1], result.max[2]),
        ));
      }
      const slot = this.freeSlots.length > 0 ? this.freeSlots.pop()! : this.nextSlot++;
      this.slotBuildings[slot] = result.buildings;
      this.loadedCityTiles.set(key, {
        mesh, slot, wallTile: result.wallTile, quantization: result.quantization, treeIndexStart: result.treeIndexStart, treeSize: result.treeSize,
        bytes: result.vertexCount > 0 ? result.interleaved.byteLength + result.indices.byteLength : 0,
      });
      this.cityScene?.addTile(key, result.trace, this.tileRect(result.wallTile[0], result.wallTile[1]));
      // A tile ahead of the view whose buildings change nothing in it: the image goes on converging (the lightmap resets
      // the texels around it when it updates next, see CityScene). Else the accumulation of the image starts over
      if (!margin || this.reachesView(result.min, result.max)) this.cityTilesChanged = true;
      this.rebuildCityMeshes();
      if (this.overlay && record) record.finalizeMs = performance.now() - finalizeStart;
      if (timing) {
        timing.finalizeEnd = jobClock();
        this.drawnCity.push(timing);
      }
    }
  }

  private removeCityTile(key: string): void {
    const tile = this.loadedCityTiles.get(key);
    if (!tile) return;
    if (tile.mesh) { this.meshBounds.delete(tile.mesh); tile.mesh.destruct(); }
    if (this.lastCityTile?.key === key) this.lastCityTile = null;
    this.slotBuildings[tile.slot] = null;
    this.freeSlots.push(tile.slot);
    this.loadedCityTiles.delete(key);
    this.cityScene?.removeTile(key);
    this.cityTilesChanged = true;
    this.rebuildCityMeshes();
  }

  private rebuildCityMeshes(): void {
    this.cityMeshes.length = 0;
    this.cityMeshSlots.length = 0;
    this.cityMeshTiles.length = 0;
    this.cityMeshQuantization.length = 0;
    this.cityMeshIndexCounts.length = 0;
    this.cityMeshTreeStarts.length = 0;
    this.cityMeshTreeSizes.length = 0;
    for (const tile of this.loadedCityTiles.values()) {
      if (!tile.mesh) continue;
      this.cityMeshes.push(tile.mesh);
      this.cityMeshSlots.push(tile.slot);
      this.cityMeshTiles.push(tile.wallTile[0], tile.wallTile[1]);
      this.cityMeshQuantization.push(...tile.quantization);
      this.cityMeshIndexCounts.push(tile.mesh.indexCount);
      this.cityMeshTreeStarts.push(tile.treeIndexStart);
      this.cityMeshTreeSizes.push(tile.treeSize);
    }
  }

  /**
   * Leaves out the trees of the meshes where the largest of them is under minPixels on the screen at the nearest point
   * of the mesh bounds (the trees are the last indices of a mesh, see WorldBuildingResult.treeIndexStart): sets
   * cityMeshIndexCounts. eye: the camera position, pixelsPerRadian: the screen height over the vertical field of view
   * (its tangent). minPixels 0: all trees.
   */
  public cullTrees(eye: Vector3, pixelsPerRadian: number, minPixels: number): void {
    let culled = 0;
    for (let i = 0; i < this.cityMeshes.length; i++) {
      const mesh = this.cityMeshes[i];
      let count = mesh.indexCount;
      const start = this.cityMeshTreeStarts[i];
      const bounds = this.meshBounds.get(mesh);
      if (minPixels > 0 && start < count && bounds) {
        const dx = Math.max(bounds.min.x - eye.x, 0, eye.x - bounds.max.x);
        const dy = Math.max(bounds.min.y - eye.y, 0, eye.y - bounds.max.y);
        const dz = Math.max(bounds.min.z - eye.z, 0, eye.z - bounds.max.z);
        const distance = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (this.cityMeshTreeSizes[i] * pixelsPerRadian < minPixels * distance) {
          count = start;
          culled++;
        }
      }
      this.cityMeshIndexCounts[i] = count;
    }
    this.culledTreeMeshes = culled;
  }

  public destruct(): void {
    this.setOverlay(false);
    this.clearAllTerrainTiles();
    this.clearAllCityTiles();
  }
}
