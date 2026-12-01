import Renderer from 'webGPU-framework/renderer/render/Renderer';
import WebGPUPreLoader from 'webGPU-framework/renderer/core/WebGPUPreLoader';
import LogGL from 'webGPU-framework/renderer/core/LogGL';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import ParamGroup from 'webGPU-framework/utils/params/ParamGroup';
import ParamBool from 'webGPU-framework/utils/params/ParamBool';
import ParamSelect from 'webGPU-framework/utils/params/ParamSelect';
import ParamsGui from 'webGPU-framework/utils/paramsGui/ParamsGui';
import type MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import { isMobile } from 'webGPU-framework/renderer/utils/Browser';
import KeyListener from 'webGPU-framework/utils/input/KeyListener';
import { KEY_P } from 'webGPU-framework/utils/input/Key';
import { saveCanvasToDisk } from 'webGPU-framework/utils/image/ImageUtils';
import type { LatLngBounds } from './map/geo';
import MapManager from './map/MapManager';
import MapCameraRig, { CAMERA_DISTANCE_START, CAMERA_PITCH_START, yawAwayFromSun } from './camera/MapCameraRig';
import MapRenderer from './rendering/MapRenderer';
import ZoomBlur from './rendering/zoomBlur/ZoomBlur';
import MapUrlSync from './MapUrlSync';
import MapWorldBench from './debug/MapWorldBench';
import MapWorldVideo from './debug/MapWorldVideo';
import BuildingPicker from './ui/BuildingPicker';
import FarMap from './farMap/FarMap';
import FarMapLabels from './farMap/FarMapLabels';
import { farAtmosphere, farBandFade, farFogStrength, RECENTER_DISTANCE } from './farMap/farMapCoords';
import MapWorldUI from './ui/MapWorldUI';
import {
  QUALITIES, Quality, qualitySettings, randomTimeOfDay, TIMES_OF_DAY, TimeOfDay, timeOfDaySettings, timeOfDaySunAngles,
} from './MapWorldSettings';

/** The quality the map starts with, see the quality param. */
// the Random button: the least angle between the view direction and the direction to the sun, radians (60 degrees)
const RANDOM_MIN_SUN_ANGLE = Math.PI / 3;
// 1 / seconds: how fast the far map fades out over the 3D map once its tiles are there, see updateFarBand
const FAR_HOLD_RATE = 3;

function startQuality(): Quality {
  return isMobile() ? Quality.Medium : Quality.High;
}

/**
 * The sandbox page loads eruda (the mobile console, a cogwheel + wrench button) for every example on mobile. MapWorld
 * doesn't want it: tapping it opened the browser console. eruda loads async from a CDN, so wait for it, then destroy it.
 */
function removeMobileConsole(): void {
  let tries = 0;
  const check = () => {
    const eruda = (window as any).eruda;
    if (eruda) {
      try { eruda.destroy(); } catch { /* not initialised yet: try again */ tries++; if (tries < 100) setTimeout(check, 100); }
    } else if (++tries < 100) {
      setTimeout(check, 100);
    }
  };
  check();
}

/**
 * World version of MapNetherlands: the same renderer (cascaded VSM sun shadows, click-to-pick buildings, URL camera
 * sync, 2D region picker), but shaded deferred, fed by worldwide OpenStreetMap data:
 *  - ground layers + extruded buildings from OpenFreeMap vector tiles
 *    (OpenMapTiles schema, one request per tile), and
 *  - street addresses for clicked buildings from Nominatim.
 * It starts on a random major world capital.
 *
 * The parts:
 *  - MapManager: the map data (the place, the tile streaming, the heights of the ground), it starts before the GPU
 *  - MapCameraRig: the orbit camera riding the ground, and the airplane mode
 *  - MapRenderer: draws the frame (the shadows, the deferred or the forward path, the post), with the shading params
 *  - MapUrlSync, BuildingPicker and MapWorldUI (the DOM overlays)
 * This class starts them, ties them together (a new place, the elevation, the quality, the time of day) and runs the
 * frame loop.
 */
export default class MapWorld {
  private renderer!: Renderer;
  private mapManager: MapManager;
  private cameraRig!: MapCameraRig;
  private mapRenderer!: MapRenderer;
  // the motion blur of the zoom, over the 3D map and the far map
  private zoomBlur!: ZoomBlur;
  private urlSync?: MapUrlSync;
  private picker!: BuildingPicker;
  private ui!: MapWorldUI;
  // the map from far above, past the band of farMapCoords.ts. Made the first time the camera reaches the band (or a
  // flight leaves the 3D map, see drawFarMap): its atlas
  // (128 MB) and workers cost nothing on a page that is never zoomed out
  private farMap: FarMap | null = null;
  // the names of the cities on the far map in its map style, made with it
  private farLabels: FarMapLabels | null = null;
  private canvasParent!: HTMLElement;
  // the farMapTiles param: the edges of its tiles drawn
  private farTiles?: ParamBool;
  // the fade of the far map by the camera distance (farBandFade) in the last frame (-1: before the first), see updateFarBand
  private farBandFade: number = -1;
  // the camera went into the crossfade of the band zooming out (and hasn't zoomed back in): no 3D tiles load
  private farLeaving: boolean = false;
  // the far map is held over the 3D map while its tiles load: 1 when the camera comes back from the far map, down to 0
  // once the 3D tiles of the view are there
  private farHold: number = 0;
  // the fade the far map last drew with (-1: it didn't), and whether the 3D map drew in the last frame
  private farDrawnFade: number = -1;
  private drew3D: boolean = true;
  // for comparing the 2 maps in the band (from the console): the fade of the far map over the 3D map, which then always draws
  public farFadeOverride: number | null = null;
  private quality!: ParamSelect;
  private timeOfDay!: ParamSelect;
  // Renders on every other vsync of a 120 Hz screen: an even 60 fps instead of an uneven 80 (1 and 2 vsyncs mixed).
  private cap60!: ParamBool;
  private logDrawInfo!: ParamBool;
  // The rAF time of the last rendered frame, ms.
  private lastFrameTime: number = -Infinity;
  // ?time=sunset: the time of day preset to start with, see init
  private urlTimeOfDay?: TimeOfDay;
  // P saves the canvas as a png, right after the next drawn frame: a WebGPU canvas only holds its image in the task
  // that drew it.
  private screenshotRequested: boolean = false;

  // ?bench: the self-running benchmark, see MapWorldBench
  private bench?: MapWorldBench;
  // ?video: a frame at a time for video/record.mjs instead of on requestAnimationFrame, see MapWorldVideo
  private video?: MapWorldVideo;

  constructor() {
    this.mapManager = new MapManager({
      onTileError: (msg) => this.ui?.showTileError(msg),
      onRedraw: () => this.mapRenderer.markDirty(),
      onContentChanged: () => {
        this.mapRenderer.markDirty();
        this.mapRenderer.ssao?.reset();
      },
      onClearSelection: () => this.picker.clearSelection(),
      onElevationChanged: () => this.applyElevation(),
    });
  }

  // What the scripts in video/ read through window.__mapWorld.
  get camera(): MapCamera { return this.cameraRig.camera; }
  get tileStreamer() { return this.mapManager.tileStreamer; }
  get workerPool() { return this.mapManager.workerPool; }
  get geometry() { return this.mapRenderer.geometry; }
  get frameState() { return this.mapRenderer.frameState; }

  /**
   * A param by its path from MapWorld or one of its parts (the renderer, the water, the snow, the map manager, the
   * camera rig), e.g. 'quality', 'animateWater', 'tiltShift.aperture': for ?set of MapWorldBench and the params of
   * MapWorldVideo. Private fields too. Undefined when no part has it.
   */
  public findParam(path: string): any {
    const roots: object[] = [this, this.mapRenderer, this.mapRenderer.water, this.mapRenderer.snow, this.mapManager, this.cameraRig];
    for (const root of roots) {
      let target: any = root;
      for (const key of path.split('.')) target = target?.[key];
      if (target?.setValue) return target;
    }
    return undefined;
  }

  // false when WebGPU isn't available: the Renderer then shows its "WebGPU Not Supported" message and nothing else starts
  async start(canvasParent: HTMLElement, preloader: WebGPUPreLoader, uiVisible: boolean): Promise<boolean> {
    LogGL.ENABLED = true;
    this.canvasParent = canvasParent;

    // router5 strips query params on start; bootstrap.ts keeps the original.
    const urlParams = new URLSearchParams(window.location.search || (window as any).__initialSearch || '');

    // The tiles of the first view, before the GPU: asking for the WebGPU device takes half a second or more of waiting,
    // in which the tiles are fetched and built already (see MapManager.startTiles). The map draws them in its first
    // frames. Of the quality init starts with: its view distance
    const map = this.mapManager;
    const tilesStarted = map.startTiles(urlParams, canvasParent, qualitySettings[startQuality()].viewDistanceMax);

    this.renderer = new Renderer();
    // ?res=2160: the canvas this many pixels high, for timings at a fixed resolution
    // const res = parseFloat(urlParams.get('res') ?? '');
    // const pixelRatio = res > 0 ? res / Math.max(canvasParent.getBoundingClientRect().height, 1) : -1;

    // No MSAA: the TAA anti-aliases with the camera jitter.
    // On desktop the adapter's storage binding limit (the Renderer lowers the request to it), for lightmaps over 4096
    // (very high quality). Phones keep the default 128 MiB: their lightmap falls back to 4096, see getFittingSize of
    // VirtualLightmap. CityScene stays at its 128 MiB whatever the limit
    const requiredLimits: Record<string, GPUSize64> = isMobile() ? {} : { maxStorageBufferBindingSize: 2 ** 32 };
    await this.renderer.init(canvasParent, { sampleCount: 1, pixelRatio: -1, requiredLimits });
    if (!this.renderer.device) {
      map.workerPool.destroy();
      return false;
    }
    // await this.renderer.init(canvasParent, { sampleCount: 1, pixelRatio: 1});
    if (urlParams.has('bench')) {
      this.bench = new MapWorldBench(this.renderer, urlParams);
      // for setting params from the console between runs
      (window as any).__mapWorld = this;
    }
    // for video/tileLatency.mjs, which reads the timings and moves the camera
    if (urlParams.has('tileTimings') || urlParams.has('remote')) (window as any).__mapWorld = this;
    if (urlParams.has('video')) this.video = this.createVideo();
    // ?farRgba: the far map's atlas uncompressed, for comparing with BC1
    if (urlParams.has('farRgba')) FarMap.compressAtlas = false;
    this.renderer.setClearColor(0, 0, 0, 1);

    this.cameraRig = new MapCameraRig(this.renderer, map.projection, map.heightField, () => !map.elevationEnabled,
      (origin, direction) => map.buildingsEnabled ? this.mapRenderer.skyLightmap.cityScene.pick(origin, direction)?.t ?? null : null);
    this.mapRenderer = new MapRenderer(this.renderer, preloader, this.camera, map.projection, map.heightField);
    this.zoomBlur = new ZoomBlur(this.renderer, this.mapRenderer.skyLightmap.blueNoise);
    this.mapRenderer.onViewDistanceMaxChange = (distance) => {
      this.cameraRig.updateFarPlane(distance);
      map.tileStreamer.setViewDistanceMax(distance);
    };
    // Click-to-select buildings; the address comes from Nominatim.
    this.picker = new BuildingPicker(this.renderer, canvasParent, () => this.mapRenderer.markDirty());

    KeyListener.addKeyHitEvent(KEY_P, () => this.screenshotRequested = true);

    this.ui = new MapWorldUI(canvasParent, {
      onRandomCity: () => void this.goToRandomCity(),
      onToggleAirplane: () => this.cameraRig.toggleAirplane(),
      onGoToPlace: (place) => {
        LogGL.log(`[MapWorld] search: ${place.title} (${place.lat.toFixed(5)}, ${place.lng.toFixed(5)})`);
        this.flyTo(place.lat, place.lng, undefined, { title: place.title, subtitle: place.subtitle });
      },
    });

    // where the tiles startTiles asked for go: the built ones wait for the first frame
    const view = this.mapRenderer;
    map.tileStreamer.attach({
      renderer: this.renderer,
      camera: this.camera,
      layers: view.geometry.layers,
      meshBounds: view.geometry.meshBounds,
      cityScene: view.skyLightmap.cityScene,
      roads: view.traffic,
      ground: view.geometry.groundBuffer,
      sunGround: view.geometry.sunGroundBuffer,
      flatLayers: () => view.geometry.flatLayersWanted,
    });
    // the globe's tiles in the streamer's overlay: they have their own workers (FarMap)
    map.tileStreamer.farMapStats = () => this.farMap?.getOverlayStats() ?? null;

    const { urlCamera, city, time } = await tilesStarted;
    // not in a bench: its frames have to compare between runs
    const timeIndex = TIMES_OF_DAY.indexOf(urlParams.get('time') ?? time ?? '');
    if (!this.bench && timeIndex >= 0) this.urlTimeOfDay = timeIndex as TimeOfDay;
    this.urlSync = new MapUrlSync();
    if (city) this.ui.showLocationTitle(city.name, city.landmark || undefined);
    if (!this.video && !this.bench) this.ui.showControlsHint();

    // the place is set and its tiles are asked for (startTiles): the rest of loadFromBounds
    this.resetView();
    if (urlCamera) this.cameraRig.applyUrlCamera(urlCamera);
    return true;
  }

  /** Bounds centered on lat/lng with the DEFAULT_BOUNDS span, see MapManager. Also for video/loadTiming.mjs. */
  private boundsAround(lat: number, lng: number): LatLngBounds {
    return this.mapManager.boundsAround(lat, lng);
  }

  /**
   * Jump to a random city (weighted by sqrt(population)) or, half the time, a
   * uniformly picked notable building. Avoids landing where we already are.
   */
  private async goToRandomCity(): Promise<void> {
    const place = await this.mapManager.pickRandomPlace(this.camera.pivot.position);
    LogGL.log(`[MapWorld] random location: ${place.label}`);
    // another time of day too, at the top of the flight: high over the globe, where the change of the light doesn't show
    // on the 3D map (the param's callback applies it, the GUI follows). The map centers on the place when the flight
    // comes down, which sets the sun angles for its latitude
    let timeOfDay = randomTimeOfDay();
    for (let i = 0; i < 8 && timeOfDay === this.timeOfDay.value; i++) timeOfDay = randomTimeOfDay();
    this.flyTo(place.lat, place.lng, timeOfDay, { title: place.title, subtitle: place.building });
  }

  /**
   * Flies the camera to a place (MapCameraRig.flyTo): out of the 3D map onto the globe, over it and down, landing on the
   * view a place starts with, the yaw not into the sun (at the latitude of the place). timeOfDay: the time of day it
   * switches to at the top of the flight, where the 3D map isn't drawn (the yaw is turned away from its sun).
   * label: the location title, faded in when the flight lands (the one of the place left goes at once).
   */
  private flyTo(lat: number, lng: number, timeOfDay?: TimeOfDay, label?: { title: string; subtitle?: string }): void {
    this.ui.hideLocationTitle();
    // the elevation of the place, while the camera is on its way
    if (this.mapManager.elevationEnabled) this.mapManager.elevation.preload(lat, lng);
    const settings = timeOfDaySettings[timeOfDay ?? this.timeOfDay.value as TimeOfDay];
    const { angleX, angleY } = timeOfDaySunAngles(settings, lat);
    const yaw = yawAwayFromSun(CAMERA_PITCH_START, this.camera.rotationController.eulerXY.y, angleX, angleY, RANDOM_MIN_SUN_ANGLE);
    this.cameraRig.flyTo(lat, lng, { pitch: CAMERA_PITCH_START, yaw, distance: CAMERA_DISTANCE_START },
      timeOfDay === undefined ? undefined : () => this.timeOfDay.setValue(timeOfDay),
      label ? () => this.ui.showLocationTitle(label.title, label.subtitle) : undefined);
  }

  /** The video mode: what MapWorldVideo needs of the map, the streaming and the plane. */
  private createVideo(): MapWorldVideo {
    const projection = this.mapManager.projection;
    // the plane of the app (the camera rig comes later than this), a place() shot changes them
    type PlaneDefaults = { minHeight: number; maxHeight: number; speed: number; cruisePitch: number };
    let saved: PlaneDefaults | undefined;
    const airplane = () => {
      const plane = this.cameraRig.airplane;
      const defaults: PlaneDefaults = saved ??= { minHeight: plane.minHeight, maxHeight: plane.maxHeight, speed: plane.speed, cruisePitch: plane.cruisePitch };
      return { plane, defaults };
    };
    return new MapWorldVideo(this.renderer, {
      findParam: (path) => this.findParam(path),
      step: () => this.update(),
      load: (lat, lng) => this.loadFromBounds(this.boundsAround(lat, lng)),
      place: (east, north, height, yaw, speed, pitch) => {
        const { plane, defaults } = airplane();
        if (!plane.active) plane.enter(projection.metersToNorm);
        // a shot may fly lower or higher than the keys can
        plane.minHeight = Math.min(defaults.minHeight, height);
        plane.maxHeight = Math.max(defaults.maxHeight, height);
        plane.speed = speed;
        plane.cruisePitch = pitch;
        plane.place(east, -north, height * projection.metersToNorm, yaw);
      },
      view: (view) => {
        const { plane } = airplane();
        if (plane.active) plane.exit();
        this.cameraRig.applyUrlCamera(view);
        // exit() left its own zoom target, the orbit camera would ease to it
        this.camera.zoomTargetDistance = this.camera.distance;
        this.camera.rotationController.resetSpeed();
      },
      fly: () => {
        const { plane, defaults } = airplane();
        Object.assign(plane, defaults);
        plane.enter(projection.metersToNorm);
      },
      metersToNorm: () => projection.metersToNorm,
      settled: () => this.mapManager.tileStreamer.isIdle() && !this.mapRenderer.skyLightmap.converging,
      // something over the camera: the roof of the building it is in
      inside: () => this.mapRenderer.skyLightmap.cityScene.pick(this.camera.worldPosition, Vector3.UP) != null,
    });
  }

  /** Re-center the projection on a region and (re)start tile streaming there. */
  private async loadFromBounds(bounds: LatLngBounds): Promise<void> {
    this.mapManager.stopStreaming();
    this.picker.clearSelection();

    this.mapManager.setPlace(bounds);
    this.resetView();
  }

  /** After setPlace: the camera on the center of the new projection, all that was of the old one gone, the tiles streaming. */
  private resetView(): void {
    // the sun stands elsewhere at another latitude (before init, applyTimeOfDay does it)
    if (this.timeOfDay) this.applySunAngles();
    // Another projection center: everything the lightmap and the histories hold is somewhere else now, all geometry
    // jumps, no history reprojects.
    this.mapRenderer.resetHistories();
    // the plane keeps flying, around the new center
    this.cameraRig.recenter();
    this.mapManager.restartStreaming();
    this.mapRenderer.markDirty();
  }

  public init(): void {
    const paramGroup = new ParamGroup('controls');
    this.mapRenderer.initDrawMode(paramGroup);
    this.quality = paramGroup.addParamSelect('quality', startQuality(), QUALITIES, { callback: () => this.applyQuality() });
    // the one of the URL, else a random one on every load, except in a bench: its frames have to compare between runs
    const timeOfDay = this.bench ? TimeOfDay.Afternoon : this.urlTimeOfDay ?? randomTimeOfDay();
    this.timeOfDay = paramGroup.addParamSelect('timeOfDay', timeOfDay, TIMES_OF_DAY, { callback: () => {
      this.applyTimeOfDay();
      // the GUI or a random city changed it: into the URL (once the camera stands still)
      this.urlSync?.markPending();
    } });
    this.cap60 = paramGroup.addParamBool('cap60fps', isMobile());
    // the edges of the tiles of the far map, see FarMap
    const farTiles = this.farTiles = paramGroup.addParamBool('farMapTiles', false, { callback: () => {
      if (this.farMap) this.farMap.debugTiles = farTiles.value;
      this.farDrawnFade = -1;
    } });
    this.logDrawInfo = paramGroup.addParamBool('logDrawInfo', false);
    const layersGroup = paramGroup.addGroup('Layers');
    this.mapRenderer.initLayerParams(layersGroup);
    this.mapManager.initParams(layersGroup);
    if (this.mapManager.elevationEnabled !== this.mapRenderer.geometry.elevation) this.applyElevation();

    this.mapRenderer.initShadingParams(paramGroup);
    this.applyTimeOfDay();

    this.mapRenderer.initPasses(paramGroup);
    this.zoomBlur.init(paramGroup);
    this.mapManager.tileStreamer.init(paramGroup);
    this.applyQuality();

    if (isMobile()) {
      paramGroup.collapsed = true;
      removeMobileConsole();
    }
    paramGroup.collapseChildrenRecursive();
    new ParamsGui(paramGroup);
    this.bench?.applyParams((path) => this.findParam(path));

    this.update();
    if (this.video) this.video.ready = true;
  }

  /** The qualitySettings of the quality param into the renderer (the GUI follows) and the pixel ratio of the canvas. */
  private applyQuality(): void {
    const settings = qualitySettings[this.quality.value as Quality];
    this.mapRenderer.applyQuality(settings);
    // the canvas resizes in the next renderer.update()
    this.renderer.canvasManager.pixelRatioMax = settings.pixelRatioMax;
  }

  /** The timeOfDaySettings of the timeOfDay param into the sun angle, exposure and haze params (which the GUI follows). */
  private applyTimeOfDay(): void {
    const settings = timeOfDaySettings[this.timeOfDay.value as TimeOfDay];
    this.applySunAngles();
    this.mapRenderer.setTimeOfDay(settings);
  }

  /** The sun angles of the timeOfDay param at the latitude of the projection center, see timeOfDaySunAngles. */
  private applySunAngles(): void {
    const { angleX, angleY } = this.sunAngles();
    this.mapRenderer.sun.setSunAngles(angleX, angleY);
  }

  /** The sun angles (elevation, heading) of the timeOfDay param at the latitude of the projection center. */
  private sunAngles(): { angleX: number; angleY: number } {
    const settings = timeOfDaySettings[this.timeOfDay.value as TimeOfDay];
    return timeOfDaySunAngles(settings, this.mapManager.projection.latMid);
  }

  /** The elevation param to the tiles (they load again) and the ground (meshes or the flat quad). */
  private applyElevation(): void {
    const on = this.mapManager.elevationEnabled;
    this.mapRenderer.geometry.elevation = on;
    this.mapManager.applyElevation();
    this.picker.clearSelection();
    // the ground and the buildings move: what the lightmap and the histories hold is somewhere else now
    this.mapRenderer.resetHistories();
    this.mapManager.tileStreamer.resetStreamingPosition();
    this.mapRenderer.markDirty();
  }

  /** Into the URL once the camera stands still, see MapUrlSync. Not while flying (the plane never stands still), in a bench or a video. */
  private updateUrl(moving: boolean): void {
    if (!this.urlSync || this.bench || this.video || this.cameraRig.airplane.active) return;
    const projection = this.mapManager.projection;
    const pivot = this.camera.pivot.position;
    // in the band and past it the pivot is on the plane of the far map
    // in the band and past it the pivot is on the globe (the same place, see MapCameraRig.globe)
    const latLng = this.cameraRig.band > 0 ? this.cameraRig.globe : projection.worldToLatLng(pivot.x, pivot.z);
    this.urlSync.update(moving, this.camera, projection, latLng, this.timeOfDay.value as TimeOfDay);
  }

  /**
   * Where the camera is in the band of the far map (see farMapCoords.ts): the 3D tiles stream below its end (a camera
   * past it would see more of them than can be loaded), and when the camera comes back from past it, far from the center
   * of the map, the map centers on the pivot (as a picked place: its tiles load there). Then the far map stays over the
   * 3D map until the tiles of the view are there, and fades out. Zooming out the 3D tiles stop at the start of the
   * crossfade already: their fetches and builds held back the far map's, it faded in without its detail (a flight from a
   * random city). Zooming back in they stream again. Returns the fade of the far map over the 3D map, and whether the 3D
   * map draws (the far map doesn't cover it all).
   */
  private updateFarBand(): { fade: number; draw3D: boolean } {
    const map = this.mapManager;
    const bandFade = farBandFade(this.cameraRig.band);
    if (this.farBandFade >= 1 && bandFade < 1) {
      const pivot = this.camera.pivot.position;
      map.setStreaming3D(true);
      if (Math.hypot(pivot.x, pivot.z) > RECENTER_DISTANCE) {
        const { lat, lng } = this.cameraRig.globe;
        LogGL.log(`[MapWorld] back from the far map at (${lat.toFixed(5)}, ${lng.toFixed(5)})`);
        void this.loadFromBounds(this.boundsAround(lat, lng));
      }
      this.farHold = 1;
    }
    // which way the camera goes through the crossfade (not on the first frame: a camera that starts in it, from the URL,
    // loads its 3D tiles); standing still it keeps the way it went
    if (bandFade <= 0) this.farLeaving = false;
    else if (this.farBandFade >= 0 && bandFade !== this.farBandFade) this.farLeaving = bandFade > this.farBandFade;
    this.farBandFade = bandFade;
    map.setStreaming3D(bandFade < 1 && !this.farLeaving);
    if (bandFade >= 1) {
      this.farHold = 0;
    } else if (this.farHold > 0 && map.tileStreamer.isViewIdle()) {
      this.farHold = Math.max(this.farHold - this.renderer.time.dt * FAR_HOLD_RATE, 0);
    }
    if (this.farFadeOverride !== null) return { fade: this.farFadeOverride, draw3D: true };
    return { fade: Math.max(bandFade, this.farHold), draw3D: bandFade < 1 };
  }

  public update(time: number = 0): void {
    // Skip the vsyncs less than a 60 fps frame after the last rendered one. The 4 ms slack keeps a frame that is a
    // bit early (rAF times jitter) from being skipped: on a 120 Hz screen that renders every 2nd vsync, at 60 Hz every one.
    // Off while the profiler records: the idle vsyncs let the GPU clock down, so the passes time 1.5-3x too long.
    if (this.cap60.value && !this.bench && !this.video && !this.renderer.profiler.recording && time - this.lastFrameTime < 1000 / 60 - 4) {
      window.requestAnimationFrame((t) => this.update(t));
      return;
    }
    this.lastFrameTime = time;
    this.renderer.update(this.bench ? this.bench.nextTime() : this.video ? this.video.nextTime() : time);
    const map = this.mapManager;
    const camera = this.camera;
    // Without the jitter of the last frame, so camera.changed only sees the camera motion. The renderer jitters it.
    camera.projection.resetJitter();
    this.bench?.moveCamera(camera);
    this.cameraRig.update(this.video?.stick ?? this.ui?.joystickValue, !this.video && !this.bench);
    this.cameraRig.updateFarPlane(this.mapRenderer.viewDistance);
    const far = this.updateFarBand();

    const tilesLoading = map.update(this.renderer.time.dt, this.mapRenderer.sun.lightDir);
    this.mapRenderer.updateFrustum();
    const cameraMoving = camera.changed;
    this.updateUrl(cameraMoving);

    const streamer = map.tileStreamer;
    if (far.draw3D) {
      // back from the far map: what the histories hold is of another view
      if (!this.drew3D) this.mapRenderer.resetHistories();
      this.render3D(cameraMoving, tilesLoading);
    } else {
      this.picker.discardClick();
    }
    this.drew3D = far.draw3D;
    this.drawFarMap(far.fade, far.draw3D);
    // Over all of the frame. A zoom moves the camera, so the frame drew the canvas: the 3D map draws it every frame, the
    // far map when the camera moved.
    this.zoomBlur.update(this.cameraRig.earthView, this.renderer.time.dt, far.fade);
    this.zoomBlur.draw();
    map.frameSubmitted();

    if (this.screenshotRequested) {
      this.screenshotRequested = false;
      const stamp = new Date().toISOString().slice(0, 19).replace(/[T:]/g, '-');
      saveCanvasToDisk(this.renderer.canvas, `raytracedmap-${stamp}.png`);
    }
    if (this.bench) {
      const lm = this.mapRenderer.skyLightmap;
      this.bench.afterFrame(this.frameState, streamer.isIdle(), lm.unconvergedCells / Math.max(lm.cellCount, 1));
    }
    camera.projection.resetJitter();

    if (far.draw3D && map.buildingsEnabled) this.picker.update(camera.viewProjection, camera.worldPosition, streamer);

    // the video steps the frames itself
    if (!this.video) window.requestAnimationFrame((t) => this.update(t));
  }

  /** The 3D map of this frame (MapRenderer), up to the canvas. */
  private render3D(cameraMoving: boolean, tilesLoading: boolean): void {
    const map = this.mapManager;
    const camera = this.camera;
    map.cullTrees(camera, this.renderer.canvas.height);
    const streamer = map.tileStreamer;
    const pivot = camera.pivot.position;
    this.mapRenderer.render({
      cameraMoving,
      tilesLoading,
      cityTilesChanged: streamer.consumeCityTilesChanged(),
      groundChanged: streamer.consumeGroundChanged(),
      sunGroundChanged: streamer.consumeSunGroundChanged(),
      city: map.visibleCity,
      shadowCasters: { meshes: streamer.cityMeshes, quantization: streamer.cityMeshQuantization },
      lastCityTile: streamer.lastCityTile,
      selectedID: this.picker.selectedID,
      shadowsAhead: this.cameraRig.shadowsAhead(),
      pivotLatitude: map.projection.worldToLatLng(pivot.x, pivot.z).lat,
      originHeightM: map.elevation.originHeight,
    });
    if (this.logDrawInfo.value) {
      const stats = this.mapRenderer.geometry.stats;
      console.log(
        'meshCount', stats.meshCount,
        'vertexCount', stats.vertexCount,
        'culledCount', stats.culledCount,
        'workers', streamer.activeWorkers,
      );
    }
  }

  /**
   * The far map: its tiles from the band on (they load while the camera turns down, before it fades in), drawn over the
   * 3D map with the fade. Past the band (no 3D map) only when the view or its tiles changed: the canvas keeps the last.
   */
  private drawFarMap(fade: number, drew3D: boolean): void {
    const rig = this.cameraRig;
    const destination = rig.destination, origin = rig.leaving;
    // a flight on its way up out of the 3D map: the tiles of the place it leaves load before it reaches the band
    const before = rig.band <= 0 && fade <= 0;
    if (before) {
      this.farDrawnFade = -1;
      this.farLabels?.update(() => null, 0, false);
      if (!origin) return;
    }
    const flight = destination ? { destination, origin, viewFirst: origin !== null && rig.band < 1 } : null;
    const canvas = this.renderer.canvas;
    if (!this.farMap) {
      const map = this.mapManager;
      this.farMap = new FarMap(this.renderer, map.projection, map.tileService, this.mapRenderer.sky, this.mapRenderer.geometry.farPalette);
      this.farMap.debugTiles = this.farTiles?.value === true;
      // not in a video or a bench: their frames are the canvas
      // a click on a city flies to it
      if (!this.video && !this.bench) {
        this.farLabels = new FarMapLabels(this.canvasParent, this.renderer.canvas, (city) => {
          LogGL.log(`[MapWorld] city label: ${city.name}`);
          this.flyTo(city.lat, city.lng, undefined, { title: city.name, subtitle: city.landmark || undefined });
        });
      }
    }
    const farMap = this.farMap;
    farMap.setShading(this.mapRenderer.farShading);
    const changed = farMap.update(this.camera, rig.globe, canvas.width, canvas.height, flight, !before, this.farHold > 0);
    if (before) {
      this.renderer.finish();
      return;
    }
    // also on the frame after a zoom blurred one, without a change: the canvas would keep the blurred image
    if (fade > 0 && (drew3D || changed || this.camera.changed || this.zoomBlur.applied || fade !== this.farDrawnFade)) {
      // where the 3D map has no tiles yet the far map is drawn whole (see FarMap.draw)
      farMap.draw(fade, farFogStrength(this.camera.distance), farAtmosphere(this.camera.distance, this.mapManager.projection),
        drew3D ? this.mapRenderer.farHoles : null);
      this.farDrawnFade = fade;
    } else if (fade <= 0) {
      this.farDrawnFade = -1;
    }
    this.renderer.finish();
    // the names fade in over the second half of the map style
    this.camera.projection.resetJitter();
    const labels = fade * Math.min(Math.max(farMap.mapStyle * 2 - 1, 0), 1);
    this.farLabels?.update((lat, lng) => farMap.project(lat, lng), labels, this.camera.changed);
  }

  destruct(): void {
    this.ui?.destruct();
    this.cameraRig?.destruct();
    this.picker?.destruct();
    this.urlSync?.destruct();
    this.mapManager.destruct();
    this.mapRenderer?.destruct();
    this.zoomBlur?.destruct();
    this.farMap?.destruct();
    this.farLabels?.destruct();
  }
}
