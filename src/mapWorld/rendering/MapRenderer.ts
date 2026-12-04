import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import type WebGPUPreLoader from 'webGPU-framework/renderer/core/WebGPUPreLoader';
import type Matrix4x4 from 'webGPU-framework/renderer/math/Matrix4x4';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import type Mesh from 'webGPU-framework/renderer/mesh/Mesh';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import type ZoomBlur from './zoomBlur/ZoomBlur';
import type MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import type ParamBool from 'webGPU-framework/utils/params/ParamBool';
import type ParamFloat from 'webGPU-framework/utils/params/ParamFloat';
import type ParamGroup from 'webGPU-framework/utils/params/ParamGroup';
import type ParamSelect from 'webGPU-framework/utils/params/ParamSelect';
import type MapProjection from '../map/MapProjection';
import type TerrainHeightField from '../map/TerrainHeightField';
import type WorldTileStreamer from '../map/WorldTileStreamer';
import { TREE_CROWN_COLORS, TREE_TRUNK_COLOR } from '../map/worldTrees';
import CarTraffic from '../cars/CarTraffic';
import type { MapWorldFrameState } from '../debug/MapWorldBench';
import WallAtlasView from '../debug/WallAtlasView';
import LayerAtlasView from '../debug/LayerAtlasView';
import {
  DRAW_MODES, DrawMode, type QualitySettings, SHADOW_VIEWS, ShadowMode, SKY_VISIBILITY_VIEWS, type TimeOfDaySettings,
} from '../MapWorldSettings';
import MapGeometry, { type CityMeshes } from './MapGeometry';
import MapSnow from './MapSnow';
import ForwardPath from './ForwardPath';
import PostProcess from './PostProcess';
import type { DeferredFrame } from './DeferredFrame';
import DeferredShading from './deferred/DeferredShading';
import MapGBuffer from './deferred/MapGBuffer';
import MapWater from './deferred/MapWater';
import ReprojectedSSAO, { SSAOMode } from './ssao/ReprojectedSSAO';
import TAA from './taa/TAA';
import TiltShift from './tiltShift/TiltShift';
import ScreenComposite, { ScreenMode } from './screenComposite/ScreenComposite';
import VirtualLightmap, { LightmapView } from './virtualLightmap/VirtualLightmap';
import type { LightmapBlur } from './virtualLightmap/VirtualLightmap';
import SunShadows from './sun/SunShadows';
import MapSky from './sky/MapSky';
import type { ShadowMapAhead } from './sun/ShadowMap';
import type { FarMapShading } from '../farMap/FarMap';

// The SSAO (ReprojectedSSAO): off since 2026-11-23, on the sky term alone it is too subtle next to the sky visibility
// lightmap. Not constructed (nor in the GUI) while false. Its params then take their defaults, no quality sets them; the
// qualities had amount 1, rayMarchSteps 6 (1 on low), randomStep on medium. Cost at 4K (3080): 0.55 ms with 6 steps,
// 0.19 ms with 1 (only the contact occlusion), 0.20 ms with randomStep (~44% of the occlusion).
const SSAO_ENABLED = false;

/** What MapRenderer.render needs of the rest of the map in a frame. */
export type MapFrame = {
  cameraMoving: boolean;
  // tiles of the view are loading, see MapManager.update
  tilesLoading: boolean;
  // city tiles came or went (WorldTileStreamer.consumeCityTilesChanged)
  cityTilesChanged: boolean;
  // ground tiles came or went (WorldTileStreamer.consumeGroundChanged)
  groundChanged: boolean;
  // the ground of the sun's map of the hills came or went (WorldTileStreamer.consumeSunGroundChanged): not when a tile
  // only switched its level of detail
  sunGroundChanged: boolean;
  // the building meshes to draw, null while the buildings are hidden
  city: CityMeshes | null;
  // the building meshes that cast shadows into the shadow map (also while hidden)
  shadowCasters: { meshes: Mesh[]; quantization: number[] };
  // for the wallAtlas drawMode
  lastCityTile: WorldTileStreamer['lastCityTile'];
  // the building the picker selected, -1 without
  selectedID: number;
  // the shadow cascades in front of the plane, see MapCameraRig.shadowsAhead
  shadowsAhead: ShadowMapAhead | null;
  // for the snow line
  pivotLatitude: number;
  originHeightM: number;
};

/**
 * Draws the map, shaded deferred: 1 gBuffer pass with a jittered camera (MapGBuffer), shaded once per pixel
 * (DeferredShading) with the light of the virtual lightmap, the reprojected SSAO over it, and TAA instead of
 * MSAA, then the PostProcess (the AO composite, the cars and the tilt-shift). The forward quality takes the
 * ForwardPath instead. It owns the passes, what is drawn (MapGeometry, CarTraffic), the sun (SunShadows), the water
 * (MapWater), the snow (MapSnow), the params of the shading and the last pass onto the screen (ScreenComposite).
 *
 * A frame: the shadows (shadow map, terrain sun), then the forward path, the deferred path or a debug view. The
 * deferred path decides what it does at its start (beginDeferredFrame), draws the scene (drawDeferredScene) and the post.
 * Then (present) the image onto the screen, with the far map, which is prepared in between.
 */
export default class MapRenderer {
  public readonly geometry: MapGeometry;
  public readonly sun: SunShadows;
  // The sky the points see instead of the sky term, see VirtualLightmap. It owns the CityScene.
  public readonly skyLightmap: VirtualLightmap;
  // The cars on the roads, drawn over the converged image, see CarTraffic.
  public readonly traffic: CarTraffic;
  public readonly taa: TAA;
  public readonly tiltShift: TiltShift;
  // null without SSAO_ENABLED: not constructed then
  public readonly ssao: ReprojectedSSAO | null = null;
  public readonly water: MapWater;
  public readonly snow: MapSnow;
  // the sky of the atmosphere for the sun of SunShadows: the sky, its light, the sun light and the end of the fog
  public readonly sky: MapSky;
  // the last pass onto the screen: the tilt-shift of the 3D map and the far map (FarMap binds into it), see present
  public readonly screen: ScreenComposite;
  // the 3D map of the last render went into the screen composite (the tilt-shift's prepare), not onto the canvas (the
  // debug views), and the deferred path drew it
  private mapInComposite: boolean = false;
  private drewDeferred: boolean = false;
  private gBuffer: MapGBuffer;
  private deferred: DeferredShading;
  private wallAtlasView: WallAtlasView;
  private layerAtlasView: LayerAtlasView;
  private forwardPath: ForwardPath;
  private post: PostProcess;
  // The shaded gBuffer of this frame (jittered), the TAA resolves it. A static view stops being drawn once the TAA
  // converged: its history is re-presented, the SSAO composites over it.
  private sceneColorRT: RenderTexture;

  public drawMode!: ParamSelect;
  // QualitySettings.forward of the quality param
  private forward: boolean = false;
  // how the shading puts a color on the screen, which the horizon of the sky follows (MapSky.update)
  private exposure!: ParamFloat;
  private skyLight!: ParamFloat;
  private contrast!: ParamFloat;
  private toneMap!: ParamBool;
  private distanceFog!: ParamFloat;
  // Where the map ends, in world units from the camera: the fog is 1 there (see getFog in deferredShading.wgsl), the
  // far plane, the ground quad and the ground tiles reach that far (see applyViewDistanceMax). At least 3: the pivot is
  // up to 2 (setDistanceLimit) from the camera and stays out of the fog
  private viewDistanceMax!: ParamFloat;
  // the far plane and the tiles follow viewDistanceMax, see MapWorld
  public onViewDistanceMaxChange?: (distance: number) => void;

  // the map draws again: a param or what is drawn changed
  private dirty: boolean = true;
  // a render pipeline was being made async in the last frame, see render
  private pipelinesWerePending = false;
  // ReprojectedSSAO.restartVersion the shading (its TAA history) holds, -1 without the AO in the shading (skyOnly).
  private shadedSSAORestart: number = -1;
  // The shadow map was not updated in a frame (ray traced shadows, overdraw): it may miss casters that came or went.
  private shadowMapSkipped: boolean = false;
  // what the last frame did, for the bench and video/tileLatency.mjs
  public frameState: MapWorldFrameState = {
    newJitter: false, lightmapUpdating: false, ssaoAccumulating: false, renderMap: false, tilesLoading: false, cameraMoving: false,
  };

  constructor(private renderer: Renderer, preloader: WebGPUPreLoader, private camera: MapCamera, private projection: MapProjection,
    private heightField: TerrainHeightField) {
    if (SSAO_ENABLED) this.ssao = new ReprojectedSSAO(renderer, preloader);
    this.taa = new TAA(renderer);
    this.screen = new ScreenComposite(renderer);
    this.tiltShift = new TiltShift(renderer, this.screen.material);
    // The AO converges to fewer samples under the blur, the lightmap texels follow it too
    this.tiltShift.onChange = () => {
      this.ssao?.reset();
      this.dirty = true;
    };
    this.gBuffer = new MapGBuffer(renderer);
    this.deferred = new DeferredShading(renderer);
    this.sceneColorRT = new RenderTexture(renderer, 1, 1, {
      // 10 bits: the TAA reads it, the 1 / 255 steps of 8 bits would show through its average (see TiltShift)
      formats: ['rgb10a2unorm'],
      sampleCount: 1,
      scaleToCanvas: true,
    });

    this.skyLightmap = new VirtualLightmap(renderer, preloader);
    this.skyLightmap.onChange = () => this.dirty = true;
    // The deferred shading reads the lightmap.
    for (const material of this.deferred.materials) this.skyLightmap.addResolveMaterial(material, true);
    // the points on the sun of the soft ray traced shadows
    this.deferred.bindBlueNoise(this.skyLightmap.blueNoise);

    this.traffic = new CarTraffic(renderer, projection);
    // The cars are lit by the sky visibility of the ground under them (looked up per car).
    for (const shader of this.traffic.resolveShaders) this.skyLightmap.addResolveMaterial(shader);
    // The ray traced shadows on the cars (per car) trace the buildings of the lightmap.
    this.traffic.bindCity(this.skyLightmap.cityScene);
    this.traffic.setHeightField(heightField);

    this.geometry = new MapGeometry(renderer, projection, this.gBuffer);
    // on by default, see the elevation param
    this.geometry.elevation = true;
    // The water reflections trace the buildings of the lightmap.
    this.deferred.bindCity(this.skyLightmap.cityScene);
    this.water = new MapWater(renderer, this.deferred, this.gBuffer, this.geometry, this.skyLightmap.cityScene, heightField);
    this.snow = new MapSnow(this.geometry, this.water.horizon, projection, heightField);
    // the colors of what the rays of its reduced reflection pass hit are lit by the lightmap
    for (const material of this.water.reflectionMaterials) this.skyLightmap.addResolveMaterial(material, false, true);

    this.sun = new SunShadows(renderer);
    this.wallAtlasView = new WallAtlasView(renderer);
    this.layerAtlasView = new LayerAtlasView(renderer, this.geometry.groundAtlas, this.gBuffer.paletteBuffer, this.geometry.groundPaletteIndex);
    for (const material of this.materials) this.sun.bindResources(material);
    // the hills for the ray traced sun shadows, which trace only the buildings and the trees
    for (const material of [...this.deferred.materials, ...this.traffic.materials, ...this.water.materials]) {
      this.sun.terrainSun.bind(material);
    }
    // and its height map for the ground in the water reflections, with the materials of the ground for its color
    for (const material of [...this.deferred.materials, ...this.water.materials]) this.sun.terrainSun.bindHeights(material);
    for (const material of this.water.materials) this.sun.terrainSun.bindMaterials(material);

    this.forwardPath = new ForwardPath(renderer, this.geometry);
    this.sky = new MapSky(renderer);
    for (const material of this.shadingMaterials) this.sky.bind(material);
    // the far map's air and fog
    this.sky.bind(this.screen.material);
    this.post = new PostProcess(renderer, this.taa, this.tiltShift, this.traffic, this.gBuffer, this.sceneColorRT);
  }

  /** The map draws again in the next frame. */
  public markDirty(): void {
    this.dirty = true;
  }

  /**
   * What the deferred shading lights the ground with and puts it on the screen with, for the far map to bake its tiles
   * the same (see FarMap.setShading). Updates the sky first, as render does (the far map draws without the 3D map too):
   * before its first frame, after a change of the sun.
   */
  public updateFarShading(): FarMapShading {
    const display = { exposure: this.exposure.value, contrast: this.contrast.value, toneMap: this.toneMap.value };
    // as render does: the map draws again when the sky changed
    if (this.sky.update(this.sun.lightDir, display)) this.dirty = true;
    return {
      lightDirection: this.sun.lightDir,
      ...display,
      skyLight: this.skyLight.value,
      distanceFog: this.distanceFog.value,
      viewDistanceMax: this.viewDistanceMax.value,
      skyVersion: this.sky.version,
      ...this.geometry.farLayers,
    };
  }

  /** The ground or the projection moved: what the lightmap, the shadow map and the histories hold is somewhere else now. */
  public resetHistories(): void {
    this.skyLightmap.reset();
    this.sun.shadowMap.reset();
    this.taa.invalidate();
    this.ssao?.reset();
  }

  /**
   * The gBuffer of the last frame, for the far map to see where the 3D map has no surface (its tiles not loaded there,
   * see FarMap.prepareComposite). Null where there is none: the forward path, the geometry views.
   */
  public get farHoles(): GPUTextureView | null {
    return this.forward || this.showGeometryView ? null : this.gBuffer.view;
  }

  /** The value of the viewDistanceMax param, see there. */
  public get viewDistance(): number {
    return this.viewDistanceMax.value;
  }

  /** The drawMode param, the first of the controls. */
  public initDrawMode(paramGroup: ParamGroup): void {
    this.drawMode = paramGroup.addParamSelect('drawMode', DrawMode.Full, DRAW_MODES, { callback: () => this.applyDrawMode() });
  }

  /** The layers of the map, on or off. */
  public initLayerParams(layersGroup: ParamGroup): void {
    const setDirty = () => this.dirty = true;
    for (const layer of this.geometry.layers) {
      layer.enabled = layersGroup.addParamBool(layer.def.label, layer.def.defaultOn, { callback: setDirty });
    }
  }

  /** The Map colors and the Shading groups (with the Snow and the Water). */
  public initShadingParams(paramGroup: ParamGroup): void {
    const setDirty = () => this.dirty = true;
    // the albedos of the map (as the params, not squared), in the gBuffer palette and the forward materials
    const pgColors = paramGroup.addGroup('Map colors');
    const toVector3 = (c: [number, number, number]) => new Vector3(c[0], c[1], c[2]);
    const colorParam = (name: string, value: Vector3, apply: (v: Vector3) => void) => {
      return pgColors.addParamColor(name, value, { callback: (v) => {
        apply(v);
        this.dirty = true;
      } });
    };
    // the albedo of a building or tree in the water reflections, see shadeReflectionHit in waterReflectionColor.wgsl
    const setReflectionAlbedo = (name: string, v: Vector3) => {
      for (const m of [...this.deferred.materials, ...this.water.reflectionMaterials]) m.setVector3(name, v);
    };
    const buildingColor = colorParam('buildings', new Vector3(.8, .8, .8), (v) => {
      this.geometry.setBuildingColor(v);
      setReflectionAlbedo('reflectionBuildingAlbedo', v);
    });
    setReflectionAlbedo('reflectionBuildingAlbedo', buildingColor.value);
    colorParam('ground', new Vector3(.5, .5, .5), (v) => this.geometry.setGroundColor(v));
    this.geometry.layers.forEach((layer, i) => {
      // the glaciers take the snowColor param
      if (layer.def.key === 'glacier') return;
      colorParam(layer.def.label, toVector3(layer.def.color), (v) => this.geometry.setLayerColor(i, v));
    });
    colorParam('treeTrunks', toVector3(TREE_TRUNK_COLOR), (v) => this.geometry.setTreeTrunkColor(v));
    const crownAverage = TREE_CROWN_COLORS.reduce((a, c) => a.add(toVector3(c)), new Vector3(0, 0, 0));
    const crownColor = colorParam('treeCrowns', crownAverage.multiplyScalar(1 / TREE_CROWN_COLORS.length), (v) => {
      this.geometry.setTreeCrownColor(v);
      setReflectionAlbedo('reflectionTreeAlbedo', v);
    });
    setReflectionAlbedo('reflectionTreeAlbedo', crownColor.value);

    const pgShading = paramGroup.addGroup('Shading');

    const sunAndSky = pgShading.addGroup('Sun and Sky');

    // the snow above the snow line (see map/snowLine.ts), on the ground and the layers of MapGeometry's SNOW_LAYERS
    this.snow.initParams(pgShading, setDirty);

    const params = { materials: this.shadingMaterials, callback: setDirty };
    // the atmosphere (haze, skyBrightness), see MapSky
    this.sky.initParams(sunAndSky, setDirty);
    // scales the light of the sky on the surfaces, not the sky itself: shadows lighter or darker
    this.skyLight = sunAndSky.addParamFloat('skyLight', 1, 0, 4, params);

    this.distanceFog = pgShading.addParamFloat('distanceFog', .25, 0, 1, params);
    this.viewDistanceMax = pgShading.addParamFloat('viewDistanceMax', 8, 3, 12, { ...params, callback: () => {
      this.applyViewDistanceMax();
      this.dirty = true;
    } });
    this.applyViewDistanceMax();
    // the layers of the far tiles are drawn from a texture where its texels are at most this many pixels on screen, see
    // MapGeometry.atlasTexelPixels. 0: off
    pgShading.addParamFloat('groundAtlas', this.geometry.atlasTexelPixels, 0, 4, { callback: (v) => {
      this.geometry.atlasTexelPixels = v;
      this.dirty = true;
    } });
    this.contrast = pgShading.addParamFloat('contrast', .2, 0, 1, params);
    this.toneMap = pgShading.addParamBool('toneMap', true, { callback: (v) => {
      this.setToneMap(v);
      this.dirty = true;
    } });
    this.setToneMap(this.toneMap.value);
    this.exposure = sunAndSky.addParamFloat('exposure', 1.5, 0, 4, params);

    this.water.initParams(pgShading, params, setDirty);

    // the angular radius of the disc of the sun in the sky, in radians: larger than the real one (.0047)
    sunAndSky.addParamFloat('sunSize', .02, 0, .1, params);
    this.sun.initParams(pgShading, sunAndSky, this.shadingMaterials, setDirty);
  }

  /** The groups of the passes, after the shading params. */
  public initPasses(paramGroup: ParamGroup): void {
    this.applyDrawMode();
    this.sun.init(paramGroup);
    this.ssao?.init(paramGroup);
    this.skyLightmap.init(paramGroup);
    this.taa.init(paramGroup);
    this.tiltShift.init(paramGroup);
    this.traffic.init(paramGroup);
  }

  /** The qualitySettings into the params of the lightmap, the TAA, the tilt-shift, the cars, the sun and the water (which the GUI follows). */
  public applyQuality(settings: QualitySettings): void {
    this.skyLightmap.enabled.setValue(settings.skyVisibility);
    this.taa.enabled.setValue(settings.TAAEnabled);
    this.tiltShift.enabled.setValue(settings.tiltShiftEnabled);
    this.tiltShift.halfRes.setValue(settings.tiltShiftHalfRes);
    this.traffic.msaa.setValue(settings.carsMSAA);
    this.traffic.perPixelLighting.setValue(settings.carsPerPixelLighting);
    this.sun.mode.setValue(settings.shadowMode);
    this.sun.detail.setValue(settings.sunDetail.levels);
    this.skyLightmap.sunDetail.setQuality(settings.sunDetail);
    this.water.applyQuality(settings);
    this.forward = settings.forward;
    this.viewDistanceMax.setValue(settings.viewDistanceMax);
    this.skyLightmap.setQuality(settings.lightMapSize,settings.texelsPerPixel, settings.traceSamplesMax, settings.sampleCount, settings.referenceCellSize, settings.lightmapResolution, settings.searchCount);
    this.skyLightmap.setTraceFrameBudget(settings.traceFrameBudgetMs);
    this.dirty = true;
  }

  /** The exposure and the sky params of a time of day (which the GUI follows); its sun is set on SunShadows. */
  public setTimeOfDay(settings: TimeOfDaySettings): void {
    this.exposure.setValue(settings.exposure);
    this.skyLight.setValue(settings.skyLight);
    this.sky.setHaze(settings.haze);
    this.sky.setSkyBrightness(settings.skyBrightness);
    this.dirty = true;
  }

  /** The tone map of the linear color (the override TONE_MAP) in every material that finishes a color for the screen. */
  private setToneMap(on: boolean): void {
    this.deferred.toneMap = on;
    for (const m of [...this.geometry.forwardMaterials, ...this.forwardPath.materials, ...this.traffic.materials]) m.setConstant('TONE_MAP', on);
  }

  /** After a change of drawMode: the debug views of the lightmap and the shadows. */
  private applyDrawMode(): void {
    const mode = this.drawMode.value as DrawMode;
    this.skyLightmap.view = SKY_VISIBILITY_VIEWS[mode] ?? LightmapView.Shaded;
    const shadowView = SHADOW_VIEWS[mode] ?? 0;
    this.deferred.shadowView = shadowView;
    // the forward shading (rendering/shaders/shading.wgsl) only has the cascades view
    for (const m of this.geometry.forwardMaterials) m.setFloat('shadowDebug', mode === DrawMode.ShadowMapCascades ? 1 : 0);
    this.dirty = true;
  }

  /** viewDistanceMax to the ground quad, and to the far plane and the tile streaming (onViewDistanceMaxChange). */
  private applyViewDistanceMax(): void {
    const distance = this.viewDistanceMax.value;
    this.onViewDistanceMaxChange?.(distance);
    this.geometry.setViewDistanceMax(distance);
  }

  /**
   * The shadowMode param as it can be: the forward shading has only the shadow map (or none), the shadows in the
   * lightmap need the lightmap (else a ray per pixel).
   */
  private get shadowMode(): ShadowMode {
    const mode = this.sun.mode.value as ShadowMode;
    if (this.forward) return mode === ShadowMode.None ? ShadowMode.None : ShadowMode.ShadowMap;
    if (mode === ShadowMode.LightmapRaytrace && !this.skyLightmap.active) return ShadowMode.Raytrace;
    return mode;
  }

  // a view of the geometry in place of the scene: the overdraw or the triangles, see drawDeferredScene
  private get showGeometryView(): boolean {
    return this.drawMode.value === DrawMode.Overdraw || this.drawMode.value === DrawMode.Triangles;
  }

  // The materials the shading params (sky, sun, fog, shadows) go to by name: the deferred shading, the forward ones and
  // the cars.
  private get materials() {
    return [...this.deferred.materials, ...this.geometry.forwardMaterials, ...this.traffic.materials];
  }

  // the materials the sun and sky params go to by their names: with the one that shades the ground in the water
  // reflections, and the reduced pass of the reflections (the light of what its rays hit, and the fog on the way to it),
  // and the sky of the forward path
  private get shadingMaterials() {
    return [...this.materials, ...this.water.materials, ...this.water.reflectionMaterials, ...this.forwardPath.materials];
  }

  /** After the camera moved: the meshes out of view are culled. */
  public updateFrustum(): void {
    this.geometry.updateFrustum(this.camera);
  }

  /** Draws the frame of the 3D map, present puts it on the screen. */
  public render(frame: MapFrame): void {
    this.mapInComposite = false;
    this.drewDeferred = false;
    // Only the deferred path draws the cars.
    if (!this.forward && !this.showGeometryView) {
      this.traffic.update(this.renderer.time.dt, this.camera, this.renderer.canvas.height);
    }
    if (this.snow.update(frame.pivotLatitude, frame.originHeightM)) this.dirty = true;
    if (this.water.updateTerrainReflection(this.skyLightmap.active, this.geometry.elevation, this.projection.metersToNorm)) this.dirty = true;

    // the sky follows the sun (the time of day, the latitude, the sun params)
    const display = { exposure: this.exposure.value, contrast: this.contrast.value, toneMap: this.toneMap.value };
    if (this.sky.update(this.sun.lightDir, display)) this.dirty = true;
    // A material whose pipeline is being made async (a draw mode or lightmap view: other overrides of the deferred
    // shading) draws with the one before until it is there. Drawn while any is made and once after: else a still view
    // converged on the old pipeline and kept its image
    const pipelinesPending = this.renderer.pendingRenderPipelines > 0;
    if (pipelinesPending || this.pipelinesWerePending) this.dirty = true;
    this.pipelinesWerePending = pipelinesPending;
    const dirty = this.dirty;
    const shadowsSettled = this.updateShadows(frame);
    const mode = this.drawMode.value as DrawMode;
    if (mode === DrawMode.ShadowMap) {
      // instead of the scene, applyDrawMode draws it again when the mode changes back
      this.sun.drawView(this.projection.metersToNorm);
    } else if (mode === DrawMode.WallAtlas) {
      this.wallAtlasView.draw(frame.lastCityTile, this.projection.metersToNorm);
    } else if (mode === DrawMode.LayerAtlas) {
      // the atlas for the camera, as the gBuffer would take it, in place of the scene
      const blur = this.tiltShift.active ? this.tiltShift.getBlur(this.camera) : { slope: 0, max: 0 };
      this.geometry.prepareGBuffer(this.camera, blur, this.gBuffer.target.height);
      this.layerAtlasView.draw();
    } else if (this.forward && !this.showGeometryView) {
      this.drawForward(frame, dirty || frame.cameraMoving || frame.tilesLoading || frame.cityTilesChanged || !shadowsSettled);
    } else {
      this.drawDeferred(frame, dirty, shadowsSettled);
    }

    this.renderer.finish();
    this.dirty = false;
  }

  /**
   * The shadow map (when the shadow mode or a debug view needs it) and the sun's view of the ground (for the ray traced
   * sun shadows and the ground in the water reflections).
   * @returns whether the shadow map is settled: its cascades are all up to date
   */
  private updateShadows(frame: MapFrame): boolean {
    let shadowsSettled = true;
    // the ground casts shadows too, with elevation (without it the flat ground is at 0, what an empty texel means)
    const ground = this.geometry.elevation ? this.geometry.groundBuffer : null;
    // the sun's map of the hills is drawn from the ground at its full grid, the same at every level of detail: a tile
    // that switches its level leaves it as it is, only its materials (the layers of that level). And the materials of a
    // tile with flat layers come from the ground atlas, baked after its ground came
    if (frame.sunGroundChanged) this.sun.terrainSun.setDirty();
    if (this.geometry.consumeFlatAtlasChanged() || frame.groundChanged) this.sun.terrainSun.setMaterialsDirty();
    // only the shadowMap mode and the debug views of the shadow map need it
    const mode = this.drawMode.value as DrawMode;
    const shadowMapNeeded = this.shadowMode === ShadowMode.ShadowMap || mode === DrawMode.ShadowMap || mode === DrawMode.ShadowMapCascades;
    if (!this.showGeometryView && shadowMapNeeded) {
      // the casters may have changed while it was skipped
      if (this.shadowMapSkipped) this.sun.shadowMap.reset();
      this.shadowMapSkipped = false;
      shadowsSettled = this.sun.update(this.camera, frame.cityTilesChanged || frame.groundChanged, frame.shadowCasters, ground, frame.shadowsAhead);
    } else {
      this.shadowMapSkipped = true;
    }
    // the rays of the ray traced sun shadows don't trace the ground: the hills come from the sun's view of it
    const rayTracedSun = this.shadowMode === ShadowMode.LightmapRaytrace || this.shadowMode === ShadowMode.Raytrace;
    // the water reflections march the height map it is made from
    const reflectTerrain = this.water.reflectsTerrain;
    if (!this.showGeometryView && (rayTracedSun || reflectTerrain)) {
      // with the materials of the ground, for its color in the water
      const field = this.heightField;
      const metersToNorm = this.projection.metersToNorm;
      const materials = reflectTerrain
        ? { draw: (viewProjection: Matrix4x4) => this.geometry.drawMaterialMap(viewProjection), top: field.maxHeightM * metersToNorm, bottom: field.minHeightM * metersToNorm }
        : null;
      this.sun.updateTerrainSun(this.camera, this.viewDistanceMax.value, this.geometry.elevation ? this.geometry.sunGroundBuffer : null,
        field.minHeightM * metersToNorm, field.maxHeightM * metersToNorm, materials);
    }
    return shadowsSettled;
  }

  /** The forward quality, see ForwardPath. The deferred path starts over when it comes back. */
  private drawForward(frame: MapFrame, changed: boolean): void {
    this.taa.invalidate();
    this.ssao?.reset();
    this.post.invalidate();
    // the forward shading has only the shadow map: none turns it down
    const strength = this.shadowMode === ShadowMode.None ? 0 : this.sun.shadowStrength.value;
    const renderMap = this.forwardPath.draw(this.camera, frame.city, frame.selectedID, strength,
      this.drawMode.value === DrawMode.BoundingBoxes, changed);
    // onto the screen as it is, without the blur
    this.tiltShift.prepareSharp(this.forwardPath.image);
    this.mapInComposite = true;
    this.frameState = {
      newJitter: false, lightmapUpdating: false, ssaoAccumulating: false, renderMap, tilesLoading: frame.tilesLoading, cameraMoving: frame.cameraMoving,
    };
  }

  private drawDeferred(frame: MapFrame, dirty: boolean, shadowsSettled: boolean): void {
    // the forward path draws again when it comes back
    this.forwardPath.markStale();
    const plan = this.beginDeferredFrame(frame, dirty, shadowsSettled);
    const { newJitter, lightmapUpdating, ssaoAccumulating, renderMap } = plan;
    this.frameState = { newJitter, lightmapUpdating, ssaoAccumulating, renderMap, tilesLoading: frame.tilesLoading, cameraMoving: frame.cameraMoving };
    this.drawDeferredScene(plan, frame);
    this.mapInComposite = this.post.draw(plan, this.camera, this.distanceFog.value, this.viewDistanceMax.value);
    this.drewDeferred = true;
  }

  /**
   * The frame onto the canvas, after render and the far map's part (FarMap.prepareComposite): the last pass (ScreenComposite)
   * with the 3D map through the tilt-shift, the far map mixed over it, or the far map alone. A frame the zoom blur blurs
   * goes into its target, and from there blurred onto the canvas. Then the debug panel of the lightmap over everything,
   * and the frame is submitted.
   * @param drew3D render drew the 3D map in this frame
   * @param far the far map goes on the screen in this frame: over the 3D map, or alone without it
   * @param zoomBlur updated for this frame (ZoomBlur.update)
   */
  public present(drew3D: boolean, far: boolean, zoomBlur: ZoomBlur): void {
    const screen = this.screen;
    const target = zoomBlur.target;
    let intoTarget = false;
    if (drew3D && this.mapInComposite) {
      screen.draw(far ? ScreenMode.Composite : ScreenMode.Map3D, false, target);
      intoTarget = target !== null;
    } else if (far) {
      // Over the debug views, which drew onto the canvas themselves: not blurred. Without them into the target.
      screen.draw(ScreenMode.FarMap, drew3D, drew3D ? null : target);
      intoTarget = !drew3D && target !== null;
    }
    zoomBlur.draw(intoTarget);
    // over everything of the frame, when its param is on: sharp, after the blur
    if (drew3D && this.drewDeferred) this.skyLightmap.drawRayGraph();
    this.renderer.finish();
  }

  /**
   * What the deferred path does in this frame. Also tells the lightmap where the sun is, and restarts the TAA when the
   * view is not static: the frame is drawn until it converged again.
   */
  private beginDeferredFrame(frame: MapFrame, dirty: boolean, shadowsSettled: boolean): DeferredFrame {
    const { cameraMoving, tilesLoading, cityTilesChanged } = frame;
    // a shadow debug view or the sky light view replaces the scene: no SSAO, tilt-shift, cars or water reflections
    const drawMode = this.drawMode.value as DrawMode;
    const debugView = SHADOW_VIEWS[drawMode] != null || drawMode === DrawMode.SkyLight;
    const useSceneColor = !this.showGeometryView;
    // The lightmap updates while the camera moves, geometry or params change, and while its texels in view converge.
    const lightmap = this.skyLightmap;
    // before converging is read below: a move of the sun clears the sun visibility of the texels
    const shadowMode = this.shadowMode;
    lightmap.setSun(shadowMode === ShadowMode.LightmapRaytrace, this.sun.lightDir, this.sun.sunRadius.value, this.sun.detail.value as number);
    const lightmapActive = lightmap.active && useSceneColor;
    // The lightmap view doesn't move with the camera: no TAA, tilt-shift or SSAO, drawn every frame
    const showsLightmap = useSceneColor && lightmap.showsLightmap;
    const geometryChanged = cameraMoving || tilesLoading || dirty || cityTilesChanged;
    const lightmapUpdating = lightmapActive && (geometryChanged || lightmap.converging);
    // The water reflections mirrored on moving ripples change every frame: the map is drawn every frame, and the TAA
    // blends it like motion instead of averaging it into a static image.
    const water = this.water.plan(useSceneColor && !debugView, lightmap.active);
    // Also over the lightmap: its texels are too coarse for the contact occlusion in the corners, the SSAO adds it.
    // Not in the sky visibility draw modes: they show the lightmap's own occlusion.
    const skyVisibilityMode = SKY_VISIBILITY_VIEWS[drawMode] != null;
    const ssao = this.ssao;
    const ssaoActive = ssao != null && useSceneColor && !showsLightmap && !skyVisibilityMode && ssao.active && !debugView;
    const ssaoMode = cameraMoving ? SSAOMode.Moving : tilesLoading ? SSAOMode.Loading : SSAOMode.Converging;
    // The AO on the sky term only, in the shading (ReprojectedSSAO.skyOnly): the map is drawn while it accumulates, the
    // TAA blends it like motion until it is settling, like the lightmap below. When it starts over or is switched, the
    // TAA history holds the old AO: the TAA starts over too.
    const ssaoInShading = ssaoActive && ssao.shadesSky;
    const shadedSSAORestart = ssaoInShading ? ssao.restartVersion : -1;
    const ssaoRestarted = shadedSSAORestart !== this.shadedSSAORestart;
    this.shadedSSAORestart = shadedSSAORestart;
    const ssaoAccumulating = ssaoActive && ssao.accumulating(ssaoMode);
    const shadedSSAOSettled = !ssaoInShading || !ssaoAccumulating || ssao!.settling;
    // A converging lightmap changes the image every frame: the TAA blends it like motion (which smooths its noise) and
    // starts its static average once the lightmap is settling (the sky visibility, see VirtualLightmap.settling):
    // its last frames go into the average, which takes the TAA as long as the lightmap needs for them.
    const lightmapSettling = lightmapUpdating && !geometryChanged && lightmap.settling;
    const isStatic = !cameraMoving && !tilesLoading && shadowsSettled && !dirty && !water.animating && (!lightmapUpdating || lightmapSettling) &&
      !ssaoRestarted && shadedSSAOSettled;
    if (!useSceneColor) {
      this.taa.invalidate();
    } else if (!isStatic) {
      this.taa.restart();
    }
    // A static view is drawn until the TAA and the lightmap converged, the AO keeps accumulating after that (in the
    // shading: the map is drawn until it converged too). Both take a new jitter offset each frame, and the gBuffer that
    // goes with it.
    const renderMap = !useSceneColor || !this.taa.converged || showsLightmap || lightmapUpdating || water.animating ||
      (ssaoInShading && ssaoAccumulating);
    const newJitter = useSceneColor && (renderMap || ssaoAccumulating);
    return {
      shadowMode, debugView, useSceneColor, showsLightmap, geometryChanged, lightmapUpdating, water,
      ssao: ssaoActive ? ssao : null, ssaoMode, ssaoInShading, ssaoAccumulating, isStatic, renderMap, newJitter,
    };
  }

  /** The gBuffer, the lightmap, the SSAO, the shading and the TAA of the deferred path. */
  private drawDeferredScene(plan: DeferredFrame, frame: MapFrame): void {
    const camera = this.camera;
    const lightmap = this.skyLightmap;
    const { shadowMode, renderMap, newJitter } = plan;
    this.taa.setCamera(camera, newJitter);
    const viewProjection = camera.viewProjection;
    // The texels of the lightmap follow the tilt-shift blur, the shading reads them with the same blur. The SSAO
    // converges to fewer samples under it.
    const blur: LightmapBlur = this.tiltShift.active && !plan.debugView ? this.tiltShift.getBlur(camera) : { slope: 0, max: 0 };
    const metersToNorm = this.projection.metersToNorm;
    const city = frame.city;

    this.water.updateRipples(plan.water, renderMap, this.renderer.time.dt);

    // The gBuffer with the camera of this frame: the shading, the lightmap, the SSAO and the TAA read it.
    this.geometry.resetStats();
    if (newJitter) {
      // the far tiles into the ground atlas, before the pass
      this.geometry.prepareGBuffer(camera, blur, this.gBuffer.target.height);
      this.gBuffer.render(camera, metersToNorm, () => this.geometry.drawGBuffer(camera, city, frame.selectedID));
    }
    if (plan.lightmapUpdating && newJitter) {
      lightmap.update({
        camera,
        blur,
        metersToNorm,
        changed: plan.geometryChanged,
        gBuffer: this.gBuffer,
      });
    }
    // The AO, before the shading reads it (skyOnly) and before the scene is presented. Called every frame it is active:
    // the reprojection needs the history of the frame before.
    if (plan.ssao) {
      plan.ssao.update(camera, this.taa, plan.ssaoMode, this.gBuffer, blur);
    } else {
      this.ssao?.reset();
    }

    // The ray traced shadows: soft with the TAA, which averages the points on the sun, hard without (no noise). They
    // trace the city of the lightmap, kept up to date here too for when the lightmap is off. With the sun in the
    // lightmap the shading reads its texels, the rays only until the lightmap has its buffers. The cars take hard rays
    // in both, at the corners of each car or per pixel (CarTraffic.perPixelLighting): they aren't in the lightmap
    const rayTraced = shadowMode === ShadowMode.LightmapRaytrace || shadowMode === ShadowMode.Raytrace;
    this.deferred.setSunShadows(shadowMode, rayTraced && this.taa.enabled.value);
    this.traffic.sunShadows = shadowMode === ShadowMode.None ? 0 : rayTraced ? 2 : 1;
    this.traffic.lightDirection.copy(this.sun.lightDir);
    if (rayTraced && plan.useSceneColor) {
      lightmap.cityScene.enable();
      lightmap.cityScene.update(this.renderer.time.frameNumber);
    }

    if (this.showGeometryView) {
      if (this.drawMode.value === DrawMode.Triangles) {
        this.geometry.prepareGBuffer(camera, blur, this.renderer.canvas.height);
        this.geometry.drawTriangles(camera, city);
      } else {
        this.geometry.drawOverdraw(camera, city);
      }
    } else if (renderMap) {
      lightmap.setResolveUniforms(camera, blur, metersToNorm, this.taa.enabled.value);
      this.water.draw(plan.water, camera, this.gBuffer, metersToNorm, this.taa.enabled.value && plan.isStatic, lightmap.readable);
      if (lightmap.halfResActive) lightmap.halfResPass.draw(camera, this.gBuffer);
      this.deferred.setSSAO(this.ssao, plan.ssaoInShading);
      this.deferred.draw(camera, this.gBuffer, this.sceneColorRT, lightmap.halfResPass);
      if (this.drawMode.value === DrawMode.BoundingBoxes) {
        this.renderer.startRenderPass(this.sceneColorRT, { colorClear: false, depthClear: false });
        this.geometry.drawBoundingBoxes(viewProjection, city);
      }
      if (!plan.showsLightmap) this.taa.resolve(camera, this.sceneColorRT, this.gBuffer.depthView, plan.isStatic);
    }
  }

  destruct(): void {
    this.geometry.destruct();
    this.ssao?.destruct();
    this.traffic.destruct();
    this.taa.destruct();
    this.gBuffer.destruct();
    this.deferred.destruct();
    this.water.destruct();
    this.skyLightmap.destruct();
    this.tiltShift.destruct();
    this.screen.destruct();
    this.sun.destruct();
    this.sky.destruct();
    this.wallAtlasView.destruct();
    this.layerAtlasView.destruct();
    this.sceneColorRT.destruct();
    this.forwardPath.destruct();
  }
}
