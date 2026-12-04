import Renderer from 'webGPU-framework/renderer/render/Renderer';
import ComputeShader from 'webGPU-framework/renderer/material/ComputeShader';
import ShaderBase from 'webGPU-framework/renderer/material/ShaderBase';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import ParamGroup from 'webGPU-framework/utils/params/ParamGroup';
import ParamFloat from 'webGPU-framework/utils/params/ParamFloat';
import ParamInt from 'webGPU-framework/utils/params/ParamInt';
import Texture2D from 'webGPU-framework/renderer/texture/Texture2D';
import hash from 'webGPU-framework/shaders/hash.wgsl?raw';
import r2 from 'webGPU-framework/shaders/r2.wgsl?raw';
import cameraRay from '../shaders/cameraRay.wgsl?raw';
import gBufferPacking from '../deferred/mapGBufferPacking.wgsl?raw';
import MapGBuffer from '../deferred/MapGBuffer';
import CityScene from '../../city/CityScene';
import cityLightmapSurface from './cityLightmapSurface.wgsl?raw';
import cityLightmap from './cityLightmap.wgsl?raw';
import skyVisibilityTexel from './skyVisibilityTexel.wgsl?raw';
import skyVisibilityResolve from './skyVisibilityResolve.wgsl?raw';
import skyVisibilityTrace from './skyVisibilityTrace.wgsl?raw';
import sunDetail from './sunDetail.wgsl?raw';
import sunDetailResolve from './sunDetailResolve.wgsl?raw';
import updateSunDetail from './updateSunDetail.wgsl?raw';
import type { SunDetailSettings } from '../../MapWorldSettings';

//the tile slots of the hash table: 4 x 4 texels each, 18 words with its key and time (18.9 MB). 8x the sky at half
//the texels of medium (Paris, 1080p) used 104k
const TILE_COUNT = 262144;
const TILE_SIZE = 4;
const WORK_GROUP_SIZE = 8;
//the threads of a workgroup of the trace (SUN_DETAIL_TRACE_GROUP of updateSunDetail.wgsl)
const TRACE_GROUP_SIZE = 64;
//the part of sunDetailRaysMax from which a texel no longer counts as converging
const CONVERGED_RAYS = .5;

/** What the lightmap passes to the update of the detail, besides the gBuffer: the uniforms it shares with it. */
export type SunDetailFrame = {
  camera: MapCamera;
  gBuffer: MapGBuffer;
  metersToNorm: number;
  frame: number;
  //the lightmap, read as the shading reads it, and its constants (LIGHTMAP_SIZE, TILE_COUNT, TILE_SIZE, PACKED_TEXELS)
  tileBuffer: GPUBuffer;
  lightingBuffer: GPUBuffer;
  constants: Record<string, number | boolean>;
  //uniforms of the lightmap by name: the level of a point (pixelSize ... blurTexelScale), its lookup (searchCount ...
  //levelBlend) and evictFrames
  uniforms: Record<string, number>;
  sunDirection: Vector3;
  sunRadius: number;
};

/**
 * The sun detail of the virtual lightmap: where its sun visibility is between lit and shadowed (a shadow edge or a
 * penumbra), sun visibility only in texels `shift` levels finer than the sky's (2 levels: 4x the resolution along a
 * side), in a hash table of 4 x 4 texel tiles of its own (sunDetail.wgsl). The shading reads them where the lightmap is
 * in a penumbra (sunDetailResolve.wgsl), so the sky texels can be coarse and the shadow edges still sharp.
 * Updated after the lightmap (updateSunDetail.wgsl): a claim pass of cells of cellSize reference pixels that finds the
 * penumbras and the detail texels there, and a trace of sampleCount sun rays per such cell, indirect. A texel counts its
 * rays up to raysMax, up to agreeingRaysMax while they all agree (all lit or all shadowed, half of the texels). The
 * cells whose texel has fewer than half of raysMax (or than its own maximum) are counted for the convergence of the
 * lightmap (VirtualLightmap.readBack), so the host draws until the detail converged too.
 */
export default class SunDetail {
  private readonly claimShader: ComputeShader;
  private readonly traceShader: ComputeShader;
  private readonly shaders: ComputeShader[];
  //the tiles: keys, times and texels, see sunDetail.wgsl. Made by the first update (19 MB), so the qualities without
  //the detail don't have it
  private buffer: GPUBuffer | null = null;
  //bound to the shading in its place until then (SUN_DETAIL is off)
  private readonly emptyBuffer: GPUBuffer;
  private cellsBuffer: GPUBuffer | null = null;
  //the dispatch of the trace and the counts, see sunDetailArgs of updateSunDetail.wgsl
  public readonly argsBuffer: GPUBuffer;
  private readonly indirectBuffer: GPUBuffer;
  //the levels finer than the sky, 0 off: the shadowDetail param of SunShadows, see VirtualLightmap.setSun
  public levels = 0;
  //the cells of the last update, for the convergence
  public cellCount = 0;
  private clearPending = true;

  private raysMax!: ParamInt;
  private agreeingRaysMax!: ParamInt;
  private sampleCount!: ParamInt;
  private cellSize!: ParamFloat;
  private texelsPerPixelMax!: ParamFloat;

  //the includes of the shading that reads the detail, after the ones of the lightmap (VirtualLightmap.resolveIncludes)
  public static readonly resolveIncludes = [sunDetail, sunDetailResolve];

  constructor(private renderer: Renderer, blueNoise: Texture2D, cityScene: CityScene) {
    const includes = [hash, r2, cameraRay, cityLightmapSurface, gBufferPacking, cityLightmap, skyVisibilityTexel, skyVisibilityResolve,
      skyVisibilityTrace, sunDetail];
    const options = { includes, defines: CityScene.traceDefines, asyncPipeline: true };
    this.claimShader = new ComputeShader(renderer, 'claimSunDetail', updateSunDetail, { ...options, kernel: 'claim_main' });
    this.traceShader = new ComputeShader(renderer, 'traceSunDetail', updateSunDetail, { ...options, kernel: 'trace_main' });
    this.shaders = [this.claimShader, this.traceShader];
    this.emptyBuffer = renderer.createBuffer(16, GPUBufferUsage.STORAGE);
    this.argsBuffer = renderer.createBuffer(32, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC);
    this.indirectBuffer = renderer.createBuffer(16, GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST);
    for (const s of this.shaders) {
      s.setConstant('WORK_GROUP_SIZE_X', WORK_GROUP_SIZE);
      s.setConstant('WORK_GROUP_SIZE_Y', WORK_GROUP_SIZE);
      s.setConstant('SUN_DETAIL_TILE_COUNT', TILE_COUNT);
      s.setConstant('SUN_DETAIL_CELL_SIZE', 2);
      // level + 2 only where level + 1 has no paths, as the half resolution lookup
      s.setConstant('LEVEL2_PRIOR', false);
      s.setBuffer('sunDetailArgs', this.argsBuffer);
      s.setTexture('blueNoiseTexture', blueNoise);
      cityScene.bind(s);
    }
  }

  public init(pg: ParamGroup, changed: () => void): void {
    const group = pg.addGroup('sunDetail');
    //the rays a detail texel takes, and the rays of a cell per frame (a power of 2, at most 64)
    this.raysMax = group.addParamInt('raysMax', 128, 16, 1024, { step: 16, callback: changed });
    //the rays a detail texel takes while they all agree (all reached the sun or none did): it is all lit or all
    //shadowed. At raysMax or above as many as the others. Its uniform is set on change (materials)
    this.agreeingRaysMax = group.addParamInt('agreeingRaysMax', 32, 8, 256, { step: 8, callback: changed, materials: this.shaders });
    this.sampleCount = group.addParamInt('sampleCount', 8, 1, 64, { callback: changed });
    //the cell that looks for penumbras, in reference pixels (see VirtualLightmap.getPixelScale) along a side
    this.cellSize = group.addParamFloat('cellSize', 2, 1, 8, { callback: changed });
    //the detail texels are at most this many per reference pixel along a side, whatever the levels: finer than the
    //pixels adds nothing
    this.texelsPerPixelMax = group.addParamFloat('texelsPerPixelMax', 1, .25, 4, { callback: changed });
    group.collapsed = true;
  }

  /** The params of a quality (the GUI follows); its levels go to the shadowDetail param of SunShadows. */
  public setQuality(settings: SunDetailSettings): void {
    this.texelsPerPixelMax.setValue(settings.texelsPerPixelMax);
    this.cellSize.setValue(settings.cellSize);
    this.sampleCount.setValue(settings.sampleCount);
    this.raysMax.setValue(settings.raysMax);
  }

  /** The levels the detail texels are finer than the sky's (a fraction where texelsPerPixelMax limits them). */
  public getShift(texelsPerPixel: number): number {
    return Math.max(Math.min(this.levels, Math.log2(this.texelsPerPixelMax.value / texelsPerPixel)), 0);
  }

  /** Whether there is any detail at the texelsPerPixel of the sky: at least half a level finer. */
  public isActive(texelsPerPixel: number): boolean {
    return this.levels > 0 && this.getShift(texelsPerPixel) >= .5;
  }

  public get raysMaxValue(): number {
    return this.raysMax.value;
  }

  /** The detail starts over in the next update: the sun moved, or the lightmap was reset. */
  public clear(): void {
    this.clearPending = true;
  }

  //rays per cell: a power of 2 that divides TRACE_GROUP_SIZE
  private getLanes(): number {
    let lanes = 1;
    while (lanes * 2 <= Math.min(this.sampleCount.value, TRACE_GROUP_SIZE)) lanes *= 2;
    return lanes;
  }

  /**
   * After the trace of the lightmap: the cells look for penumbras and trace the sun of their detail texels. Returns
   * false while the shaders compile (nothing was done).
   */
  public update(f: SunDetailFrame, texelsPerPixel: number): boolean {
    if (!this.buffer) {
      //zeroed: no tiles
      this.buffer = this.renderer.createBuffer(TILE_COUNT * (2 + TILE_SIZE * TILE_SIZE) * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      for (const s of this.shaders) s.setBuffer('sunDetailBuffer', this.buffer);
    }
    const target = f.gBuffer.target;
    const cellSize = Math.max(1, Math.round(this.cellSize.value * (f.uniforms.pixelScale ?? 1)));
    for (const s of this.shaders) {
      s.setConstant('SUN_DETAIL_CELL_SIZE', cellSize);
      for (const [name, value] of Object.entries(f.constants)) s.setConstant(name, value);
    }
    let ready = true;
    for (const s of this.shaders) ready = s.ready && ready;
    if (!ready) return false;
    if (this.clearPending) {
      this.renderer.clearBuffer(this.buffer);
      this.renderer.clearBuffer(this.argsBuffer);
      this.clearPending = false;
    }
    const countX = Math.ceil(target.width / (WORK_GROUP_SIZE * cellSize));
    const countY = Math.ceil(target.height / (WORK_GROUP_SIZE * cellSize));
    const cellCount = countX * countY * WORK_GROUP_SIZE * WORK_GROUP_SIZE;
    this.cellCount = Math.ceil(target.width / cellSize) * Math.ceil(target.height / cellSize);
    if (!this.cellsBuffer || this.cellsBuffer.size < cellCount * 8) {
      this.cellsBuffer?.destroy();
      this.cellsBuffer = this.renderer.createBuffer(cellCount * 8, GPUBufferUsage.STORAGE);
      for (const s of this.shaders) s.setBuffer('sunDetailCells', this.cellsBuffer);
    }
    const camera = f.camera;
    for (const s of this.shaders) {
      s.setVector2('resolution', target.size);
      s.setMatrix('inverseProjection', camera.projectionMatrix.inverse);
      s.setMatrix('inverseView', camera.viewMatrix.inverse);
      s.setMatrix('viewProjection', camera.viewProjection);
      s.setVector3('cameraPosition', camera.worldPosition);
      s.setTexture('gBufferTexture', f.gBuffer.view);
      s.setTexture('gBufferAtlasTexture', f.gBuffer.atlasView);
      s.setTexture('gBufferDepth', f.gBuffer.depthView);
      s.setVector2('depthParams', MapGBuffer.depthParams(camera));
      s.setFloat('atlasStep', MapGBuffer.atlasStep(f.metersToNorm));
      s.setFloat('frame', f.frame);
      for (const [name, value] of Object.entries(f.uniforms)) s.setFloat(name, value);
      s.setVector3('sunDirection', f.sunDirection);
      s.setFloat('sunRadius', f.sunRadius);
      s.setFloat('sunDetailShift', this.getShift(texelsPerPixel));
      s.setFloat('sunDetailRaysMax', this.raysMax.value);
      s.setFloat('sunDetailConvergedRays', this.raysMax.value * CONVERGED_RAYS);
      s.setFloat('sunDetailSampleCount', this.getLanes());
      s.setBuffer('tileBuffer', f.tileBuffer);
      s.setBuffer('lightingBuffer', f.lightingBuffer);
    }
    //all but the count of the tiles
    this.renderer.clearBuffer(this.argsBuffer, 0, 28);
    this.renderer.dispatchCompute(this.claimShader, countX, countY, 1);
    this.renderer.copyBufferToBuffer(this.argsBuffer, this.indirectBuffer, 0, 0, 16);
    this.renderer.dispatchComputeIndirect(this.traceShader, this.indirectBuffer);
    return true;
  }

  /**
   * The detail on a material of the shading (with resolveIncludes): its buffer and uniforms, on: the override SUN_DETAIL,
   * off until the first update made the buffer.
   */
  public bindShading(material: ShaderBase, on: boolean, texelsPerPixel: number): void {
    material.setConstant('SUN_DETAIL', on && this.buffer != null);
    material.setConstant('SUN_DETAIL_TILE_COUNT', TILE_COUNT);
    material.setBuffer('sunDetailBuffer', this.buffer ?? this.emptyBuffer);
    material.setFloat('sunDetailShift', this.getShift(texelsPerPixel));
    material.setFloat('sunDetailRaysMax', this.raysMax.value);
  }

  /** For tests: the counts of the last update, see sunDetailArgs of updateSunDetail.wgsl. */
  public async readStats(): Promise<{ tracing: number; noisy: number; penumbra: number; tiles: number; cells: number }> {
    const a = await this.renderer.readBuffer(this.argsBuffer, Uint32Array);
    return { tracing: a[3], noisy: a[4], penumbra: a[5], tiles: a[7], cells: this.cellCount };
  }

  public destruct(): void {
    this.buffer?.destroy();
    this.emptyBuffer.destroy();
    this.cellsBuffer?.destroy();
    this.argsBuffer.destroy();
    this.indirectBuffer.destroy();
  }
}
