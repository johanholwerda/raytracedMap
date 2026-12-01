import Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Color from 'webGPU-framework/renderer/math/Color';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import Matrix4x4 from 'webGPU-framework/renderer/math/Matrix4x4';
import Camera from 'webGPU-framework/renderer/camera/Camera';
import cityLightmapSurface from '../virtualLightmap/cityLightmapSurface.wgsl?raw';
import packing from './mapGBufferPacking.wgsl?raw';
import terrainNormal from '../shaders/terrainNormal.wgsl?raw';
import shader from './mapGBuffer.wgsl?raw';
import snow from '../shaders/snow.wgsl?raw';
import { GBUFFER_ATLAS_STEP_M } from '../../city/cityLayout';

// the materials the 5 bits of the gBuffer can tell apart, see mapGBufferPacking.wgsl
const MATERIAL_MAX = 32;
// how far (m) the ground and its layers can be in front of a building that still covers them, see render: of view depth,
// and above a roof of height
const BUILDING_BIAS_M = 4;
// the ground this far (m, of view depth) in front of a roof can still be less than BUILDING_BIAS_M above it: the height
// over a roof is along the view ray, 4 m of it is 40 m of ray at 6 degrees. Not further: a rise in the ground far in
// front of a building, seen from low, would give way to its roof
const BUILDING_ROOF_RANGE_M = 40;

/**
 * The gBuffer of MapWorld, drawn once per frame with the jittered camera (see TAA). Everything that used to draw the
 * scene again reads it: the deferred shading (DeferredShading), the city lightmap update, the SSAO and the TAA.
 * 2 targets of 12 bytes per pixel together (rg32uint: the lightmap surface id, the normal, the material and the high bits
 * of the wall atlas position, r32uint: its low bits) and the depth, which the readers turn into the camera distance.
 * The depth is reversed (1 at the near plane, 0 far away, cleared to 0) and depth32float, in this pass only: float
 * precision where the depth is small, so the distance is exact to about 1e-7 of itself. A standard depth near 1 was off
 * by up to 1e-4 of the distance (cm), more than the ray offset of the sky visibility trace (MIN_DIST).
 * Packed as in mapGBufferPacking.wgsl (the readers include it). The albedo of a material is in paletteBuffer. 16 bytes
 * written per pixel of the buildings, 12 of the ground and its layers (they don't write target 1, only a wall reads it),
 * and the passes that only need the distance (SSAO, TAA) read 4 bytes per sample. No MSAA.
 * The buildings cover the ground that is less than BUILDING_BIAS_M in front of them or above their roofs (see render):
 * the ground drops those pixels itself, so the depth of every pixel is still that of the surface it shows.
 */
export default class MapGBuffer {
  private renderer: Renderer;
  public readonly target: RenderTexture;
  private materials: VertexFragmentShader[] = [];
  // the ones without walls: the ground and its layers, which read buildingDepth and buildingSurface
  private groundMaterials: VertexFragmentShader[] = [];
  // the depth and target 0 (for the normal) of the buildings alone, copied from target between them and the ground (see
  // render)
  private buildingDepth: GPUTexture | null = null;
  private buildingSurface: GPUTexture | null = null;
  private readonly depthParamsScratch = new Vector2();
  private readonly biasScratch = new Vector2();
  // the palette index of each material, and the palette entries in use (see addPaletteColors)
  private materialIndices = new Map<VertexFragmentShader, number>();
  private paletteCount = 0;
  private readonly clearColor = new Color(0, 0, 0, 0);
  // the viewProjection of the camera with the depth reversed: clip z' = w - z
  private readonly reverseDepth = new Matrix4x4(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 1, 1);
  private readonly viewProjection = new Matrix4x4();
  // the albedo of each material (rgb, as the param, not squared), array<vec4<f32>> for the deferred shading
  public readonly paletteBuffer: GPUBuffer;
  // goes up with every change of the palette: for what bakes its albedos (FarMap)
  public paletteVersion = 0;
  private readonly palette = new Float32Array(MATERIAL_MAX * 4);
  //the includes of a shader that reads the gBuffer
  public static readonly readIncludes = [packing];

  constructor(renderer: Renderer) {
    this.renderer = renderer;
    this.target = new RenderTexture(renderer, 1, 1, {
      formats: ['rg32uint', 'r32uint'],
      // read after the pass: the camera distance, see getGBufferDistance in mapGBufferPacking.wgsl
      depth: true,
      depthFormat: 'depth32float',
      sampleCount: 1,
      scaleToCanvas: true,
      toScreen: false,
    });
    this.paletteBuffer = renderer.createBuffer(this.palette.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'mapGBufferPalette');
  }

  //the surface id, the normal, the material and the high bits of the wall atlas position
  public get view(): GPUTextureView {
    return this.target.views[0];
  }

  //the low bits of the wall atlas position
  public get atlasView(): GPUTextureView {
    return this.target.views[1];
  }

  //the depth, a texture_depth_2d
  public get depthView(): GPUTextureView {
    return this.target.depthStencilView!;
  }

  /**
   * The uniform depthParams of a reader of the depth (see getGBufferDistance in mapGBufferPacking.wgsl): 1 / the view
   * depth is depth * x + y. In double precision here, so the reader has no cancellation.
   */
  public static depthParams(camera: Camera, out: Vector2 = new Vector2()): Vector2 {
    const near = camera.projection.near, far = camera.projection.far;
    return out.setValues((far - near) / (near * far), 1 / far);
  }

  /** The step of the wall atlas positions in the gBuffer, in world units. The readers get it as a uniform. */
  public static atlasStep(metersToNorm: number): number {
    return GBUFFER_ATLAS_STEP_M * metersToNorm;
  }

  /**
   * A material that draws into the gBuffer. walls: the buildings, with the lightmap attribute and the selection
   * highlight. cullMode: 'back' for closed meshes, 'none' for the ground quad, whose winding doesn't matter. snowy: the
   * snow lies on it (the define SNOW of mapGBuffer.wgsl, its uniforms set by MapGeometry.setSnow). groundAtlas: the
   * ground of the far tiles, with the materials of their layers from GroundAtlas (the define GROUND_ATLAS, with SNOW),
   * sharing the palette entry of the material `like` (the ground) instead of a new one
   */
  public createMaterial(baseColor: Vector3, walls: boolean, cullMode: GPUCullMode = 'back', snowy = false, groundAtlas: { like: VertexFragmentShader } | null = null): VertexFragmentShader {
    const index = groundAtlas ? this.materialIndex(groundAtlas.like) : this.addPaletteColors([[baseColor.x, baseColor.y, baseColor.z]]);
    snowy ||= groundAtlas !== null;
    const material = new VertexFragmentShader(this.renderer, 'mapGBuffer', shader, {
      includes: snowy ? [cityLightmapSurface, packing, terrainNormal, snow] : [cityLightmapSurface, packing, terrainNormal],
      defines: walls ? { WALLS: true } : groundAtlas ? { SNOW: true, GROUND_ATLAS: true } : snowy ? { SNOW: true } : {},
      // the scene is drawn every frame, so it can be missing for the frames that its pipeline compiles in
      asyncPipeline: true,
    });
    material.cullMode = cullMode;
    // the wall atlas position (target 1) is only read on a wall (getGBufferSurface): the ground and the layers leave it as it
    // is, which saves its bytes on most of the pixels
    if (!walls) {
      material.setTargetWriteMask(1, 0);
      material.setVector2('buildingBias', this.biasScratch.setValues(0, 0));
      this.groundMaterials.push(material);
    }
    // the reversed depth: nearer is larger
    material.depthCompare = 'greater';
    material.setFloat('material', index);
    material.setFloat('selectedID', -1);
    material.setFloat('tileID', 0);
    material.setVector2('wallTile', new Vector2(0, 0));
    material.setFloat('treeMaterial', 0);
    // no snow until MapGeometry.setSnow: the line out of reach
    if (snowy) material.setFloat('snowLine', 1e9);
    this.materials.push(material);
    this.materialIndices.set(material, index);
    return material;
  }

  /**
   * Palette entries without a material of their own: a material with WALLS picks them per vertex (the trees, see
   * mapGBuffer.wgsl). Returns the index of the first.
   */
  public addPaletteColors(colors: [number, number, number][]): number {
    const index = this.paletteCount;
    if (index + colors.length > MATERIAL_MAX) throw new Error(`MapGBuffer: more than ${MATERIAL_MAX} materials`);
    colors.forEach((c, i) => this.palette.set([c[0], c[1], c[2], 1], (index + i) * 4));
    this.paletteCount += colors.length;
    this.renderer.writeBuffer(this.paletteBuffer, this.palette);
    this.paletteVersion++;
    return index;
  }

  /** Changes the albedo of a palette entry (of createMaterial or addPaletteColors). */
  public setPaletteColor(index: number, color: [number, number, number]): void {
    this.palette.set([color[0], color[1], color[2], 1], index * 4);
    this.renderer.writeBuffer(this.paletteBuffer, this.palette);
    this.paletteVersion++;
  }

  /** The index of a material of createMaterial, as getGBufferMaterial of mapGBufferPacking.wgsl reads it. */
  public materialIndex(material: VertexFragmentShader): number {
    return this.materialIndices.get(material) ?? -1;
  }

  /**
   * Draws the gBuffer with the camera of this frame: the draws of the callbacks go into it, the buildings (the
   * materials with walls, null: none) and then the ground and its layers.
   * The ground that is less than BUILDING_BIAS_M (of view depth) in front of a building is left out, so it doesn't stick
   * out of a building it is just above, while a hill further in front still covers it. Along the view ray that is only
   * BUILDING_BIAS_M times the sine of its slope of height, centimeters from a low camera: where the building is a roof
   * (its normal faces up) the ground is also left out while it is less than BUILDING_BIAS_M of height above the point of
   * the roof behind it, at any slope of the ray (up to BUILDING_ROOF_RANGE_M of view depth). Not on a wall: the part of
   * it under the ground would show through all the ground in front of it.
   * Not a depth bias on the buildings: the depth would be off by it, and with it every position the readers make of it
   * (the lightmap texel, the origin of the shadow rays, the SSAO, the reprojection of the TAA), or all of them would
   * have to know which pixels are buildings to take it off, the ones that only read the depth too. The ground tests
   * itself instead (see mapGBuffer.wgsl), against the depth and the normal of the buildings alone: a copy of the depth
   * and target 0 between the 2 passes, as a pass can't read what it writes. That is 12 bytes per pixel read and
   * written, 4 read per ground fragment and 8 more where a building is within BUILDING_ROOF_RANGE_M behind it.
   */
  public render(camera: Camera, metersToNorm: number, drawBuildings: (() => void) | null, drawGround: () => void): void {
    const atlasStep = MapGBuffer.atlasStep(metersToNorm);
    Matrix4x4.multiply(this.reverseDepth, camera.viewProjection, this.viewProjection);
    for (const material of this.materials) {
      material.setMatrix('viewProjection', this.viewProjection);
      material.setVector3('cameraPosition', camera.worldPosition);
      material.setFloat('atlasStep', atlasStep);
    }
    const depthParams = MapGBuffer.depthParams(camera, this.depthParamsScratch);
    for (const material of this.groundMaterials) {
      material.setVector2('depthParams', depthParams);
      material.setVector2('buildingBias', drawBuildings
        ? this.biasScratch.setValues(BUILDING_BIAS_M * metersToNorm, BUILDING_ROOF_RANGE_M * metersToNorm) : this.biasScratch.setValues(0, 0));
    }
    this.renderer.startRenderPass(this.target, { clearColor: this.clearColor, colorClear: true, depthClear: true, depthClearValue: 0 }, 0, 'mapGBuffer');
    // the pass sized the target
    this.updateBuildingCopies();
    if (drawBuildings) {
      drawBuildings();
      this.renderer.copyTextureToTexture(this.target.depthStencilAttachment!, this.buildingDepth!);
      this.renderer.copyTextureToTexture(this.target.attachments[0], this.buildingSurface!);
      this.renderer.startRenderPass(this.target, { colorClear: false, depthClear: false }, 0, 'mapGBufferGround');
    }
    drawGround();
  }

  // buildingDepth and buildingSurface at the size of target, bound to the ground materials
  private updateBuildingCopies(): void {
    const depth = this.target.depthStencilAttachment!;
    const surface = this.target.attachments[0];
    const current = this.buildingDepth;
    if (current && current.width === depth.width && current.height === depth.height) return;
    if (current) this.renderer.destroyAfterSubmit(current);
    if (this.buildingSurface) this.renderer.destroyAfterSubmit(this.buildingSurface);
    const size = [depth.width, depth.height];
    this.buildingDepth = this.renderer.device.createTexture({
      label: 'mapGBufferBuildingDepth', size, format: depth.format,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    this.buildingSurface = this.renderer.device.createTexture({
      label: 'mapGBufferBuildingSurface', size, format: surface.format,
      usage: GPUTextureUsage.COPY_DST | GPUTextureUsage.TEXTURE_BINDING,
    });
    const depthView = this.buildingDepth.createView();
    const surfaceView = this.buildingSurface.createView();
    for (const material of this.groundMaterials) {
      material.setTexture('buildingDepth', depthView);
      material.setTexture('buildingSurface', surfaceView);
    }
  }

  public destruct(): void {
    this.target.destruct();
    this.buildingDepth?.destroy();
    this.buildingSurface?.destroy();
    this.paletteBuffer.destroy();
  }
}
