import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import type MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import toneMap from 'webGPU-framework/shaders/toneMap.wgsl?raw';
import type MapGeometry from './MapGeometry';
import type { CityMeshes } from './MapGeometry';
import cameraRay from './shaders/cameraRay.wgsl?raw';
import skyAtmosphere from './sky/skyAtmosphere.wgsl?raw';
import forwardSky from './sky/forwardSky.wgsl?raw';

/**
 * The forward quality: the map shaded forward, without the gBuffer, lightmap, SSAO, TAA or tilt-shift, over the sky of
 * the atmosphere (forwardSky.wgsl, see MapSky). Only drawn when something changed, else its last image is presented
 * again.
 */
export default class ForwardPath {
  // The forward quality's image, with the depth its shading tests. Created when the forward quality is first drawn.
  private forwardRT?: RenderTexture;
  // The forward image in forwardRT is not of the current view: the deferred path drew while it was not.
  private stale: boolean = true;
  // the sky behind the map: takes the shading params by name (materials) and the sky (MapSky.bind)
  private readonly skyMaterial: VertexFragmentShader;

  constructor(private renderer: Renderer, private geometry: MapGeometry) {
    this.skyMaterial = new VertexFragmentShader(renderer, 'forwardSky', forwardSky, { includes: [cameraRay, toneMap, skyAtmosphere] });
    this.skyMaterial.depthWriteEnabled = false;
    this.skyMaterial.depthCompare = 'always';
  }

  /** The material of the sky, which takes the shading params by name and reads the sky (MapSky.bind). */
  public get materials(): VertexFragmentShader[] {
    return [this.skyMaterial];
  }

  /** The deferred path drew: draw again when the forward path comes back. */
  public markStale(): void {
    this.stale = true;
  }

  /**
   * The image into image, which ScreenComposite puts on the screen (see TiltShift.prepareSharp).
   * @param shadowStrength of the shadow map, the only shadows the forward shading has (0: none)
   * @param changed something changed since the last frame: the map is drawn again
   * @returns whether the map was drawn (else image keeps the last one)
   */
  public draw(camera: MapCamera, city: CityMeshes | null, selectedID: number, shadowStrength: number,
    boundingBoxes: boolean, changed: boolean): boolean {
    const sceneColor = this.getForwardRT();
    const renderMap = changed || this.stale;
    this.stale = false;

    this.geometry.resetStats();
    if (renderMap) {
      for (const m of this.geometry.forwardMaterials) m.setFloat('shadowStrength', shadowStrength);
      // the sky, then the map over it
      this.skyMaterial.setMatrix('inverseProjection', camera.projectionMatrix.inverse);
      this.skyMaterial.setMatrix('inverseView', camera.viewMatrix.inverse);
      this.skyMaterial.setVector3('cameraPosition', camera.worldPosition);
      this.renderer.blit(null, sceneColor, this.skyMaterial, true);
      this.renderer.startRenderPass(sceneColor, { colorClear: false, depthClear: true }, 0, 'mapForward');
      this.geometry.drawForward(camera, city, selectedID);
      if (boundingBoxes) {
        this.renderer.startRenderPass(sceneColor, { colorClear: false, depthClear: false });
        this.geometry.drawBoundingBoxes(camera.viewProjection, city);
      }
    }
    return renderMap;
  }

  /** The forward image of the last draw. */
  public get image(): RenderTexture {
    return this.getForwardRT();
  }

  private getForwardRT(): RenderTexture {
    this.forwardRT ??= new RenderTexture(this.renderer, 1, 1, {
      formats: ['rgb10a2unorm'],
      depth: true,
      // only draw's pass tests it, the bounding boxes after it don't
      discardDepth: true,
      sampleCount: 1,
      scaleToCanvas: true,
      toScreen: false,
    });
    return this.forwardRT;
  }

  destruct(): void {
    this.forwardRT?.destruct();
  }
}
