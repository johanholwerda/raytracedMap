import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import type RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import hash from 'webGPU-framework/shaders/hash.wgsl?raw';
import { FAR_COMPOSITE_INCLUDES } from '../../farMap/FarMap';
import tiltShiftShader from '../tiltShift/tiltShift.wgsl?raw';
import screenCompositeShader from './screenComposite.wgsl?raw';

/** What ScreenComposite.draw puts on the screen, the override MODE of screenComposite.wgsl. */
export enum ScreenMode {
  /** The 3D map through the tilt-shift. */
  Map3D = 0,
  /** The far map mixed over the 3D map through the tilt-shift, with its fade (the band). */
  Composite = 1,
  /** The far map alone (past the band), or blended over what the canvas holds. */
  FarMap = 2,
}

/**
 * The last pass of the frame onto the canvas (screenComposite.wgsl): the tilt-shift of the 3D map (TiltShift) and the
 * far map (FarMap) in one shader, each an include with its own bindings, by ScreenMode. In the band the far map is
 * mixed over the 3D map in the shader, not blended over the canvas in a pass of its own: the canvas is written once,
 * not written, read and written again, and the triangle noise goes on once, over the full precision mix.
 * TiltShift.prepare and FarMap.prepareComposite put their uniforms and textures on the material; the material keeps
 * them, so a frame that doesn't prepare one again draws it as it was.
 */
export default class ScreenComposite {
  /** The uniforms and bindings of both parts go to it, see TiltShift and FarMap. */
  public readonly material: VertexFragmentShader;
  private readonly resolution = new Vector2();
  // the stand-in of the 3D map's gBuffer, see draw
  private readonly noGBuffer: GPUTextureView;

  constructor(private renderer: Renderer) {
    const m = this.material = new VertexFragmentShader(renderer, 'screenComposite', screenCompositeShader, {
      includes: [hash, ...FAR_COMPOSITE_INCLUDES, tiltShiftShader],
    });
    m.depthWriteEnabled = false;
    m.depthCompare = 'always';
    // The far map is made the first time it is wanted (FarMapLayer), the layout has its bindings from the start: stand-ins
    // until FarMap binds its own. The 3D map's (TiltShift) and the sky's (MapSky.bind) are bound by their owners.
    const dummies = renderer.dummyBindings;
    const floatTexture = dummies.getDummyTextureView({ sampleType: 'float' });
    m.setTexture('atlas', floatTexture);
    m.setTexture('styleAtlas', floatTexture);
    m.setTexture('gBufferTexture', this.noGBuffer = dummies.getDummyTextureView({ sampleType: 'uint' }));
    m.setSampler('atlasSampler', dummies.getDummySampler());
    m.setBuffer('tiles', dummies.getDummyBuffer('read-only-storage'));
  }

  /**
   * Onto the canvas. Map3D and Composite need TiltShift.prepare in the frame (or one before it, with the same image),
   * Composite and FarMap FarMap.prepareComposite.
   * over: the far map (FarMap) blended over what the canvas holds, with its fade: over the views of the 3D map that
   * don't go through the tilt-shift (the debug views). Else the canvas is cleared, not read.
   * target: instead of the canvas, of its size (ZoomBlur.target). Not with over.
   */
  public draw(mode: ScreenMode, over: boolean = false, target: RenderTexture | null = null): void {
    const m = this.material;
    m.setConstant('MODE', mode);
    // The far map binds a view of the gBuffer (FarMap.prepareComposite) and every mode draws with all the bindings. The
    // 3D map alone doesn't prepare the far map again, and a resize makes a new gBuffer: the stale view would be a
    // destroyed texture in every submit. The modes with the far map prepare it in the frame they draw.
    if (mode === ScreenMode.Map3D) m.setTexture('gBufferTexture', this.noGBuffer);
    if (over) m.setAlphaBlending();
    else m.setDefaultBlending();
    m.setVector2('resolution', this.resolution.setValues(this.renderer.canvas.width, this.renderer.canvas.height));
    this.renderer.blit(null, target, m, !over);
  }

  public destruct(): void {
    this.material.destruct();
  }
}
