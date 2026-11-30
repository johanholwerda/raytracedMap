import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import type ShaderBase from 'webGPU-framework/renderer/material/ShaderBase';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import type ParamFloat from 'webGPU-framework/utils/params/ParamFloat';
import type ParamGroup from 'webGPU-framework/utils/params/ParamGroup';
import { computeSky, SKY_BUFFER_VEC4S, SKY_HORIZON_COUNT, SKY_SH_COUNT, type SkyResult, toDisplay } from './atmosphere';

/** How the shading puts a linear color on the screen: toDisplay of skyAtmosphere.wgsl. */
export type SkyDisplay = { exposure: number; contrast: number; toneMap: boolean };

/**
 * The sky of MapWorld from a model of the atmosphere (atmosphere.ts), for the sun where SunShadows puts it: the sky
 * drawn behind the map and in the water, the light of the sky on the surfaces in the colors of the part of the sky
 * they face (warm toward a low sun, blue away from it), the color of the sun light, and the distance fog, which ends on
 * the sky at the horizon behind it (skyAtmosphere.wgsl). Worked out on the CPU whenever the sun or the params change
 * (update): skyBuffer, which the shading materials bind (bind), and their uniforms sunLight and skySH0 to skySH8 (the
 * light of the sky: uniforms, not the buffer, which cost 0.09 ms at 4K on an RTX 3080 read per pixel). The horizon goes
 * into skyBuffer as it goes on the screen (the display of update): the fog of every pixel ends on it, a tone map less per
 * pixel.
 */
export default class MapSky {
  // see skyAtmosphere.wgsl
  public readonly buffer: GPUBuffer;
  // the radiance of the sun at the ground, linear: the uniform sunLight
  public readonly sunLight = new Vector3(1, 1, 1);
  // goes up every time the light of the sun and the sky is worked out again: for what bakes it (FarMap)
  public version = 0;
  private haze!: ParamFloat;
  private skyBrightness!: ParamFloat;
  private materials: ShaderBase[] = [];
  // the sun the sky is of, null: to be worked out
  private sunDirection: Vector3 | null = null;
  private sky: SkyResult | null = null;
  private display: SkyDisplay = { exposure: NaN, contrast: NaN, toneMap: true };
  // the uniforms skySH0 to skySH8
  private readonly sh: Vector3[] = Array.from({ length: SKY_SH_COUNT }, () => new Vector3(0, 0, 0));

  constructor(private renderer: Renderer) {
    this.buffer = renderer.createBuffer(SKY_BUFFER_VEC4S * 16, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'skyBuffer');
  }

  /** The material reads the sky: it declares skyBuffer (see skyAtmosphere.wgsl), and the uniforms sunLight and skySH0 to 8. */
  public bind(material: ShaderBase): void {
    material.setBuffer('skyBuffer', this.buffer);
    if (!this.materials.includes(material)) this.materials.push(material);
    this.setUniforms(material);
  }

  /** The Sky params into the group (the time of day sets them too, see setHaze and setSkyBrightness). */
  public initParams(group: ParamGroup, onChange: () => void): void {
    const params = { callback: () => {
      this.sunDirection = null;
      onChange();
    } };
    // the density of the haze (Mie): 1 a clear day, more whitens the sky toward the horizon and around the sun, and
    // reddens the low sun
    this.haze = group.addParamFloat('haze', 2, 0, 10, params);
    // scales the light of the sky (in the sky, in the water and on the surfaces), not of the sun. The model scatters the
    // light once, which gives a dark navy sky and black shadows next to the sun; 15 brings the sky and its light to the
    // pastel sky and soft shadows of the map (the sky light about as strong as the sun's on the ground)
    this.skyBrightness = group.addParamFloat('skyBrightness', 15, 0, 30, params);
  }

  /** The haze param (the GUI follows). */
  public setHaze(value: number): void {
    this.haze.setValue(value);
  }

  /** The skyBrightness param (the GUI follows). */
  public setSkyBrightness(value: number): void {
    this.skyBrightness.setValue(value);
  }

  /**
   * The sky for the sun in the unit direction l (toward it), when it moved or a param changed since the last time, and
   * the horizon on the screen when the display (the exposure, contrast and tone map params) changed.
   * @returns whether it changed: the frame draws again
   */
  public update(l: Vector3, display: SkyDisplay): boolean {
    const last = this.sunDirection;
    const sunChanged = !last || last.x !== l.x || last.y !== l.y || last.z !== l.z;
    const d = this.display;
    const displayChanged = d.exposure !== display.exposure || d.contrast !== display.contrast || d.toneMap !== display.toneMap;
    if (!sunChanged && !displayChanged && this.sky) return false;
    this.display = { ...display };
    if (sunChanged || !this.sky) {
      this.sunDirection = l.clone();
      this.sky = computeSky(l.x, l.y, l.z, { haze: this.haze.value, sunIntensity: 1, skyBrightness: this.skyBrightness.value });
      const s = this.sky;
      this.version++;
      this.sunLight.setValues(s.sunLight[0], s.sunLight[1], s.sunLight[2]);
      this.sh.forEach((v, k) => v.setValues(s.sh[k * 3], s.sh[k * 3 + 1], s.sh[k * 3 + 2]));
      for (const m of this.materials) this.setUniforms(m);
    }
    // the horizon as it goes on the screen, in the first vec4s
    const { buffer, horizon } = this.sky;
    const out = [0, 0, 0];
    for (let k = 0; k < SKY_HORIZON_COUNT; k++) {
      toDisplay(horizon[k * 3], horizon[k * 3 + 1], horizon[k * 3 + 2], display.exposure, display.contrast, display.toneMap, out);
      buffer.set(out, k * 4);
    }
    this.renderer.writeBuffer(this.buffer, buffer);
    return true;
  }

  private setUniforms(m: ShaderBase): void {
    if (m.hasUniform('sunLight')) m.setVector3('sunLight', this.sunLight);
    if (m.hasUniform('skySH0')) this.sh.forEach((v, k) => m.setVector3('skySH' + k, v));
  }

  public destruct(): void {
    this.buffer.destroy();
  }
}
