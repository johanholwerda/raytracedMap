import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import type Texture from 'webGPU-framework/renderer/texture/Texture';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import type ParamGroup from 'webGPU-framework/utils/params/ParamGroup';
import type ParamBool from 'webGPU-framework/utils/params/ParamBool';
import type ParamFloat from 'webGPU-framework/utils/params/ParamFloat';
import hash from 'webGPU-framework/shaders/hash.wgsl?raw';
import type { Vec3 } from '../../farMap/farMapCoords';
import type { EarthView } from '../../camera/MapCameraRig';
import zoomBlurShader from './zoomBlur.wgsl?raw';

// the blur is drawn from this length in pixels on, at the farthest corner of the screen
const MIN_PIXELS = 0.5;
// in NDC: how far from the center of the screen the center of the blur may go, see update
const MAX_CENTER = 2;
// the points per side of the grid over the screen whose motion the zoom is fitted to, and how far out it reaches (NDC)
const GRID = 7;
const GRID_EXTENT = 0.9;
// 1 / the golden ratio: the step of the noise offset per frame
const GOLDEN = 0.6180339887498949;

/**
 * Motion blur of the zoom: the image blurred along the lines from the point it grows from, as much as it grows, both
 * of the motion of the surface of the earth on the screen. A grid of points of the screen is cast onto the surface (a
 * sphere: the globe, or in the 3D map the sphere through the pivot, about its flat ground there) and projected with the
 * camera of the last frame; the zoom about a center that moves them most like that (least squares) is the zoom of the
 * frame. Not the camera distance and the pivot: a flight also moves along the earth and turns the view, the center of
 * the screen is not where it goes. Over a shutter time the zoom magnifies the image by exp(rate * shutter), rate the ln
 * of the magnification per second.
 *
 * The last pass of the frame, after the 3D map and the far map over it. update decides before the frame is drawn
 * whether it is blurred: then the screen composite draws into target instead of onto the canvas, and draw blurs it onto
 * the canvas (no copy of the canvas). 12 samples per pixel (see SAMPLES in zoomBlur.wgsl), offset per pixel by blue noise.
 */
export default class ZoomBlur {
  private material: VertexFragmentShader;
  // the frame to be blurred, of the size of the canvas
  private source: RenderTexture;
  private center = new Vector2(0.5, 0.5);
  // the camera of the last update, null before the first
  private last: EarthView | null = null;
  // ln of the magnification over the shutter time, see update
  private scale = 0;
  private noiseOffset = 0;
  // update: this frame is blurred, the screen composite draws into target
  private pending = false;

  // whether the last draw() blurred the canvas: the frame after needs to draw it sharp again
  public applied = false;

  public enabled!: ParamBool;
  // in seconds: how long a frame is exposed, the blur is the zoom of that time
  private shutter!: ParamFloat;
  // the most magnification over the shutter time, as ln: caps the blur of a fast flight
  private maxScale!: ParamFloat;

  constructor(private renderer: Renderer, blueNoise: Texture) {
    this.source = new RenderTexture(renderer, 1, 1, { formats: [renderer.options.format], depth: false, toScreen: false });
    this.material = new VertexFragmentShader(renderer, 'zoomBlur', zoomBlurShader, { includes: [hash] });
    this.material.depthWriteEnabled = false;
    this.material.depthCompare = 'always';
    this.material.setTexture('blueNoise', blueNoise);
    this.material.setSampler('textureSampler', renderer.device.createSampler({
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
      magFilter: 'linear',
      minFilter: 'linear',
    }));
  }

  public init(paramGroup: ParamGroup): void {
    const pg = paramGroup.addGroup('Zoom blur');
    this.enabled = pg.addParamBool('enabled', true);
    this.shutter = pg.addParamFloat('shutter', 0.03, 0, .1);
    this.maxScale = pg.addParamFloat('maxScale', 0.2, 0, 1);
  }

  /**
   * Once per frame, after the camera moved and before the frame is drawn: the camera in the frame of the earth,
   * MapCameraRig.earthView. Decides whether the frame is blurred, see target.
   * @param weight times the shutter time: the blur is of the globe view only, it fades in with the far map (0 to 1).
   * The 3D map alone (0) is never blurred.
   */
  public update(view: EarthView, dt: number, weight: number): void {
    this.updateScale(view, dt, weight);
    const { width, height } = this.renderer.canvas;
    // the farthest pixel from the center moves by about its distance times the scale
    const cx = Math.max(Math.abs(this.center.x), Math.abs(1 - this.center.x)) * width;
    const cy = Math.max(Math.abs(this.center.y), Math.abs(1 - this.center.y)) * height;
    this.pending = Math.abs(this.scale) * Math.hypot(cx, cy) >= MIN_PIXELS;
  }

  /**
   * Where the screen composite draws this frame instead of onto the canvas, null when the frame isn't blurred (see
   * update). The frame drawn into it goes onto the canvas through draw.
   */
  public get target(): RenderTexture | null {
    if (!this.pending) return null;
    const { width, height } = this.renderer.canvas;
    this.source.setSize(width, height);
    return this.source;
  }

  private updateScale(view: EarthView, dt: number, weight: number): void {
    const last = this.last;
    this.last = view;
    const fit = last && this.enabled.value && weight > 0 ? ZoomBlur.fitZoom(view, last) : null;
    // the magnification since the last frame is 1 / (1 - a), see fitZoom; the shader's scale is the ln of the one from
    // the image now back to the last (zooming in < 0)
    if (!fit || fit.a >= 1) {
      this.scale = 0;
      return;
    }
    const max = this.maxScale.value;
    this.scale = Math.min(Math.max(Math.log(1 - fit.a) / dt * this.shutter.value * weight, -max), max);
    // Far off the screen (the surface moves across the view more than it grows) the blur would be lines across it:
    // the center stays within MAX_CENTER. Its scale is small there.
    let x = fit.x, y = fit.y;
    const length = Math.hypot(x, y);
    if (length > MAX_CENTER) {
      x *= MAX_CENTER / length;
      y *= MAX_CENTER / length;
    }
    this.center.setValues(x * 0.5 + 0.5, 0.5 - y * 0.5);
  }

  /**
   * The zoom that moves the surface on the screen from the last frame to now most like the camera does: points of a
   * grid of the screen, cast onto the surface and projected with the last camera, moved by f = p - pLast.
   *
   * A camera moving straight moves a point of depth z by (p - c) / z, c the point it moves toward: the near ground of
   * a tilted view moves more than the far. So the fit is f = w * a * (p - c), w the 1 / z of the point over the mean of
   * them (least squares, in screen units of the same size along x and y): c then is the point that stands still, not
   * one pulled toward the near ground. a is 1 - 1 / the magnification about c, at the depth of the mean of 1 / z.
   * Returns a and c (NDC), null where too few points hit the surface.
   */
  private static fitZoom(now: EarthView, last: EarthView): { a: number; x: number; y: number } | null {
    const points: { X: number; Y: number; dx: number; dy: number; w: number }[] = [];
    let wSum = 0;
    for (let j = 0; j < GRID; j++) {
      for (let i = 0; i < GRID; i++) {
        const x = GRID_EXTENT * (2 * i / (GRID - 1) - 1), y = GRID_EXTENT * (2 * j / (GRID - 1) - 1);
        const hit = ZoomBlur.castOnSurface(now, x, y);
        const before = hit && ZoomBlur.project(last, hit.p);
        if (!before) continue;
        // x in units of y
        const X = x * now.aspect, Y = y;
        points.push({ X, Y, dx: X - before[0] * now.aspect, dy: Y - before[1], w: 1 / hit.z });
        wSum += 1 / hit.z;
      }
    }
    if (points.length < 3) return null;
    // with u = w p: f = a u + b w, b = -a c. The sums of the normal equations
    const wMean = wSum / points.length;
    let uu = 0, uf = 0, ww = 0, wux = 0, wuy = 0, wfx = 0, wfy = 0;
    for (const q of points) {
      const w = q.w / wMean, ux = w * q.X, uy = w * q.Y;
      uu += ux * ux + uy * uy;
      uf += ux * q.dx + uy * q.dy;
      ww += w * w;
      wux += w * ux; wuy += w * uy;
      wfx += w * q.dx; wfy += w * q.dy;
    }
    const det = uu - (wux * wux + wuy * wuy) / ww;
    if (!(det > 0)) return null;
    const a = (uf - (wux * wfx + wuy * wfy) / ww) / det;
    const bx = (wfx - a * wux) / ww, by = (wfy - a * wuy) / ww;
    if (a === 0) return { a, x: 0, y: 0 };
    return { a, x: -bx / a / now.aspect, y: -by / a };
  }

  /**
   * Where the ray of the screen point (NDC) hits the surface of the view (a sphere about the center of the earth) and
   * its depth along the view, null where it misses.
   */
  private static castOnSurface(view: EarthView, x: number, y: number): { p: Vec3; z: number } | null {
    const sx = x * view.tanHalf * view.aspect, sy = y * view.tanHalf;
    // 1 along the view: t is the depth
    const d = [0, 1, 2].map((i) => -view.back[i] + view.right[i] * sx + view.up[i] * sy);
    const e = view.eye;
    const dd = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    const ed = e[0] * d[0] + e[1] * d[1] + e[2] * d[2];
    const c = e[0] * e[0] + e[1] * e[1] + e[2] * e[2] - view.surface * view.surface;
    const disc = ed * ed - dd * c;
    if (disc < 0) return null;
    const t = (-ed - Math.sqrt(disc)) / dd;
    if (t <= 0) return null;
    return { p: [e[0] + d[0] * t, e[1] + d[1] * t, e[2] + d[2] * t], z: t };
  }

  /** The point of the earth on the screen of the view (NDC), null behind the camera. */
  private static project(view: EarthView, p: Vec3): [number, number] | null {
    const q = [p[0] - view.eye[0], p[1] - view.eye[1], p[2] - view.eye[2]];
    const dot = (v: Vec3) => q[0] * v[0] + q[1] * v[1] + q[2] * v[2];
    const z = -dot(view.back);
    if (z <= 0) return null;
    return [dot(view.right) / (z * view.tanHalf * view.aspect), dot(view.up) / (z * view.tanHalf)];
  }

  /**
   * Blurs the frame drawn into target onto the canvas. drawn: the frame went into target (it isn't when nothing was
   * drawn, or the debug views drew onto the canvas themselves); else the canvas stays as it is, sharp.
   */
  public draw(drawn: boolean): void {
    this.applied = this.pending && drawn;
    if (!this.applied) return;
    this.noiseOffset = (this.noiseOffset + GOLDEN) % 1;
    const material = this.material;
    material.setVector2('center', this.center);
    material.setFloat('scale', this.scale);
    material.setFloat('noiseOffset', this.noiseOffset);
    this.renderer.blit(this.source, null, material);
  }

  public destruct(): void {
    this.source.destruct();
    this.material.destruct();
  }
}
