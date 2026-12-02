import Renderer from 'webGPU-framework/renderer/render/Renderer';
import MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import { clamp, lerp } from 'webGPU-framework/renderer/utils/MathUtils';

const KEYS = {
  forward: ['KeyW', 'ArrowUp'],
  back: ['KeyS', 'ArrowDown'],
  left: ['KeyA', 'ArrowLeft'],
  right: ['KeyD', 'ArrowRight'],
  up: ['KeyE', 'Space'],
  down: ['KeyQ'],
  fast: ['ShiftLeft', 'ShiftRight'],
};
const ALL_KEYS = Object.values(KEYS).flat();
// see DroneController.pushOut and clearanceAround: 8 directions level, 8 each 45 degrees up and down, down and up (unit
// vectors). The near plane reaches out diagonally too: over a roof edge, under an overhang
const PUSH_DIRECTIONS: [number, number, number][] = [
  ...[0, 1, -1].flatMap((elevation) => Array.from({ length: 8 }, (_, i): [number, number, number] => {
    const a = i * Math.PI / 4, c = elevation ? Math.SQRT1_2 : 1;
    return [Math.cos(a) * c, elevation * Math.SQRT1_2, Math.sin(a) * c];
  })),
  [0, -1, 0], [0, 1, 0],
];

/**
 * The Drone button: a free camera. W/S (or up/down) moves along the view, A/D (or left/right) sideways, E / space up and
 * Q down, shift faster; a drag looks around. The speed goes with the height over the ground: slow in the streets, fast
 * high up.
 *
 * Like AirplaneController it drives the pivot camera instead of replacing it: the pivot is on the view ray, where it
 * hits the ground (at most PIVOT_MAX_M away), so the tile streaming, the shadows and the tilt-shift that work around the
 * pivot at the camera distance keep working.
 */
export default class DroneController {
  // m/s at full input: the height over the ground times speedPerHeight, at least minSpeed; shift times fastFactor
  public minSpeed = 12;
  public speedPerHeight = 1.2;
  public fastFactor = 4;
  // m: the eye stays this far above the ground, and at most maxHeight above it (the far map's band is not for this mode)
  public clearance = 20;
  // m: the eye stays this far from the buildings, see move and pushOut
  public buildingClearance = 5;
  // The building clearance is at least this many near planes (the ground one twice that): the corners of the near plane reach ~1.5 of it from the eye
  // (fov 1, a wide screen), closer they cut into the wall. The near plane is 0.01 world units, ~9 m in Amsterdam
  private readonly clearanceNear = 1.6;
  // 1 / seconds: approaching a building or the ground, the speed toward it is at most the gap left to the clearance
  // times this: it glides in (the gap shrinks with this rate), and only the part toward it brakes, so along a wall at a
  // slant it turns and slides. See brake
  public brakeRate = 4;
  // m: how far ahead the brake looks at most (at speed / brakeRate it would stop in time)
  private readonly brakeReachM = 600;
  // the brake stops this many margins away: the probes are 45 degrees apart, a wall between 2 of them is at least
  // cos 22.5 = .92 of the distance they see, so it stays outside the margin and pushOut (a jolt) rarely acts
  private readonly brakeMargin = 1.2;
  public maxHeight = 2500;
  // the look up and down, radians
  private readonly pitchMin = -1.5;
  private readonly pitchMax = 1.2;
  // m: the farthest the pivot goes along the view ray (looking up, or over the horizon), and the closest
  private readonly pivotMaxM = 1500;
  private readonly pivotMinM = 5;
  // 1 / seconds: how fast the pivot distance follows the ground hit (a grazing ray over a hill would make it pop)
  private readonly pivotRate = 4;
  // the orbit camera's pitch limits, for exit
  private readonly orbitPitchMin = -1.4;
  private readonly orbitPitchMax = -.2;

  /** The height of the ground at world x, z (world units), null where it isn't known. */
  public ground: (x: number, z: number) => number | null = () => null;
  /** The distance along the (unit) ray to the first building it hits before maxT (world units), null for none. */
  public obstacle: (origin: Vector3, direction: Vector3, maxT: number) => number | null = () => null;

  private _active = false;
  // the eye, world units
  private x = 0;
  private y = 0;
  private z = 0;
  private yaw = 0;
  private pitch = 0;
  // the bank of the plane it took over from, eased out (radians, as AirplaneController's roll)
  private roll = 0;
  // the eased velocity, world units per second
  private velocity = new Vector3();
  // clearanceAround after the last move (Infinity: all clear): a move that leaves less, and less than the margin, is undone
  private lastClear = Infinity;
  // the distance of the pivot from the eye, eased (world units)
  private pivotDistance = 1;
  private keys = new Set<string>();
  private listeners?: AbortController;

  constructor(private renderer: Renderer, private camera: MapCamera) {
  }

  public get active(): boolean {
    return this._active;
  }

  /** The heading, radians: 0 looks north, positive turns left. */
  public get heading(): number {
    return this.yaw;
  }

  public set heading(yaw: number) {
    this.yaw = yaw;
  }

  /** The bank still being eased out (radians), see enter. */
  public get bank(): number {
    return this.roll;
  }

  /** The look down of the camera, radians (negative down). */
  public get viewPitch(): number {
    return this.pitch;
  }

  /** Starts from the view on the screen (the orbit camera's, or the plane's), the eye where it is. */
  public enter(roll: number = 0): void {
    if (this._active) return;
    this._active = true;
    const eye = this.camera.worldPosition;
    // toward the eye from the pivot: (sin yaw cos pitch, -sin pitch, cos yaw cos pitch)
    const back = this.camera.worldForward;
    this.x = eye.x;
    this.y = eye.y;
    this.z = eye.z;
    this.pitch = clamp(-Math.asin(clamp(back.y, -1, 1)), this.pitchMin, this.pitchMax);
    this.yaw = Math.atan2(back.x, back.z);
    this.pivotDistance = this.camera.distance;
    this.roll = roll;
    this.velocity.setValues(0, 0, 0);
    // unknown at the start: the first move is never undone (else none could get away from a wall it starts close to)
    this.lastClear = 0;

    this.listeners = new AbortController();
    const signal = this.listeners.signal;
    window.addEventListener('keydown', (e) => {
      if (!ALL_KEYS.includes(e.code) || e.ctrlKey || e.metaKey || e.altKey || this.isTyping(e)) return;
      this.keys.add(e.code);
      // no page scrolling with the arrows and space
      e.preventDefault();
    }, { signal });
    window.addEventListener('keyup', (e) => this.keys.delete(e.code), { signal });
    window.addEventListener('blur', () => this.keys.clear(), { signal });
  }

  /**
   * Back to orbiting, the eye where it is: the orbit pitch is the view's within the orbit limits (looking up it turns
   * down to them), the pivot where that view ray hits the ground.
   */
  public exit(metersToNorm: number): void {
    if (!this._active) return;
    this._active = false;
    this.listeners?.abort();
    this.listeners = undefined;
    this.keys.clear();
    const pitch = clamp(this.pitch, this.orbitPitchMin, this.orbitPitchMax);
    // up to the orbit's farthest: the pivot on the ground, else followGround eases it (and the eye) down
    const d = clamp(this.groundHit(pitch, this.pivotMinM * metersToNorm, 2), .1, 2);
    const [px, py, pz] = this.pivotAt(pitch, d);
    const yaw = Math.atan2(Math.sin(this.yaw), Math.cos(this.yaw));
    this.camera.pivot.setPositionValues(px, py, pz);
    this.camera.rotationController.resetSpeed();
    this.camera.rotationController.eulerXY = new Vector2(pitch, yaw);
    this.camera.pivot.euler = new Vector3(pitch, yaw, this.roll);
    this.camera.distance = d;
  }

  /** The projection was recentered on the origin: the eye moves with the pivot. */
  public recenter(): void {
    const pivot = this.camera.pivot.position;
    this.x -= pivot.x;
    this.z -= pivot.z;
  }

  /** Instead of camera.update() while active. stick: the touch joystick, x right (sideways), y up (forward). */
  public update(metersToNorm: number, stick?: { x: number; y: number }): void {
    const dt = Math.min(this.renderer.time.dt, .1);
    this.dragLook();

    const input = (keys: string[]) => keys.some(k => this.keys.has(k)) ? 1 : 0;
    const forward = clamp(input(KEYS.forward) - input(KEYS.back) + (stick?.y ?? 0), -1, 1);
    const side = clamp(input(KEYS.right) - input(KEYS.left) + (stick?.x ?? 0), -1, 1);
    const vertical = input(KEYS.up) - input(KEYS.down);

    const groundHere = this.ground(this.x, this.z);
    const heightM = groundHere === null ? this.maxHeight * .2 : (this.y - groundHere) / metersToNorm;
    const speed = Math.max(this.minSpeed, heightM * this.speedPerHeight) * (input(KEYS.fast) ? this.fastFactor : 1) * metersToNorm;
    // along the view (looking down W goes down), sideways level, up and down straight
    const cp = Math.cos(this.pitch), sp = Math.sin(this.pitch), sy = Math.sin(this.yaw), cy = Math.cos(this.yaw);
    const target = new Vector3(
      (-sy * cp * forward + cy * side) * speed,
      (sp * forward + vertical) * speed,
      (-cy * cp * forward - sy * side) * speed,
    );
    // eased: a tap nudges, letting go glides to a stop
    const ease = Math.min(dt * 6, 1);
    this.velocity.setValues(lerp(this.velocity.x, target.x, ease), lerp(this.velocity.y, target.y, ease), lerp(this.velocity.z, target.z, ease));
    const previous = [this.x, this.y, this.z];
    const nearMargin = this.clearanceNear * this.camera.projection.near;
    const margin = Math.max(this.buildingClearance * metersToNorm, nearMargin);
    // over the terrain twice the near planes of the buildings' margin: low over the ground it went too close
    const groundMargin = Math.max(this.clearance * metersToNorm, 2 * nearMargin);
    this.brake(margin * this.brakeMargin, groundMargin, metersToNorm);
    this.move(this.velocity.x * dt, this.velocity.y * dt, this.velocity.z * dt, margin);
    const ground = this.ground(this.x, this.z);
    if (ground !== null) {
      // the ground pushes up (a hill ahead), the max height down: also into a building above, rarely
      this.y = clamp(this.y, ground + groundMargin, ground + this.maxHeight * metersToNorm);
    }
    this.pushOut(margin);
    // Where pushOut couldn't make room (a gap or a courtyard narrower than twice the margin: it ends up halfway, the
    // near plane cuts into the walls on both sides), the move doesn't happen: the camera stops at its entrance
    const clear = this.clearanceAround(margin);
    if (clear < margin * .98 && clear < this.lastClear) {
      this.x = previous[0];
      this.y = previous[1];
      this.z = previous[2];
      this.velocity.setValues(0, 0, 0);
    } else {
      this.lastClear = clear;
    }

    // the pivot on the view ray, where it hits the ground
    const hit = this.groundHit(this.pitch, this.pivotMinM * metersToNorm, this.pivotMaxM * metersToNorm);
    this.pivotDistance += (hit - this.pivotDistance) * (1 - Math.exp(-this.pivotRate * dt));
    const d = this.pivotDistance;
    const [px, py, pz] = this.pivotAt(this.pitch, d);
    this.camera.pivot.setPositionValues(px, py, pz);
    this.roll = lerp(this.roll, 0, ease * .5);
    if (Math.abs(this.roll) < 1e-4) this.roll = 0;
    this.camera.pivot.euler = new Vector3(this.pitch, this.yaw, this.roll);
    this.camera.distance = d;

    this.camera.projection.aspectRatio = this.renderer.aspectRatio;
    this.camera.checkChanged();
  }

  /**
   * Moves the eye by (dx, dy, dz) (world units), not through the buildings: the whole step where the ray along it is
   * clear for it and margin more, else each axis on its own (it slides along a wall, over a roof), as far as
   * its ray is clear. Blocked axes lose their velocity. Each part of the move is along a ray tested for it, so the eye
   * never crosses a surface.
   */
  private move(dx: number, dy: number, dz: number, margin: number): void {
    const length = Math.hypot(dx, dy, dz);
    if (length < 1e-12) return;
    const eye = new Vector3(this.x, this.y, this.z);
    if (this.obstacle(eye, new Vector3(dx / length, dy / length, dz / length), length + margin) === null) {
      this.x += dx;
      this.y += dy;
      this.z += dz;
      return;
    }
    // the largest part first: up a wall the vertical, along it the horizontal
    const axes = ([[0, dx], [1, dy], [2, dz]] as [number, number][]).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
    for (const [axis, delta] of axes) {
      const step = Math.abs(delta);
      if (step < 1e-12) continue;
      const direction = new Vector3(axis === 0 ? Math.sign(delta) : 0, axis === 1 ? Math.sign(delta) : 0, axis === 2 ? Math.sign(delta) : 0);
      const hit = this.obstacle(new Vector3(this.x, this.y, this.z), direction, step + margin);
      const allowed = hit === null ? step : Math.max(Math.min(hit - margin, step), 0);
      const moved = Math.sign(delta) * allowed;
      if (axis === 0) this.x += moved;
      else if (axis === 1) this.y += moved;
      else this.z += moved;
      if (allowed < step) {
        if (axis === 0) this.velocity.x = 0;
        else if (axis === 1) this.velocity.y = 0;
        else this.velocity.z = 0;
      }
    }
  }

  /**
   * Away from the buildings closer than margin around the eye (PUSH_DIRECTIONS): move keeps the margin
   * only along the axes it moves on, a wall at a slant or a roof a step up gets closer. Back along the opposite ray, as
   * far as it is clear (half of it, between 2 walls).
   */
  private pushOut(margin: number): void {
    for (const [x, y, z] of PUSH_DIRECTIONS) {
      const eye = new Vector3(this.x, this.y, this.z);
      const hit = this.obstacle(eye, new Vector3(x, y, z), margin);
      if (hit === null) continue;
      const need = margin - hit;
      const room = this.obstacle(eye, new Vector3(-x, -y, -z), need + margin);
      const push = room === null ? need : Math.max(Math.min(need, room * .5), 0);
      this.x -= x * push;
      this.y -= y * push;
      this.z -= z * push;
    }
  }

  /**
   * Before the move: the velocity toward a building (PUSH_DIRECTIONS and along the velocity, within the distance it
   * would take to stop) at most (its distance - margin) * brakeRate, and down toward the ground the same with
   * groundMargin. The hard limits after (move, pushOut, the undo) then rarely do anything: they jolted.
   */
  private brake(margin: number, groundMargin: number, metersToNorm: number): void {
    const v = this.velocity;
    const speed = v.length();
    if (speed < 1e-12) return;
    const eye = new Vector3(this.x, this.y, this.z);
    const reach = Math.min(margin + speed / this.brakeRate, margin + this.brakeReachM * metersToNorm);
    const along: [number, number, number] = [v.x / speed, v.y / speed, v.z / speed];
    for (const [x, y, z] of [along, ...PUSH_DIRECTIONS]) {
      const toward = v.x * x + v.y * y + v.z * z;
      if (toward <= 0) continue;
      const hit = this.obstacle(eye, new Vector3(x, y, z), reach);
      if (hit === null) continue;
      const allowed = Math.max(hit - margin, 0) * this.brakeRate;
      if (toward > allowed) v.setValues(v.x - x * (toward - allowed), v.y - y * (toward - allowed), v.z - z * (toward - allowed));
    }
    const ground = this.ground(this.x, this.z);
    if (ground !== null && v.y < 0) v.y = Math.max(v.y, -Math.max(this.y - ground - groundMargin, 0) * this.brakeRate);
  }

  /** The distance to the closest building around the eye (PUSH_DIRECTIONS), up to margin: Infinity for none. */
  private clearanceAround(margin: number): number {
    const eye = new Vector3(this.x, this.y, this.z);
    let clear = Infinity;
    for (const [x, y, z] of PUSH_DIRECTIONS) {
      const hit = this.obstacle(eye, new Vector3(x, y, z), Math.min(clear, margin));
      if (hit !== null) clear = Math.min(clear, hit);
    }
    return clear;
  }

  /** The pivot at distance d along the view ray at pitch (with the yaw) from the eye. */
  private pivotAt(pitch: number, d: number): [number, number, number] {
    const cp = Math.cos(pitch);
    return [this.x - Math.sin(this.yaw) * cp * d, this.y + Math.sin(pitch) * d, this.z - Math.cos(this.yaw) * cp * d];
  }

  /**
   * The distance along the view ray at pitch to the ground, from min to max (world units; the max where the ray doesn't
   * go down to it): the ground under the point of the ray at the height of the last one, a few times.
   */
  private groundHit(pitch: number, min: number, max: number): number {
    const sin = Math.sin(-pitch);
    if (sin < 1e-3) return max;
    let groundY = this.ground(this.x, this.z) ?? this.y - max * sin;
    let d = max;
    for (let i = 0; i < 4; i++) {
      d = clamp((this.y - groundY) / sin, min, max);
      const [px, , pz] = this.pivotAt(pitch, d);
      groundY = this.ground(px, pz) ?? groundY;
    }
    return clamp((this.y - groundY) / sin, min, max);
  }

  /** A drag (no Ctrl needed) looks around, with the speed of the orbit camera's Ctrl + drag (see AirplaneController.dragLook). */
  private dragLook(): void {
    const mouse = this.renderer.mouseListener;
    if (!mouse.mouseDown) return;
    const v = mouse.normalizedVelocity;
    const fov = this.camera.projection.FOV;
    const fovH = Math.atan2(this.renderer.aspectRatio * .5, .5 / Math.tan(fov * .5)) * 2;
    this.yaw += -3 * v.x * fovH;
    this.pitch = clamp(this.pitch - 3 * v.y * fov, this.pitchMin, this.pitchMax);
  }

  private isTyping(e: KeyboardEvent): boolean {
    const target = e.target as HTMLElement | null;
    return !!target && (target.tagName === 'INPUT' || target.tagName === 'TEXTAREA' || target.isContentEditable);
  }
}
