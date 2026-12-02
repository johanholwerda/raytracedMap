import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import MapCamera from 'webGPU-framework/utils/camera/MapCamera';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import { clamp } from 'webGPU-framework/renderer/utils/MathUtils';
import type MapProjection from '../map/MapProjection';
import type TerrainHeightField from '../map/TerrainHeightField';
import type { ShadowMapAhead } from '../rendering/sun/ShadowMap';
import type { UrlCamera } from '../MapUrlSync';
import AirplaneController from './AirplaneController';
import OrbitKeyRotation from './OrbitKeyRotation';
import DroneController from './DroneController';
import { blockedByBuildings, CLEARANCE_NEAR_PLANES, roofTop, type ObstacleDistance } from './buildingClearance';
import {
  FAR_BAND_END, FAR_BAND_START, farBand, farDistanceMax, farTilt, GlobeFrame, globeCentering, globeRadius, latLngToUnit, PITCH_DOWN, unitToLatLng, type Vec3,
} from '../farMap/farMapCoords';

// 1 / seconds: how fast the orbit pivot eases to the ground under it, and how close (m) it snaps onto it, see followGround
const PIVOT_GROUND_RATE = 6;
const PIVOT_GROUND_SNAP_M = .01;
// the orbit camera: the pitch (eulerX, radians, always a bit down) and the distance to the pivot (world units)
const CAMERA_PITCH_MIN = -1.4;
const CAMERA_PITCH_MAX = -.2;
const CAMERA_DISTANCE_MIN = .1;
// from FAR_BAND_START on the far map takes over (see farMapCoords.ts), out to farDistanceMax. A URL is clamped to this
const CAMERA_DISTANCE_MAX = 1e5;
// the change of the distance per step of the scroll wheel: in the 3D map, and past the band (the far map spans a
// million times the distance of the band)
const ZOOM_STEP = 1.05;
const FAR_ZOOM_STEP = 1.15;
// past the band the zoom eases with a spring (1 / seconds, see PivotCamera.zoomSpring): its bigger steps would jolt
const FAR_ZOOM_SPRING = 9;
// what it starts with: the pitch and the distance (the yaw is 0), and its lens. Also where a flight lands (flyTo)
export const CAMERA_PITCH_START = -.7;
export const CAMERA_DISTANCE_START = 1;
// A flight (flyTo): its seconds at least and at most, and per doubling of the distance up and down; the distance at its
// top in world units per world unit of the way, and at least so high that the way is flown on the globe: the middle of
// the climb (in log) past 1.5 times the band's end. A way shorter than FLIGHT_GLOBE_MIN (world units) from the 3D map
// stays in it
const FLIGHT_SECONDS_MIN = 2.25;
const FLIGHT_SECONDS_MAX = 9;
const FLIGHT_SECONDS_PER_DOUBLING = .525;
const FLIGHT_PEAK_PER_UNIT = .8;
const FLIGHT_GLOBE_MIN = 2;
// The turn of the view from the pitch of the 3D map to the tilt of the globe (bandPitch) goes on past the band's end to
// this distance: twice the band in log. Over the band alone it took a third of a second on a flight (up to 120 degrees
// a second)
const BAND_TURN_END = 4.5;
// Coming down from a flight the view turns from the globe's (straight down) to the pitch it lands with in one go, from
// this distance to the band's start (see flightArrivalPitch). Before, the tilt of the globe came back first (down to
// the band's end) and the band's turn then went on from there: 2 turns, nearly at rest between them
const ARRIVAL_TURN_START = 9;
export const CAMERA_FOV = 1;
export const CAMERA_NEAR = .01;
// The orbit camera stays this far (m) above the ground under it and around it, see keepAboveGround. At least
// CAMERA_GROUND_CLEARANCE_NEAR near planes (world units): the corners of the near plane reach ~1.3 of it from the eye.
const CAMERA_GROUND_CLEARANCE_M = 25;
const CAMERA_GROUND_CLEARANCE_NEAR = 2;
// What a drag grabs is found by marching the ray over the ground in steps of this part of the distance, at least
// PICK_GROUND_MIN_STEP_M (m), see groundDistance
const PICK_GROUND_STEP = .01;
const PICK_GROUND_MIN_STEP_M = 1;
// the most keepClearOfBuildings zooms out to (world units), well below the far map's band
const BUILDING_ZOOM_OUT_MAX = 1;

export type CameraView = { pitch: number; yaw: number; distance: number };

/** What moves the camera: the orbit camera, the plane (the Fly button) or the free camera (the Drone button). */
export type CameraMode = 'orbit' | 'fly' | 'drone';

/**
 * The camera in a frame fixed to the earth, see MapCameraRig.earthView: the eye and the axes of the view (back is
 * along the view, toward the eye), the tan of half the vertical fov, the aspect ratio and the radius of the ground.
 */
export type EarthView = { eye: Vec3; back: Vec3; right: Vec3; up: Vec3; tanHalf: number; aspect: number; surface: number };

/**
 * The pitch, the yaw and the distance the orbit camera starts with: the ones of the URL where it has them. Without a
 * camera: the tiles of the first view are asked for before the GPU is there, see MapManager.startTiles.
 */
export function startCameraView(urlCamera: UrlCamera | null, metersToNorm: number): CameraView {
  const toRad = Math.PI / 180;
  const pitch = urlCamera && Number.isFinite(urlCamera.pitch) ? clamp(urlCamera.pitch * toRad, CAMERA_PITCH_MIN, CAMERA_PITCH_MAX) : CAMERA_PITCH_START;
  const yaw = urlCamera && Number.isFinite(urlCamera.yaw) ? urlCamera.yaw * toRad : 0;
  const distance = urlCamera && Number.isFinite(urlCamera.dist)
    ? clamp(urlCamera.dist * metersToNorm, CAMERA_DISTANCE_MIN, CAMERA_DISTANCE_MAX) : CAMERA_DISTANCE_START;
  return { pitch, yaw, distance };
}

/**
 * The camera of the map and what moves it: the orbit camera (MapCamera) that rides the ground, the airplane mode
 * (the Fly button: flies with WASD / the arrows), the free camera (the Drone button: moves with the keys, looks with a
 * drag) and the keys / touch joystick that rotate the orbit camera.
 */
export default class MapCameraRig {
  public readonly camera: MapCamera;
  // the airplane button: flies the camera with WASD / the arrows instead of orbiting
  public readonly airplane: AirplaneController;
  // the Drone button: moves the eye with the keys / the joystick, a drag looks around
  public readonly drone: DroneController;
  // not flying: WASD / the arrows and the touch joystick rotate the orbit camera
  private orbitKeys: OrbitKeyRotation;
  /**
   * Where the camera distance is in the band of the far map (farBand): 0 below it, 1 past it. In the band the camera
   * turns to look straight down and can't be rotated, see constrainView.
   */
  public band = 0;
  /**
   * Whether the cameras keep out of the buildings: the orbit camera tilts steeper (keepClearOfBuildings), the plane
   * climbs over them (AirplaneController.obstacleTop), the drone always. Off in a bench or a video: their views stay
   * as they were.
   */
  public set buildingCollision(on: boolean) {
    this.collide = on;
    this.airplane.avoidBuildings = on;
  }

  private collide = true;
  // the buildings along a ray, see ObstacleDistance
  private readonly obstacle: ObstacleDistance;
  // keepClearOfBuildings of the last frame: its input (pivot, pitch, yaw, distance) and the pitch it gave
  private clearKey = '';
  private clearPitch = 0;
  // the pitch and yaw of the user while the band locks them, see update
  private lockedEuler: Vector2 | null = null;
  /**
   * The pivot on the globe of the far map (see farMapCoords.ts). Below the band end it follows the pivot of the 3D map,
   * past it it leads: a drag turns the globe (globePan), the world position of the pivot follows.
   */
  public readonly globe = new GlobeFrame();
  // past the band: the globe pans, the camera tilts and turns again (see updateFarMode)
  private far = false;
  // what the drag of the globe grabbed (a unit vector of the earth), null: nothing yet
  private grabbed: Vec3 | null = null;
  private readonly globePan = (screen: Vector2, start: boolean) => this.panGlobe(screen, start);
  // a flight to a place, see flyTo
  private flight: Flight | null = null;
  // the zoom of the globe view toward the cursor: what was under it at the wheel step (a unit vector of the earth) and
  // where the cursor was (NDC), kept there while the zoom eases (see keepZoomAnchor)
  private zoomAnchor: { unit: Vec3; screen: Vector2 } | null = null;

  /**
   * @param flatGround whether the elevation is off: the ground is flat at 0, the height field empty
   * @param buildingDistance the distance along the (unit) ray to the first building or tree it hits (before maxT; trees
   * false: only the buildings), null for none
   */
  constructor(private renderer: Renderer, private projection: MapProjection, private heightField: TerrainHeightField,
    private flatGround: () => boolean, private buildingDistance: (origin: Vector3, direction: Vector3, maxT?: number, trees?: boolean) => number | null) {
    this.camera = new MapCamera(renderer, {
      fov: CAMERA_FOV,
      nearPlane: CAMERA_NEAR,
      farPlane: 10,
      zPosition: CAMERA_DISTANCE_START,
    });
    this.camera.rotationController.eulerXY = new Vector2(CAMERA_PITCH_START, 0);
    // always look a bit down, never from under the map
    this.camera.rotationController.rotationLimitX = new Vector2(CAMERA_PITCH_MIN, CAMERA_PITCH_MAX);
    this.camera.setDistanceLimit(CAMERA_DISTANCE_MIN, farDistanceMax(projection));
    this.camera.constrainView = () => this.constrainView();
    // a drag keeps the building or the ground it grabs under the cursor. In the band the plane at the pivot: the far map
    this.camera.pickPoint = (origin, direction) => this.band > 0 ? null : this.pickPoint(origin, direction);
    // Geometry is projected relative to the bounds center (world origin).
    this.camera.pivot.position = new Vector3(0, 0, 0);
    this.airplane = new AirplaneController(renderer, this.camera);
    this.airplane.ground = (x, z) => this.heightField.heightAt(x, z);
    this.drone = new DroneController(renderer, this.camera);
    this.drone.ground = (x, z) => this.heightField.heightAt(x, z) ?? (this.flatGround() ? 0 : null);
    this.obstacle = (origin, direction, maxT) => this.buildingDistance(origin, direction, maxT, false);
    this.drone.obstacle = this.obstacle;
    this.airplane.obstacleTop = (x, y, z) => roofTop(this.obstacle, x, y, z, this.projection.metersToNorm);
    this.orbitKeys = new OrbitKeyRotation(renderer, this.camera);
    // the wheel: ends a flight, and in the globe view zooms toward what is under the cursor
    renderer.mouseListener.addWheelEvent(() => {
      this.flight = null;
      if (!this.far) return;
      const screen = renderer.mouseListener.screenPosition.clone();
      const unit = this.globeHit(screen);
      this.zoomAnchor = unit ? { unit, screen } : null;
    });
  }

  /** Whether a flight (flyTo) is under way. */
  public get flying(): boolean {
    return this.flight !== null;
  }

  /**
   * The camera in a frame fixed to the earth (world units from its center, in the axes of latLngToUnit): it stays put
   * when the globe turns under the pivot (a pan of the globe, a flight) or the projection recenters, as the world
   * position doesn't. In the 3D map the frame of the globe follows the pivot (syncGlobe), its flat ground is taken as
   * the sphere's tangent plane there, at the pivot's height.
   */
  public get earthView(): EarthView {
    const camera = this.camera, g = this.globe, r = globeRadius(this.projection);
    // from the frame of the pivot (x east, y up, z south) into the earth's
    const toEarth = (x: number, y: number, z: number): Vec3 => [0, 1, 2].map((i) => x * g.east[i] + y * g.up[i] - z * g.north[i]) as Vec3;
    const back = camera.worldForward, right = camera.worldRight, up = camera.worldUp, d = camera.distance;
    const ground = camera.pivot.position.y;
    return {
      // the pivot is at up * (r + its height)
      eye: toEarth(back.x * d, back.y * d + ground + r, back.z * d),
      back: toEarth(back.x, back.y, back.z),
      right: toEarth(right.x, right.y, right.z),
      up: toEarth(up.x, up.y, up.z),
      tanHalf: Math.tan(camera.projection.FOV * .5),
      aspect: camera.projection.aspectRatio,
      surface: r + ground,
    };
  }

  /** Where the flight under way goes, null without one. */
  public get destination(): { lat: number; lng: number } | null {
    return this.flight ? { lat: this.flight.lat, lng: this.flight.lng } : null;
  }

  /**
   * The place a flight from the 3D map leaves, while it climbs (up to its top), null else: the far map the 3D map fades
   * into on the way up, see FarMap.update.
   */
  public get leaving(): { lat: number; lng: number } | null {
    const f = this.flight;
    return f && f.origin && f.t < f.top ? f.origin : null;
  }

  /** Whether the flight under way has its top still to come (its onTop, which can change the light), see FarFlight.relightAtTop. */
  public get relightPending(): boolean {
    return this.flight?.onTop !== undefined;
  }

  /**
   * Flies the camera to lat / lng, landing on the view (the pitch and the yaw of the 3D map there, the distance): up,
   * over the globe and down, the way flown while high, in log of the distance (flyTo of a slippy map). From the 3D map
   * it first goes up out of it, down again the map centers on the place (FarMapLayer.updateBand). A short way from
   * the 3D map stays in it. Ends at the place, or when the user turns the wheel or presses on the map.
   * onTop: called at the top of the flight, on the globe, where a change of the light doesn't show on the 3D map (at
   * once for a way that stays in the 3D map; not when the flight ends before its top)
   * onArrive: called when the flight lands on the place (not when the user ends it, or another flight replaces it)
   */
  public flyTo(lat: number, lng: number, view: CameraView, onTop?: () => void, onArrive?: () => void): void {
    this.setMode('orbit');
    const rotation = this.camera.rotationController;
    const from = latLngToUnit(this.globe.lat, this.globe.lng), to = latLngToUnit(lat, lng);
    const r = globeRadius(this.projection);
    const way = Math.acos(Math.max(-1, Math.min(1, from[0] * to[0] + from[1] * to[1] + from[2] * to[2]))) * r;
    const d0 = this.camera.distance, d1 = view.distance;
    const inMap = !this.far && way < FLIGHT_GLOBE_MIN;
    // from the globe view to a place in sight: it comes to the center of the screen, the way is in view already
    const sight = this.far ? this.sightStart(to) : null;
    // high enough for the way to be flown on the globe (not for a place in sight: going up would push it to the center
    // first, the globe would wait and then rush after it): the middle of the climb (in log) past the return of the tilt
    const globe = Math.max(FAR_BAND_END * 4, (FAR_BAND_END * 1.5) ** 2 / Math.min(d0, d1));
    const peak = Math.min(Math.max(d0, d1, sight ? 0 : way * FLIGHT_PEAK_PER_UNIT, inMap ? 0 : globe), farDistanceMax(this.projection));
    const doublings = Math.log2(peak / d0) + Math.log2(peak / d1);
    const seconds = Math.min(Math.max(FLIGHT_SECONDS_MIN + doublings * FLIGHT_SECONDS_PER_DOUBLING, FLIGHT_SECONDS_MIN), FLIGHT_SECONDS_MAX);
    const pivot = this.camera.pivot.position;
    const target = this.projection.latLngToWorld(lat, lng);
    // the yaw the short way round
    const yaw0 = rotation.eulerXY.y;
    const yaw1 = yaw0 + Math.atan2(Math.sin(view.yaw - yaw0), Math.cos(view.yaw - yaw0));
    this.flight = {
      from, to, inMap, fromWorld: [pivot.x, pivot.z], toWorld: [target.x, target.z], d0, peak, d1,
      lat, lng, yaw0, yaw1, pitch0: rotation.eulerXY.x, pitch1: view.pitch, seconds, t: 0, onTop: inMap ? undefined : onTop, onArrive,
      farPitch0: this.far ? rotation.eulerXY.x : NaN, wayPitch: NaN, descending: false, sight,
      origin: this.far || inMap ? null : { lat: this.globe.lat, lng: this.globe.lng },
      // the part of the time going up: as much as its part of the way up and down (in log of the distance)
      top: doublings > 1e-9 ? Math.log2(peak / d0) / doublings : 0,
      wayTable: null,
    };
    if (!inMap && !sight) this.flight.wayTable = wayTable(this.flight);
    if (inMap) onTop?.();
    this.zoomAnchor = null;
  }

  /**
   * The flight of this frame, before the camera's update: the distance, the pivot (on the globe, or in the 3D map for a
   * way that stays in it) and the rotation. The pitch of the 3D map is the one it lands with.
   * A flight from the globe view to a place in sight keeps it in sight: returns it and its progress u to the center of
   * the screen, the pivot follows from it after the update (keepInSight).
   */
  private stepFlight(): { sight: Sight; u: number } | null {
    const f = this.flight!;
    // pressed on the map: the user takes over
    if (this.renderer.mouseListener.mouseDown) {
      this.flight = null;
      return null;
    }
    f.t = Math.min(f.t + Math.min(this.renderer.time.dt, .1) / f.seconds, 1);
    // to a place in sight (keepInSight) the time starts slower (as 2 t^2, at the end as t): at the start the place is
    // near the horizon, where the way over the globe goes as the root of the way on the screen, the globe would jump
    // into motion
    const s = f.sight ? f.t * f.t * (2 - f.t) : f.t;
    if (s >= f.top && f.onTop) {
      f.onTop();
      f.onTop = undefined;
    }
    const ease = smooth;
    // up for the part top of the time, then down; the way from halfway up (in log of the distance) to halfway down (by
    // the distance, see wayTable): a flight that starts at its top moves at once
    const { wayStart, wayEnd } = flightWay(f);
    this.camera.distance = Math.exp(flightLogDistance(f, s));
    // the place in sight: on its way to the center of the screen from the start, done halfway down
    const sight = this.far ? f.sight : null;
    const u = f.inMap ? ease(s)
      : sight ? ease(Math.min(s / wayEnd, 1))
        : ease(f.wayTable ? wayPart(f.wayTable, (s - wayStart) / Math.max(wayEnd - wayStart, 1e-9))
          : Math.min(Math.max((s - wayStart) / Math.max(wayEnd - wayStart, 1e-9), 0), 1));
    if (f.inMap) {
      this.camera.pivot.setPositionValues(f.fromWorld[0] + (f.toWorld[0] - f.fromWorld[0]) * u, this.camera.pivot.position.y,
        f.fromWorld[1] + (f.toWorld[1] - f.fromWorld[1]) * u);
    } else if (this.far && !sight) {
      // along the great circle
      const omega = Math.acos(Math.max(-1, Math.min(1, f.from[0] * f.to[0] + f.from[1] * f.to[1] + f.from[2] * f.to[2])));
      const so = Math.sin(omega);
      const a = so > 1e-9 ? Math.sin((1 - u) * omega) / so : 1 - u, b = so > 1e-9 ? Math.sin(u * omega) / so : u;
      const { lat, lng } = unitToLatLng([0, 1, 2].map((i) => f.from[i] * a + f.to[i] * b) as Vec3);
      this.globe.set(lat, lng);
      const world = this.projection.latLngToWorld(lat, lng);
      this.camera.pivot.setPositionValues(world.x, 0, world.z);
    }
    // the globe view turns straight down on the way (from the tilt it had on the globe, as a place in sight comes to the
    // center of the screen). Coming down it turns to the tilt that the band ends with for the pitch the 3D map lands
    // with (globePitch: all of it at the band's end). Up and down through the band the view follows from the pitch of
    // the 3D map (bandPitch)
    const rotation = this.camera.rotationController;
    const yaw = f.yaw0 + (f.yaw1 - f.yaw0) * u;
    let pitch = f.inMap ? f.pitch0 + (f.pitch1 - f.pitch0) * u : rotation.eulerXY.x;
    f.descending = s >= f.top;
    if (this.far) {
      if (Number.isNaN(f.farPitch0)) f.farPitch0 = rotation.eulerXY.x;
      pitch = f.farPitch0 + (PITCH_DOWN - f.farPitch0) * u;
      f.wayPitch = pitch;
      // the controller: at the band's end the tilt the 3D map lands with, the pitch of the 3D map it hands over is
      // then the one it lands with (the view comes down by flightArrivalPitch)
      if (f.descending) pitch += (globeTiltOf(f.pitch1) - pitch) * (1 - farTilt(this.camera.distance));
    }
    rotation.eulerXY = new Vector2(pitch, yaw);
    rotation.resetSpeed();
    if (f.t >= 1) {
      this.flight = null;
      f.onArrive?.();
    }
    return sight ? { sight, u } : null;
  }

  /**
   * A flight from the globe view to a place in sight (null where it isn't): where on the screen it is, as the line
   * from the center through it and the part of the way to the horizon on that line (Infinity where the line doesn't
   * reach it), see keepInSight.
   */
  private sightStart(unit: Vec3): Sight | null {
    const screen = this.globeScreen(unit);
    if (!screen) return null;
    const length = Math.hypot(screen[0], screen[1]);
    if (length < 1e-9) return { unit, x: 0, y: 0, length: 0, horizonPart: Infinity };
    const x = screen[0] / length, y = screen[1] / length;
    return { unit, x, y, length, horizonPart: length / this.horizonAlong(x, y) };
  }

  /**
   * After the camera's update (its rotation and distance of this frame): the globe turns, the least it takes, so that
   * the place of a flight at progress u (stepFlight) is no farther from the center of the screen than (1 - u) of where
   * it was, and than (1 - u) of the part of the way to the horizon it was at (the horizon goes down the screen as the
   * camera climbs: the place stays below it). Where the camera's own move brings it closer (going up) the pivot stays:
   * it never moves away from the place. A few rounds: the frame of the pivot turns north up again.
   */
  private keepInSight(sight: Sight, u: number): void {
    const now = this.globeScreen(sight.unit);
    // its line from the center: where it is now, else the one it started on
    const nowLength = now ? Math.hypot(now[0], now[1]) : 0;
    const x = now && nowLength > 1e-9 ? now[0] / nowLength : sight.x, y = now && nowLength > 1e-9 ? now[1] / nowLength : sight.y;
    let length = sight.length * (1 - u);
    // only where the line reaches the horizon: a tilted view has lines down the screen that don't, and at u = 1 the
    // Infinity times 0 would be NaN (the screen point, the hit and the globe with it)
    const horizon = Number.isFinite(sight.horizonPart) ? this.horizonAlong(x, y) : Infinity;
    if (Number.isFinite(horizon)) length = Math.min(length, sight.horizonPart * (1 - u) * horizon);
    if (now && nowLength <= length) return;
    let screen = new Vector2(x * length, y * length);
    let hit = this.globeHit(screen);
    // past the horizon all the same (it is at the edge of what a ray hits): the center, the pivot, is on the globe
    if (!hit) {
      screen = new Vector2(0, 0);
      hit = this.globeHit(screen);
    }
    const unit = sight.unit;
    for (let i = 0; i < 3 && hit; i++) {
      if (hit[0] * unit[0] + hit[1] * unit[1] + hit[2] * unit[2] > 1 - 1e-15) break;
      this.globe.rotate(hit, unit);
      hit = this.globeHit(screen);
    }
    const world = this.projection.latLngToWorld(this.globe.lat, this.globe.lng);
    this.camera.pivot.setPositionValues(world.x, 0, world.z);
  }

  /** How far (NDC) from the center of the screen the horizon is on the line through (x, y) (a unit vector), Infinity where the line doesn't reach it. */
  private horizonAlong(x: number, y: number): number {
    let lo = 0, hi = 1e3;
    if (this.globeHit(new Vector2(x * hi, y * hi))) return Infinity;
    for (let i = 0; i < 40; i++) {
      const mid = (lo + hi) * .5;
      if (this.globeHit(new Vector2(x * mid, y * mid))) lo = mid;
      else hi = mid;
    }
    return lo;
  }

  /** Where the unit vector of the earth is on the screen (NDC, past it outside -1 to 1), null behind the globe or the camera. */
  private globeScreen(unit: Vec3): [number, number] | null {
    const camera = this.camera;
    const back = camera.worldForward, right = camera.worldRight, up = camera.worldUp;
    const d = camera.distance, r = globeRadius(this.projection);
    const p = this.globe.unitToLocal(unit, r);
    // from the eye (relative to the pivot) to the point
    const vx = p[0] - back.x * d, vy = p[1] - back.y * d, vz = p[2] - back.z * d;
    // the side of the globe facing the eye: the normal at the point (from the center at (0, -r, 0)) against the view ray
    if (p[0] * vx + (p[1] + r) * vy + p[2] * vz >= 0) return null;
    const z = -(vx * back.x + vy * back.y + vz * back.z);
    if (z <= 0) return null;
    const tanHalf = Math.tan(camera.projection.FOV * .5), aspect = camera.projection.aspectRatio;
    return [(vx * right.x + vy * right.y + vz * right.z) / (z * tanHalf * aspect), (vx * up.x + vy * up.y + vz * up.z) / (z * tanHalf)];
  }

  /**
   * The zoom of the globe view toward the cursor: while it eases, the globe turns so that what was under the cursor at
   * the wheel step stays under it (as panGlobe keeps what a drag grabbed).
   */
  private keepZoomAnchor(): void {
    const anchor = this.zoomAnchor;
    if (!anchor) return;
    if (!this.far || !this.camera.zooming) {
      this.zoomAnchor = null;
      return;
    }
    const hit = this.globeHit(anchor.screen);
    if (!hit) return;
    this.turnGlobe(hit, anchor.unit);
    const world = this.projection.latLngToWorld(this.globe.lat, this.globe.lng);
    this.camera.pivot.setPositionValues(world.x, 0, world.z);
  }

  /** The pitch, yaw and distance of the URL (the pivot is at its lat/lng already, the projection is centered there). */
  public applyUrlCamera(urlCamera: UrlCamera): void {
    const view = startCameraView(urlCamera, this.projection.metersToNorm);
    this.camera.rotationController.eulerXY = new Vector2(view.pitch, view.yaw);
    this.camera.distance = view.distance;
  }

  /**
   * Turns the camera (the orbit yaw, or the heading of the plane) the least it takes for the view direction to be at
   * least minAngle (radians) away from the direction to the sun: looking into the sun does not look nice. The sun as
   * the sunAngleX/Y params (elevation, heading), see timeOfDaySunAngles. Only the yaw turns, the pitch stays.
   */
  public turnAwayFromSun(sunAngleX: number, sunAngleY: number, minAngle: number): void {
    const free = this.airplane.active ? this.airplane : this.drone.active ? this.drone : null;
    const euler = this.camera.rotationController.eulerXY;
    const pitch = free ? free.viewPitch : euler.x;
    const yaw = free ? free.heading : euler.y;
    const newYaw = yawAwayFromSun(pitch, yaw, sunAngleX, sunAngleY, minAngle);
    if (newYaw === yaw) return;
    if (free) free.heading = newYaw;
    else {
      this.camera.rotationController.resetSpeed();
      this.camera.rotationController.eulerXY = new Vector2(pitch, newYaw);
    }
  }

  /** What moves the camera now. */
  public get mode(): CameraMode {
    return this.airplane.active ? 'fly' : this.drone.active ? 'drone' : 'orbit';
  }

  /**
   * Switches what moves the camera, returns the mode it is in now. Always through the orbit camera: the plane and the
   * free camera start from its view. The plane and the free camera not from the band of the far map.
   */
  public setMode(mode: CameraMode): CameraMode {
    if (mode === this.mode) return mode;
    if (mode !== 'orbit' && this.band > 0) return this.mode;
    this.airplane.exit();
    // the bank the plane (or the free camera) had: eased out by the one taking over, see AirplaneController.exitBank
    if (this.drone.active) this.airplane.exitBank = this.drone.bank;
    this.drone.exit(this.projection.metersToNorm);
    this.orbitKeys.reset();
    if (mode === 'fly') this.airplane.enter(this.projection.metersToNorm);
    else if (mode === 'drone') {
      this.drone.enter(this.airplane.exitBank);
      this.airplane.exitBank = 0;
    }
    return this.mode;
  }

  /** The projection is centered elsewhere: the pivot on the new center, the plane keeps flying around it. */
  public recenter(): void {
    if (this.airplane.active) this.airplane.recenter();
    if (this.drone.active) this.drone.recenter();
    this.camera.pivot.position = new Vector3(0, 0, 0);
    this.globe.set(this.projection.latMid, this.projection.lngMid);
    this.camera.setDistanceLimit(CAMERA_DISTANCE_MIN, farDistanceMax(this.projection));
  }

  /**
   * Moves the camera of this frame: the plane, the free camera, or the orbit camera on the keys and riding the ground.
   * @param stick the touch joystick (or the scripted one of a video)
   * @param orbitKeys whether the keys and the joystick rotate the orbit camera (not in a bench or a video)
   */
  public update(stick: { x: number; y: number } | undefined, orbitKeys: boolean): void {
    if (this.airplane.active) {
      this.band = 0;
      this.airplane.update(this.projection.metersToNorm, stick);
    } else if (this.drone.active) {
      this.band = 0;
      this.drone.update(this.projection.metersToNorm, stick);
    } else {
      // in the band the keys don't rotate, and what the mouse or the fingers turn of the rotation is undone after the
      // update: back below the band the camera has the pitch and the yaw it had going into it
      const sight = this.flight ? this.stepFlight() : null;
      const rotation = this.camera.rotationController;
      const locked = this.band > 0 && !this.far;
      const euler = locked ? rotation.eulerXY.clone() : null;
      this.lockedEuler = euler;
      if (orbitKeys && !locked) this.orbitKeys.update(stick);
      this.camera.zoomStep = this.far ? FAR_ZOOM_STEP : ZOOM_STEP;
      this.camera.zoomSpring = this.far ? FAR_ZOOM_SPRING : null;
      this.camera.customPan = this.far ? this.globePan : null;
      // before the update, which sees whether the camera changed
      if (!this.far) this.followGround();
      this.camera.update();
      if (euler) {
        rotation.eulerXY = euler;
        rotation.resetSpeed();
      }
      if (sight && this.far) this.keepInSight(sight.sight, sight.u);
      this.keepZoomAnchor();
      this.updateFarMode();
      // eases out the bank left over from airplane mode
      this.airplane.settle();
    }
  }

  /**
   * After the input moved the camera, before it sees whether it changed: in the band of the distance the camera goes
   * up over the spot it had at the band's start, looking at the pivot (bandPitch; only the view: the rotation
   * controller keeps the pitch of the 3D map), past it the tilt of the globe (globePitch), below it the camera stays
   * out of the ground (keepAboveGround).
   */
  private constrainView(): void {
    this.band = farBand(this.camera.distance);
    if (this.band <= 0) {
      this.keepAboveGround();
      return;
    }
    const euler = this.lockedEuler ?? this.camera.rotationController.eulerXY;
    // the controller has the pitch of the globe if the camera was past the band, else the 3D map's (updateFarMode
    // switches it after the update): crossing the band's end it is the other one for a frame
    const d = this.camera.distance;
    let pitch = this.band >= 1
      ? globePitch(this.far ? euler.x : globeTiltOf(euler.x), d)
      : bandPitch(this.far ? pitch3DAtBandEnd(euler.x) : euler.x, d);
    // a flight coming down: one turn to the pitch it lands with (the controller hands over to the 3D map on its way)
    const f = this.flight;
    if (f && !f.inMap && f.descending && !Number.isNaN(f.wayPitch) && d < ARRIVAL_TURN_START) {
      pitch = flightArrivalPitch(f.wayPitch, f.pitch1, d);
    }
    // far out the view turns straight down: the globe in the center of the screen (only the view, the controller
    // keeps the user's tilt for when the camera comes closer again)
    pitch += (PITCH_DOWN - pitch) * globeCentering(d, globeRadius(this.projection));
    this.camera.pivot.euler = new Vector3(pitch, euler.y, 0);
  }

  /**
   * After the update: past the band (far), or back from it. Past it the rotation controller is the user's on the
   * globe, starting with the tilt the band ended with, with room to look straight down; back in the band it gets the
   * pitch of the 3D map that goes up to the tilt of the globe at the band's end (pitch3DAtBandEnd). The yaw goes on as
   * it is. And the pivot: on the globe past the band (its world position follows, see panGlobe), else the globe follows
   * it.
   */
  private updateFarMode(): void {
    const far = this.band >= 1;
    const rotation = this.camera.rotationController;
    if (far !== this.far) {
      const yaw = rotation.eulerXY.y;
      if (far) {
        // the pivot of the 3D map, before the globe leads
        this.syncGlobe();
        rotation.rotationLimitX = new Vector2(PITCH_DOWN, CAMERA_PITCH_MAX);
        rotation.eulerXY = new Vector2(globeTiltOf(rotation.eulerXY.x), yaw);
      } else {
        rotation.rotationLimitX = new Vector2(CAMERA_PITCH_MIN, CAMERA_PITCH_MAX);
        rotation.eulerXY = new Vector2(pitch3DAtBandEnd(rotation.eulerXY.x), yaw);
      }
      rotation.resetSpeed();
      this.grabbed = null;
      this.far = far;
    }
    if (!far) this.syncGlobe();
  }

  /** The globe's pivot at the pivot of the 3D map. */
  private syncGlobe(): void {
    const pivot = this.camera.pivot.position;
    const { lat, lng } = this.projection.worldToLatLng(pivot.x, pivot.z);
    this.globe.set(lat, lng);
  }

  /**
   * The drag of the globe past the band (MapCamera.customPan): what is under the cursor when it starts stays under it,
   * the globe turns (GlobeFrame.rotate) and the pivot's world position follows. Off the globe (in space) nothing moves.
   */
  private panGlobe(screen: Vector2, start: boolean): void {
    const hit = this.globeHit(screen);
    this.zoomAnchor = null;
    if (start || !this.grabbed) {
      this.grabbed = hit;
      return;
    }
    if (!hit) return;
    this.turnGlobe(hit, this.grabbed);
    const world = this.projection.latLngToWorld(this.globe.lat, this.globe.lng);
    this.camera.pivot.setPositionValues(world.x, 0, world.z);
  }

  /**
   * Turns the globe (GlobeFrame.rotate) and the camera's heading with it: what is on the screen moves as one piece. The
   * yaw is against the pivot's north, which near a pole swings round under a small move: kept as it was, the view
   * would spin there, and a drag would chase what it grabbed.
   */
  private turnGlobe(from: Vec3, to: Vec3): void {
    const north = this.globe.rotate(from, to);
    if (north === 0) return;
    const rotation = this.camera.rotationController;
    // the heading (east of north) is -yaw
    rotation.eulerXY = new Vector2(rotation.eulerXY.x, rotation.eulerXY.y - north);
    this.constrainView();
  }

  /** Where the ray of the cursor (NDC) hits the globe, as a unit vector of the earth: null where it misses. */
  private globeHit(screen: Vector2): Vec3 | null {
    const camera = this.camera;
    const back = camera.worldForward, right = camera.worldRight, up = camera.worldUp;
    const tanHalf = Math.tan(camera.projection.FOV * .5), aspect = camera.projection.aspectRatio;
    const dx = -back.x + right.x * screen.x * tanHalf * aspect + up.x * screen.y * tanHalf;
    const dy = -back.y + right.y * screen.x * tanHalf * aspect + up.y * screen.y * tanHalf;
    const dz = -back.z + right.z * screen.x * tanHalf * aspect + up.z * screen.y * tanHalf;
    const l = Math.hypot(dx, dy, dz);
    // the eye relative to the pivot, the center of the globe at (0, -r, 0)
    const d = camera.distance, r = globeRadius(this.projection);
    const ox = back.x * d, oy = back.y * d + r, oz = back.z * d;
    const b = (ox * dx + oy * dy + oz * dz) / l;
    // |o|^2 - r^2 without the cancellation of the 2 large numbers
    const c = ox * ox + oz * oz + back.y * d * (back.y * d + 2 * r);
    const disc = b * b - c;
    if (b >= 0 || disc < 0) return null;
    const t = c / (-b + Math.sqrt(disc));
    return this.globe.localToUnit([ox - 0 + dx / l * t, oy - r + dy / l * t, oz + dz / l * t], r);
  }

  /**
   * The far plane at the 3d distance of the ground at viewDistanceMax in xz, from the camera height. The fog is of the
   * horizontal distance (see getFog in deferredShading.wgsl): a fixed far plane at viewDistanceMax would clip the ground
   * before the fog hides it when the camera is up high, one with room for the highest camera would draw past the fog
   * when it is low. Every frame, after the camera moves: the readers of the depth take depthParams from the camera of
   * the frame, the histories hold camera distances, not depths.
   */
  public updateFarPlane(viewDistanceMax: number): void {
    const height = Math.max(this.camera.worldPosition.y, 0);
    this.camera.projection.far = Math.sqrt(viewDistanceMax * viewDistanceMax + height * height);
  }

  /**
   * In airplane mode the shadow cascades go in front of the plane: it can't look back, so around the pivot most of
   * each cascade would lie behind it, never seen.
   */
  public shadowsAhead(): ShadowMapAhead | null {
    if (!this.airplane.active) return null;
    const origin = this.camera.worldPosition.clone();
    origin.y = this.camera.pivot.worldPosition.y;
    const forward = Vector3.subtract(this.camera.pivot.worldPosition, origin);
    forward.y = 0;
    // the pivot: where the view ray of the screen center hits the ground, the tilt-shift is sharp there
    const focus = forward.length();
    if (focus < 1e-6) return null;
    forward.normalize();
    return { origin, forward, focus };
  }

  /** Where the (unit) ray first hits a building, a tree or the ground, up to the far plane: null for none. */
  private pickPoint(origin: Vector3, direction: Vector3): Vector3 | null {
    const building = this.buildingDistance(origin, direction);
    const t = this.groundDistance(origin, direction, building ?? this.camera.projection.far) ?? building;
    return t === null ? null : Vector3.add(origin, Vector3.multiplyScalar(direction, t));
  }

  /**
   * The distance along the (unit) ray to the ground, up to maxT, null where it doesn't hit it before. Marched in steps
   * of PICK_GROUND_STEP of the distance (a few hundred, once per grab), then halved down to the crossing. Where no
   * tile is loaded there is no ground; with the elevation off it is flat at 0.
   */
  private groundDistance(origin: Vector3, direction: Vector3, maxT: number): number | null {
    const above = (t: number): boolean | null => {
      const x = origin.x + direction.x * t, z = origin.z + direction.z * t;
      const ground = this.heightField.heightAt(x, z) ?? (this.flatGround() ? 0 : null);
      return ground === null ? null : origin.y + direction.y * t > ground;
    };
    const minStep = PICK_GROUND_MIN_STEP_M * this.projection.metersToNorm;
    let prev = CAMERA_NEAR;
    if (above(prev) === false) return prev;
    while (prev < maxT) {
      const t = Math.min(prev + Math.max(prev * PICK_GROUND_STEP, minStep), maxT);
      if (above(t) === false) {
        let lo = prev, hi = t;
        for (let i = 0; i < 16; i++) {
          const mid = (lo + hi) * .5;
          if (above(mid) === false) hi = mid;
          else lo = mid;
        }
        return hi;
      }
      prev = t;
    }
    return null;
  }

  /**
   * The orbit pivot eases to the height of the ground under it, so the camera orbits a point on the terrain and rides
   * over the hills while panning. Snaps when close: a still camera stops changing, so the map converges.
   */
  private followGround(): void {
    const pivot = this.camera.pivot.position;
    const ground = this.heightField.heightAt(pivot.x, pivot.z) ?? (this.flatGround() ? 0 : null);
    if (ground === null || ground === pivot.y) return;
    let y = pivot.y + (ground - pivot.y) * (1 - Math.exp(-PIVOT_GROUND_RATE * Math.min(this.renderer.time.dt, .1)));
    if (Math.abs(ground - y) < PIVOT_GROUND_SNAP_M * this.projection.metersToNorm) y = ground;
    this.camera.pivot.setPositionValues(pivot.x, y, pivot.z);
  }

  /**
   * Keeps the orbit camera out of the terrain: where the eye would be under the ground (a hill behind it, when it
   * looks flat over a valley), the view tilts down until it clears the ground by the clearance. Only the view: the
   * rotation controller keeps the pitch of the user, so the view tilts back up once the ground behind is lower again.
   * The ground is sampled under the eye and around it (the near plane is wider than a point).
   */
  private keepAboveGround(): void {
    const pitch = this.camera.eulerX;
    const p = this.keepClearOfBuildings(this.flatGround() ? pitch : this.terrainPitch(pitch));
    if (p === pitch) return;
    this.camera.pivot.euler = new Vector3(p, this.camera.eulerY, 0);
  }

  /** The pitch of keepAboveGround that clears the terrain, from the user's (pitch). */
  private terrainPitch(pitch: number): number {
    const pivot = this.camera.pivot.position;
    const eye = this.camera.worldPosition;
    const dx = eye.x - pivot.x;
    const dz = eye.z - pivot.z;
    const horizontal = Math.hypot(dx, dz);
    if (horizontal < 1e-9) return pitch;
    const dirX = dx / horizontal;
    const dirZ = dz / horizontal;
    const distance = this.camera.distance;
    const clearance = Math.max(CAMERA_GROUND_CLEARANCE_M * this.projection.metersToNorm, CAMERA_GROUND_CLEARANCE_NEAR * CAMERA_NEAR);
    let p = pitch;
    // the eye moves toward the pivot as the view tilts down, over other ground: a few rounds
    for (let i = 0; i < 4; i++) {
      const h = distance * Math.cos(p);
      const x = pivot.x + dirX * h;
      const z = pivot.z + dirZ * h;
      let ground = -Infinity;
      for (const [ox, oz] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) {
        const g = this.heightField.heightAt(x + ox * clearance, z + oz * clearance);
        if (g !== null && g > ground) ground = g;
      }
      if (ground === -Infinity) break;
      const needed = (ground + clearance - pivot.y) / distance;
      if (Math.sin(-p) >= needed - 1e-9) break;
      p = Math.max(-Math.asin(Math.min(needed, 1)), CAMERA_PITCH_MIN);
      if (p === CAMERA_PITCH_MIN) break;
    }
    return p;
  }

  /**
   * The pitch (from the one that clears the terrain) at which the eye keeps CLEARANCE_NEAR_PLANES near planes from the
   * buildings (blockedByBuildings): steeper where it isn't, the least it takes (halving the range down to
   * CAMERA_PITCH_MIN). Only the view, as keepAboveGround. Where even the steepest is in a building (zoomed in over a
   * tower) the camera zooms out until it is clear: the wheel then can't zoom into it. Kept from the last frame while
   * the camera doesn't move: 35 rays and more.
   */
  private keepClearOfBuildings(pitch: number): number {
    if (!this.collide) return pitch;
    const pivot = this.camera.pivot.position;
    const yaw = this.camera.eulerY;
    let distance = this.camera.distance;
    const key = [pivot.x, pivot.y, pivot.z, pitch, yaw, distance].join();
    if (key === this.clearKey) return this.clearPitch;
    const metersToNorm = this.projection.metersToNorm;
    const margin = CLEARANCE_NEAR_PLANES * CAMERA_NEAR;
    const blocked = (p: number, d: number) => {
      const c = Math.cos(p) * d;
      const eye = new Vector3(pivot.x + Math.sin(yaw) * c, pivot.y - Math.sin(p) * d, pivot.z + Math.cos(yaw) * c);
      return blockedByBuildings(this.obstacle, eye, margin, metersToNorm);
    };
    let p = pitch;
    if (blocked(pitch, distance)) {
      if (blocked(CAMERA_PITCH_MIN, distance)) {
        for (let i = 0; i < 24 && distance < BUILDING_ZOOM_OUT_MAX && blocked(CAMERA_PITCH_MIN, distance); i++) {
          distance = Math.min(distance * 1.15, BUILDING_ZOOM_OUT_MAX);
        }
        this.camera.distance = distance;
      }
      let lo = pitch, hi = CAMERA_PITCH_MIN;
      for (let i = 0; i < 10; i++) {
        const mid = (lo + hi) * .5;
        if (blocked(mid, distance)) lo = mid;
        else hi = mid;
      }
      p = hi;
    }
    this.clearKey = key;
    this.clearPitch = p;
    return p;
  }

  destruct(): void {
    this.orbitKeys.destruct();
  }
}

/** A flight of MapCameraRig.flyTo: the way (unit vectors of the earth, or world xz in the 3D map), the distances, the rotation and the progress (0 to 1). */
type Flight = {
  from: Vec3; to: Vec3; lat: number; lng: number; inMap: boolean; fromWorld: [number, number]; toWorld: [number, number];
  d0: number; peak: number; d1: number; yaw0: number; yaw1: number; pitch0: number; pitch1: number; seconds: number; t: number;
  // the part of the time going up (to peak)
  top: number;
  // over the globe (not to a place in sight): how far along the way is at the steps of the time from halfway up to
  // halfway down, see wayTable
  wayTable: Float64Array | null;
  // the pitch of the globe view at the start (its tilt, eased down on the way); from the 3D map NaN until the camera is
  // past the band, then the tilt it got there
  farPitch0: number;
  // the pitch of the way over the globe in the last frame past the band (NaN before), and whether the flight is on its
  // way down: the view comes down from it, see flightArrivalPitch
  wayPitch: number;
  descending: boolean;
  // a flight from the globe view: where the place was on the screen, null where it wasn't in sight (see sightStart)
  sight: Sight | null;
  // from the 3D map up onto the globe: the place it leaves (the pivot on the globe at the start), else null
  origin: { lat: number; lng: number } | null;
  onTop?: () => void;
  onArrive?: () => void;
};

/**
 * The place of a flight (a unit vector of the earth) on the screen at its start: on the line (x, y) (a unit vector,
 * NDC) from the center, length from it, the part horizonPart of the way to the horizon (Infinity: none on the line).
 */
type Sight = { unit: Vec3; x: number; y: number; length: number; horizonPart: number };

const smooth = (x: number) => x * x * (3 - 2 * x);

/**
 * The log of the camera distance of a flight at its time s (0 to 1): up for the part top of the time, then down, eased
 * in log of the distance.
 */
function flightLogDistance(f: Flight, s: number): number {
  return s < f.top
    ? Math.log(f.d0) + (Math.log(f.peak) - Math.log(f.d0)) * smooth(s / f.top)
    : Math.log(f.peak) + (Math.log(f.d1) - Math.log(f.peak)) * smooth(f.top < 1 ? (s - f.top) / (1 - f.top) : 1);
}

/** The time of a flight the way over the globe is flown in: from halfway up (in log of the distance) to halfway down. */
function flightWay(f: Flight): { wayStart: number; wayEnd: number } {
  return { wayStart: f.top / 2, wayEnd: f.top + (1 - f.top) / 2 };
}

// the steps of wayTable
const WAY_STEPS = 256;

/**
 * How far along the way over the globe a flight is (before the easing), at WAY_STEPS + 1 steps of its time from
 * halfway up to halfway down: as the integral of the camera distance over the time. The way on the screen is the way
 * on the ground over the distance: with a part of the way per time the turn of the globe peaked just before the end,
 * low over the ground, and stopped within a fifth of a second while the camera went on down, the view swung from the
 * place it went to to straight down (Rome to Paris). By the distance, the way is flown high up, and its speed on the
 * screen eases in and out with the easing.
 */
function wayTable(f: Flight): Float64Array {
  const { wayStart, wayEnd } = flightWay(f);
  const table = new Float64Array(WAY_STEPS + 1);
  const step = (wayEnd - wayStart) / WAY_STEPS;
  let sum = 0;
  let last = Math.exp(flightLogDistance(f, wayStart));
  for (let i = 1; i <= WAY_STEPS; i++) {
    const d = Math.exp(flightLogDistance(f, wayStart + i * step));
    sum += (last + d) * .5;
    table[i] = sum;
    last = d;
  }
  for (let i = 1; i <= WAY_STEPS; i++) table[i] /= sum > 0 ? sum : 1;
  if (!(sum > 0)) for (let i = 0; i <= WAY_STEPS; i++) table[i] = i / WAY_STEPS;
  return table;
}

/** The part of the way (0 to 1) at x (0 to 1: the time from halfway up to halfway down), from the table. */
function wayPart(table: Float64Array, x: number): number {
  const p = Math.min(Math.max(x, 0), 1) * WAY_STEPS;
  const i = Math.min(Math.floor(p), WAY_STEPS - 1);
  return table[i] + (table[i + 1] - table[i]) * (p - i);
}

/** Where the camera distance d is from the band's start (0, and below) to `end` (1, and above), in log. */
function turnPart(d: number, end: number): number {
  return Math.min(Math.max(Math.log(d / FAR_BAND_START) / Math.log(end / FAR_BAND_START), 0), 1);
}

/**
 * The pitch of the view in the band and past it (at the camera distance d) from the pitch of the 3D map: the camera goes
 * up over the spot it had at the band's start (as far from the pivot over the ground), as high as at the band's end,
 * looking at the pivot. Eased in and out from the band's start to BAND_TURN_END (the height it goes up to
 * smoothstepped): no kink where the orbit of the 3D map and the tilt of the globe take over. At BAND_TURN_END and past
 * it the tilt of the globe it ends with.
 */
function bandPitch(pitch3D: number, d: number): number {
  const u = turnPart(d, BAND_TURN_END);
  const up = FAR_BAND_START + (FAR_BAND_END - FAR_BAND_START) * u * u * (3 - 2 * u);
  return -Math.acos(Math.min(FAR_BAND_START * Math.cos(pitch3D) / up, 1));
}

/** The tilt of the globe the turn of the band ends with for the pitch of the 3D map, see bandPitch. */
function globeTiltOf(pitch3D: number): number {
  return bandPitch(pitch3D, BAND_TURN_END);
}

// the tilts of the globe the band can end with: from the steepest pitch of the 3D map to its flattest
const GLOBE_PITCH_STEEP = globeTiltOf(CAMERA_PITCH_MIN);
const GLOBE_PITCH_FLAT = globeTiltOf(CAMERA_PITCH_MAX);

/** The pitch of the 3D map whose band ends with the tilt of the globe `pitch` (brought into the range it can end with). */
function pitch3DAtBandEnd(pitch: number): number {
  const p = Math.min(Math.max(pitch, GLOBE_PITCH_STEEP), GLOBE_PITCH_FLAT);
  const pitch3D = -Math.acos(Math.min(FAR_BAND_END * Math.cos(p) / FAR_BAND_START, 1));
  return Math.min(Math.max(pitch3D, CAMERA_PITCH_MIN), CAMERA_PITCH_MAX);
}

/**
 * The pitch of the view of the globe (at the camera distance d, past the band's end) from the user's: the turn of the
 * band goes on up to BAND_TURN_END (from where the band's end has it, see bandPitch), to the tilt in the range the
 * band can end with (going back into it has no jump), and all of the user's from FAR_TILT_END on (farTilt).
 */
function globePitch(pitch: number, d: number): number {
  const p = Math.min(Math.max(pitch, GLOBE_PITCH_STEEP), GLOBE_PITCH_FLAT);
  return bandPitch(pitch3DAtBandEnd(p), d) + (pitch - p) * farTilt(d);
}

/**
 * The pitch of the view coming down from a flight (at the camera distance d): from the one of the way over the globe
 * (wayPitch, straight down by then) to the one it lands with (pitch1), eased from ARRIVAL_TURN_START to the band's
 * start: one turn.
 */
function flightArrivalPitch(wayPitch: number, pitch1: number, d: number): number {
  const u = 1 - turnPart(d, ARRIVAL_TURN_START);
  return wayPitch + (pitch1 - wayPitch) * u * u * (3 - 2 * u);
}

/**
 * The yaw nearest to yaw at which the view (pitch, yaw) is at least minAngle (radians) away from the direction to the
 * sun (angleX elevation, angleY heading, see timeOfDaySunAngles): yaw itself when it already is.
 */
export function yawAwayFromSun(pitch: number, yaw: number, sunAngleX: number, sunAngleY: number, minAngle: number): number {
  // The camera looks along (-sin yaw cos pitch, sin pitch, -cos yaw cos pitch), the sun is at (sin angleY cos angleX,
  // sin angleX, cos angleY cos angleX): with d the yaw from looking straight at the sun (yaw = angleY + PI),
  // cos(angle) = cos pitch cos angleX cos d + sin pitch sin angleX.
  const horizontal = Math.cos(pitch) * Math.cos(sunAngleX);
  if (horizontal < 1e-6) return yaw;
  const cosDMax = (Math.cos(minAngle) - Math.sin(pitch) * Math.sin(sunAngleX)) / horizontal;
  if (cosDMax >= 1) return yaw;
  const dMin = Math.acos(Math.max(cosDMax, -1));
  const toSun = sunAngleY + Math.PI;
  const d = Math.atan2(Math.sin(yaw - toSun), Math.cos(yaw - toSun));
  if (Math.abs(d) >= dMin) return yaw;
  // the turn the shortest way, the yaw kept near the one it was (no wrap)
  return yaw + (d < 0 ? -dMin : dMin) - d;
}
