import type MapProjection from '../map/MapProjection';

/*
Where the 3D map hands over to the far map (FarMap), and the globe the far map is drawn on.

The band: from FAR_BAND_START (the camera distance that was the farthest the orbit camera could go) to FAR_BAND_END,
in world units. Zooming out through it the camera goes up over the spot it had at the band's start, looking at the
pivot, which tilts it down (MapCameraRig bandPitch), and the far map fades in over the 3D map (the last part, see
farBandFade). Past it only the far map is drawn: no buildings, trees, lightmap or 3D tiles. Past it the camera keeps
the tilt the band ended with, near the band in the range the band can end with, the user's from FAR_TILT_END on
(farTilt): the globe seen from the side, up to its horizon.

The globe: a sphere of the radius of the earth (in world units), touching the plane of the 3D map at the pivot, where
the far map is drawn relative to it, in the frame of the pivot (GlobeFrame): x east, y up, z south, the pivot at 0. In
the band, a few km around the pivot, the sphere is within centimeters of the plane, and the equirectangular projection
of the 3D map (MapProjection) within a fraction of a pixel of it. Past the band the camera orbits the pivot on the globe:
a pan turns the globe under it (the pivot's lat / lng), the world position of the pivot follows (projection.latLngToWorld),
and back in the band the 3D map takes it from there.
 */

/** The camera distance (world units) where the band starts: the 3D map only below it. */
export const FAR_BAND_START = 2;
/** The camera distance where the band ends: the far map only above it. */
export const FAR_BAND_END = 3;
// the part of the band the far map fades in over
const FADE_START = .45;
/** Looking straight down, the pitch (euler x) of the camera. */
export const PITCH_DOWN = -Math.PI / 2;
/** Past the band the tilt of the camera comes back by this distance, see farTilt. */
export const FAR_TILT_END = 4.5;
/** The farthest the camera goes from the ground, in radii of the earth: the globe whole in the view, space around it. */
const DISTANCE_MAX_RADII = 2.5;
/** The pivot this far (world units) from the projection center when the 3D map comes back: the map centers there. */
export const RECENTER_DISTANCE = 5;
/** The radius of the earth (m), the sphere of the globe. */
export const EARTH_RADIUS_M = 6371008.8;
/** Of the sphere: the circumference (m), as Web Mercator has it at the equator. */
export const EARTH_CIRCUMFERENCE_M = 2 * Math.PI * EARTH_RADIUS_M;
/** The texels of a tile of the far map across (FarMap), the same as the pixels of an elevation tile. */
export const TILE_TEXELS = 256;

/** 0 at a, 1 at b, smooth between (a may be more than b: then it falls). */
export function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
}

/** The Web Mercator y of a latitude (radians): 0 at the top of the tiles (85.05 degrees north), 1 at the bottom. */
export function mercatorY(lat: number): number {
  return (1 - Math.asinh(Math.tan(lat)) / Math.PI) / 2;
}

/** The latitude (radians) at the Web Mercator y, see mercatorY. */
export function mercatorLat(y: number): number {
  return Math.atan(Math.sinh(Math.PI * (1 - 2 * y)));
}

/** Where the camera distance is in the band: 0 at its start (and below), 1 at its end (and above). */
export function farBand(distance: number): number {
  return Math.min(Math.max(Math.log(distance / FAR_BAND_START) / Math.log(FAR_BAND_END / FAR_BAND_START), 0), 1);
}

/** The far map over the 3D map at band position u: 0 none, 1 only the far map. */
export function farBandFade(u: number): number {
  return smoothstep(FADE_START, 1, u);
}

/** The part of the user's tilt the camera has past the band: 0 at its end (the range the band ends with), 1 from FAR_TILT_END on. */
export function farTilt(distance: number): number {
  return smoothstep(FAR_BAND_END, FAR_TILT_END, distance);
}

/** From this camera distance (in radii of the earth) on, the view starts to turn straight down, see globeCentering. */
const CENTER_START_RADII = .6;
/** By this camera distance (in radii of the earth) the view looks straight down: the globe in the center of the screen. */
const CENTER_END_RADII = 1.6;

/**
 * How far the view has turned from the user's tilt to straight down (0 none, 1 all): with the whole globe in view, a
 * tilt only pushes it off the center of the screen (the camera looks at the pivot on the surface, not at the center of
 * the earth). Looking straight down the pivot, the center of the earth is behind it.
 */
export function globeCentering(distance: number, radius: number): number {
  return smoothstep(CENTER_START_RADII * radius, CENTER_END_RADII * radius, distance);
}

/**
 * The part of the distance fog of the 3D map the far map draws: all of it up to the end of the band, where the 2 maps
 * have to match, none from twice that distance on (the fog is of world units, far out it would cover the map).
 */
export function farFogStrength(distance: number): number {
  return 1 - smoothstep(FAR_BAND_END, FAR_BAND_END * 2, distance);
}

/** The radius of the globe in world units. */
export function globeRadius(projection: MapProjection): number {
  return EARTH_RADIUS_M * projection.metersToNorm;
}

/** The farthest camera distance: the whole globe in view. */
export function farDistanceMax(projection: MapProjection): number {
  return globeRadius(projection) * DISTANCE_MAX_RADII;
}

export type Vec3 = [number, number, number];

/** The unit vector from the center of the earth to lat / lng (degrees): x to (0, 0), z to the north pole. */
export function latLngToUnit(lat: number, lng: number): Vec3 {
  const phi = lat * Math.PI / 180, lambda = lng * Math.PI / 180;
  return [Math.cos(phi) * Math.cos(lambda), Math.cos(phi) * Math.sin(lambda), Math.sin(phi)];
}

/** The lat / lng (degrees, lng -180 to 180) of a unit vector from the center of the earth. */
export function unitToLatLng(v: Vec3): { lat: number; lng: number } {
  return { lat: Math.asin(Math.max(-1, Math.min(1, v[2]))) * 180 / Math.PI, lng: Math.atan2(v[1], v[0]) * 180 / Math.PI };
}

/**
 * The frame of the pivot on the globe: its lat / lng and its east, north and up in the earth (unit vectors, see
 * latLngToUnit). Positions in it are world units relative to the pivot, x east, y up, z south, as the 3D map has them.
 */
export class GlobeFrame {
  public lat = 0;
  public lng = 0;
  public east: Vec3 = [0, 1, 0];
  public north: Vec3 = [0, 0, 1];
  public up: Vec3 = [1, 0, 0];

  public set(lat: number, lng: number): void {
    this.lat = Math.max(-89.9, Math.min(89.9, lat));
    this.lng = ((lng + 180) % 360 + 360) % 360 - 180;
    const phi = this.lat * Math.PI / 180, lambda = this.lng * Math.PI / 180;
    this.up = latLngToUnit(this.lat, this.lng);
    this.east = [-Math.sin(lambda), Math.cos(lambda), 0];
    this.north = [-Math.sin(phi) * Math.cos(lambda), -Math.sin(phi) * Math.sin(lambda), Math.cos(phi)];
  }

  /** The point of the globe (radius r, world units) at the unit vector v of the earth, relative to the pivot. */
  public unitToLocal(v: Vec3, r: number): Vec3 {
    const d = (a: Vec3) => v[0] * a[0] + v[1] * a[1] + v[2] * a[2];
    return [d(this.east) * r, (d(this.up) - 1) * r, -d(this.north) * r];
  }

  /** The unit vector of the earth through the point p of the frame (relative to the pivot) of a globe of radius r. */
  public localToUnit(p: Vec3, r: number): Vec3 {
    const x = p[0], y = p[1] + r, z = p[2];
    const l = Math.hypot(x, y, z);
    const e = this.east, n = this.north, u = this.up;
    return [(x * e[0] + y * u[0] - z * n[0]) / l, (x * e[1] + y * u[1] - z * n[1]) / l, (x * e[2] + y * u[2] - z * n[2]) / l];
  }

  /**
   * Turns the globe under the pivot so that the earth's unit vector `from` (under the cursor now) goes to `to` (what
   * the drag grabbed): the pivot turns the other way. Returns how far the same turn turns the pivot's north against
   * the north of where the pivot ends up (radians, toward east): a camera whose heading turns as much moves with the
   * globe as one piece. Near a pole that is a lot for a small move, the north of the frame swings round there.
   */
  public rotate(from: Vec3, to: Vec3): number {
    const ax = from[1] * to[2] - from[2] * to[1], ay = from[2] * to[0] - from[0] * to[2], az = from[0] * to[1] - from[1] * to[0];
    const s = Math.hypot(ax, ay, az);
    if (s < 1e-15) return 0;
    const c = from[0] * to[0] + from[1] * to[1] + from[2] * to[2];
    // the turn from `from` to `to`, applied to the pivot (Rodrigues): the camera moves toward what it grabbed
    const angle = Math.atan2(s, c);
    const k: Vec3 = [ax / s, ay / s, az / s];
    const cos = Math.cos(angle), sin = Math.sin(angle);
    const turn = (p: Vec3): Vec3 => {
      const kp = k[0] * p[0] + k[1] * p[1] + k[2] * p[2];
      const cross: Vec3 = [k[1] * p[2] - k[2] * p[1], k[2] * p[0] - k[0] * p[2], k[0] * p[1] - k[1] * p[0]];
      return [0, 1, 2].map((i) => p[i] * cos + cross[i] * sin + k[i] * kp * (1 - cos)) as Vec3;
    };
    const north = turn(this.north);
    const { lat, lng } = unitToLatLng(turn(this.up));
    this.set(lat, lng);
    const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    return Math.atan2(dot(north, this.east), dot(north, this.north));
  }
}

/** The air of the globe (its haze and glow, see farMapComposite.wgsl) by the camera distance: none near the ground. */
export function farAtmosphere(distance: number, projection: MapProjection): number {
  const r = globeRadius(projection);
  return smoothstep(r * .004, r * .08, distance);
}
