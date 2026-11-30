import type MapProjection from '../map/MapProjection';

/*
Where the 3D map hands over to the far map (FarMap), and the plane the far map lies in.

The band: from FAR_BAND_START (the camera distance that was the farthest the orbit camera could go) to FAR_BAND_END,
in world units. Zooming out through it the camera turns to look straight down (the first part, see farBandPitch) and
the far map fades in over the 3D map (the last part, see farBandFade). Past it only the far map is drawn: no buildings,
trees, lightmap or 3D tiles. The band ends where the 3D map still fills the screen looking straight down: the corners of
the screen are about h * 1.15 from the pivot at 16:9, within the viewDistanceMax of the lowest quality (4).

The plane: in the far map the world xz is Web Mercator, scaled like the world of the 3D map at the projection center:
x = k * (lng - lng0), z = -k * (psi - psi0), with psi = asinh(tan(lat)) the Mercator y in radians and k the world units
per radian of longitude at the center (cos(lat0) * scale * 180 / PI). Around the center that is the equirectangular
projection of MapProjection to the first order (dpsi / dlat = 1 / cos(lat0)), so the far map lies on the 3D map in the
band. Being Mercator, the far map is a map of the whole world at any distance from the center: the orbit camera pans
and zooms over it as over the ground, and the tiles of the pyramid are squares in it.
 */

/** The camera distance (world units) where the band starts: the 3D map only below it. */
export const FAR_BAND_START = 2;
/** The camera distance where the band ends: the far map only above it. */
export const FAR_BAND_END = 3;
// the parts of the band the camera turns down in and the far map fades in over
const PITCH_END = .55;
const FADE_START = .45;
/** Looking straight down, the pitch (euler x) of the camera. */
export const PITCH_DOWN = -Math.PI / 2;
// The farthest the camera goes: this many times the width of the world in the plane, at the latitude of the center
const DISTANCE_MAX_WORLDS = .9;
/** The pivot this far (world units) from the projection center when the 3D map comes back: the map centers there. */
export const RECENTER_DISTANCE = 5;

function smoothstep(a: number, b: number, x: number): number {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
}

/** Where the camera distance is in the band: 0 at its start (and below), 1 at its end (and above). */
export function farBand(distance: number): number {
  return Math.min(Math.max(Math.log(distance / FAR_BAND_START) / Math.log(FAR_BAND_END / FAR_BAND_START), 0), 1);
}

/** How far the camera has turned toward straight down at band position u: 0 the user's pitch, 1 straight down. */
export function farBandPitch(u: number): number {
  return smoothstep(0, PITCH_END, u);
}

/** The far map over the 3D map at band position u: 0 none, 1 only the far map. */
export function farBandFade(u: number): number {
  return smoothstep(FADE_START, 1, u);
}

/** The world units per radian of longitude in the plane of the far map (k, see the top). */
export function mercatorScale(projection: MapProjection): number {
  return projection.cosLat * projection.scale * 180 / Math.PI;
}

/** The farthest camera distance for the projection: the world about fills the screen. */
export function farDistanceMax(projection: MapProjection): number {
  return Math.max(FAR_BAND_END * 2, 2 * Math.PI * mercatorScale(projection) * DISTANCE_MAX_WORLDS);
}

/** The Mercator y (radians, north up) of a latitude in degrees. */
export function latToPsi(lat: number): number {
  const rad = Math.max(Math.min(lat, 85.0511), -85.0511) * Math.PI / 180;
  return Math.asinh(Math.tan(rad));
}

/**
 * The position (fractional tile x, y at level 0: the world is [0, 1]^2, y down) of a world xz in the plane of the far
 * map. x is not wrapped.
 */
export function worldToMercator(projection: MapProjection, x: number, z: number, out: { x: number; y: number }): void {
  const k = mercatorScale(projection);
  const lambda = projection.lngMid * Math.PI / 180 + x / k;
  const psi = latToPsi(projection.latMid) - z / k;
  out.x = (lambda + Math.PI) / (2 * Math.PI);
  out.y = (Math.PI - psi) / (2 * Math.PI);
}

/** The lat / lng (degrees, lng in -180..180) of a world xz in the plane of the far map. */
export function farWorldToLatLng(projection: MapProjection, x: number, z: number): { lat: number; lng: number } {
  const k = mercatorScale(projection);
  const psi = latToPsi(projection.latMid) - z / k;
  const lat = Math.atan(Math.sinh(psi)) * 180 / Math.PI;
  let lng = projection.lngMid + x / k * 180 / Math.PI;
  lng = ((lng + 180) % 360 + 360) % 360 - 180;
  return { lat, lng };
}

/**
 * The part of the distance fog of the 3D map the far map draws: all of it up to the end of the band, where the 2 maps
 * have to match, none from twice that distance on (the fog is of world units, far out it would cover the map).
 */
export function farFogStrength(distance: number): number {
  return 1 - smoothstep(FAR_BAND_END, FAR_BAND_END * 2, distance);
}

/** The camera distance the yaw has turned to north up at (see farRoll), from the end of the band on. */
export const FAR_ROLL_END = 9;

/**
 * How far the camera has turned to north up past the band: 0 at its end (and below), 1 at FAR_ROLL_END (and above).
 */
export function farRoll(distance: number): number {
  return smoothstep(0, 1, Math.log(distance / FAR_BAND_END) / Math.log(FAR_ROLL_END / FAR_BAND_END));
}

/** The world xz of a lat / lng (degrees) in the plane of the far map, the inverse of farWorldToLatLng. x not wrapped. */
export function latLngToFarWorld(projection: MapProjection, lat: number, lng: number): { x: number; z: number } {
  const k = mercatorScale(projection);
  return { x: k * (lng - projection.lngMid) * Math.PI / 180, z: -k * (latToPsi(lat) - latToPsi(projection.latMid)) };
}
