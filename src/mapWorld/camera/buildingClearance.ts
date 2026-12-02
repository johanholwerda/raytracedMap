import Vector3 from 'webGPU-framework/renderer/math/Vector3';

/**
 * The distance along the (unit) ray to the first building it hits before maxT (world units), null for none. The trees
 * don't count: the cameras go through them.
 */
export type ObstacleDistance = (origin: Vector3, direction: Vector3, maxT: number) => number | null;

/**
 * How many near planes a camera stays away from the buildings: the corners of the near plane reach ~1.5 of it from the
 * eye (fov 1, a wide screen), closer they cut into the wall. The near plane is 0.01 world units, ~9 m in Amsterdam.
 */
export const CLEARANCE_NEAR_PLANES = 1.6;

// m: a roof up to this far above the eye is found, see roofAbove
const ROOF_SEARCH_M = 1000;

/**
 * The directions a camera probes its clearance in: 16 level, 8 each 45 degrees up and down, down and up (unit
 * vectors). The near plane reaches out diagonally too: over a roof edge, under an overhang. Level 45 degrees apart let
 * the corner of a building between 2 of them come to 1 near plane (orbiting in Manhattan), 22.5 degrees keep it near
 * the margin.
 */
export const CLEARANCE_DIRECTIONS: [number, number, number][] = [
  ...Array.from({ length: 16 }, (_, i): [number, number, number] => [Math.cos(i * Math.PI / 8), 0, Math.sin(i * Math.PI / 8)]),
  ...[1, -1].flatMap((elevation) => Array.from({ length: 8 }, (_, i): [number, number, number] => {
    const a = i * Math.PI / 4;
    return [Math.cos(a) * Math.SQRT1_2, elevation * Math.SQRT1_2, Math.sin(a) * Math.SQRT1_2];
  })),
  [0, -1, 0], [0, 1, 0],
];

/** The distance to the closest building around the eye (CLEARANCE_DIRECTIONS), up to margin: Infinity for none. */
export function clearanceAround(obstacle: ObstacleDistance, eye: Vector3, margin: number): number {
  let clear = Infinity;
  for (const [x, y, z] of CLEARANCE_DIRECTIONS) {
    const hit = obstacle(eye, new Vector3(x, y, z), Math.min(clear, margin));
    if (hit !== null) clear = Math.min(clear, hit);
  }
  return clear;
}

/**
 * The top of the building at world x, z (the first roof a ray straight down from y + ROOF_SEARCH_M meets), null where
 * there is none. The walls are 2-sided, but a ray from inside a large building reaches none of them within the margin:
 * this finds the roof over it.
 */
export function roofTop(obstacle: ObstacleDistance, x: number, y: number, z: number, metersToNorm: number): number | null {
  const from = y + ROOF_SEARCH_M * metersToNorm;
  const hit = obstacle(new Vector3(x, from, z), new Vector3(0, -1, 0), from - y + ROOF_SEARCH_M * metersToNorm);
  return hit === null ? null : from - hit;
}

/** Whether the eye is closer than margin to a building: beside it, or inside, under or just above its roof. */
export function blockedByBuildings(obstacle: ObstacleDistance, eye: Vector3, margin: number, metersToNorm: number): boolean {
  const top = roofTop(obstacle, eye.x, eye.y, eye.z, metersToNorm);
  if (top !== null && top > eye.y - margin) return true;
  return clearanceAround(obstacle, eye, margin) < margin;
}
