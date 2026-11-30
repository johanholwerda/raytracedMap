/*
The URL of a terrarium elevation tile (see ElevationService), for the 3D map and the far map (farMapWorker.ts).

The bucket answers on several hostnames, and the browser opens at most 6 connections to each (S3 has no HTTP/2): with
one hostname the fetches queue in steps of 6, which held the far map back (a dem job waits for 9 tiles). Measured: 48
tiles in 1.1 s from one hostname, 0.38 s spread over these 4. The hostname follows from the tile, never per request,
so a tile always has the same URL and the HTTP cache keeps working.
 */

const TERRARIUM_HOSTS = [
  'https://s3.amazonaws.com/elevation-tiles-prod',
  'https://elevation-tiles-prod.s3.amazonaws.com',
  'https://elevation-tiles-prod.s3.us-east-1.amazonaws.com',
  'https://s3.us-east-1.amazonaws.com/elevation-tiles-prod',
];

export function terrariumUrl(z: number, x: number, y: number): string {
  return `${TERRARIUM_HOSTS[(x + y) & 3]}/terrarium/${z}/${x}/${y}.png`;
}
