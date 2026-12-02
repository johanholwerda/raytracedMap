/*
The downloads of the map, counted for the overlay (TileStreamerOverlay): every fetch of map data goes through
fetchCounted, which counts it by its source. The fetches happen in workers (tileFetchWorker.ts: the 3D map's tiles and
elevation, farMapWorker.ts: the globe's), so each realm counts its own and a worker sends its counts to the main thread
(setNetReporter, at most every REPORT_MS), where netTotals adds them up. Cumulative since the page started.
 */

export type NetSource = 'mapTiles' | 'elevation' | 'globeTiles' | 'globeElevation';

/**
 * The fetches of a source. requested: started; active: under way; loaded: came with data (bytes, ms: the time from
 * the request to the last byte, summed); empty: the server has none there (404 and such); failed: an error or an
 * HTTP error; cancelled: aborted (the 3D map cancels the tiles it no longer wants).
 */
export type NetCounts = {
  requested: number; active: number; loaded: number; empty: number; failed: number; cancelled: number; bytes: number; ms: number;
};
export type NetSnapshot = Partial<Record<NetSource, NetCounts>>;

const REPORT_MS = 200;

function zero(): NetCounts {
  return { requested: 0, active: 0, loaded: 0, empty: 0, failed: 0, cancelled: 0, bytes: 0, ms: 0 };
}

// the counts of this realm
const local: NetSnapshot = {};
let reporter: ((snapshot: NetSnapshot) => void) | null = null;
let reportPending = false;

function scheduleReport(): void {
  if (!reporter || reportPending) return;
  reportPending = true;
  setTimeout(() => {
    reportPending = false;
    reporter?.(structuredClone(local));
  }, REPORT_MS);
}

/** In a worker: how its counts go to the main thread (which hands them to receiveNetSnapshot). */
export function setNetReporter(report: (snapshot: NetSnapshot) => void): void {
  reporter = report;
}

/**
 * Fetches url and counts it under source. Null for a status in emptyStatuses (the server has no data there), throws
 * on any other status that isn't ok and on a network error or an abort.
 */
export async function fetchCounted(source: NetSource, url: string, emptyStatuses: number[], init?: RequestInit): Promise<ArrayBuffer | null> {
  const c = local[source] ??= zero();
  c.requested++;
  c.active++;
  scheduleReport();
  const start = performance.now();
  try {
    const response = await fetch(url, init);
    if (emptyStatuses.includes(response.status)) {
      c.empty++;
      return null;
    }
    if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
    const data = await response.arrayBuffer();
    c.loaded++;
    c.bytes += data.byteLength;
    c.ms += performance.now() - start;
    return data;
  } catch (err) {
    // a timeout (AbortSignal.timeout) failed, an abort was cancelled
    const signal = init?.signal;
    if (signal?.aborted && (signal.reason as Error | undefined)?.name !== 'TimeoutError') c.cancelled++;
    else c.failed++;
    throw err;
  } finally {
    c.active--;
    scheduleReport();
  }
}

// on the main thread: the last counts of each worker, by a name of its own
const realms = new Map<string, NetSnapshot>();

/** On the main thread: the counts a worker (realm: a name unique to it) reported. */
export function receiveNetSnapshot(realm: string, snapshot: NetSnapshot): void {
  realms.set(realm, snapshot);
}

/** On the main thread: the counts of all realms added up, by source. */
export function netTotals(): NetSnapshot {
  const totals: NetSnapshot = {};
  for (const snapshot of [local, ...realms.values()]) {
    for (const [source, counts] of Object.entries(snapshot) as [NetSource, NetCounts][]) {
      const t = totals[source] ??= zero();
      for (const k of Object.keys(t) as (keyof NetCounts)[]) t[k] += counts[k];
    }
  }
  return totals;
}
