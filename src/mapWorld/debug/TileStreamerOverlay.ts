import type { JobTimes } from '../map/jobTimes';
import type { FarJobTimes } from '../farMap/farMapWorker';
import type { NetCounts, NetSnapshot, NetSource } from './netStats';

/** A job of the workers that came back, for the overlay: its times (see JobTimes) and the main thread's part. */
export type TileJobRecord = {
  key: string;
  terrain: boolean;
  city: boolean;
  times: JobTimes;
  // when it got to the main thread (jobClock)
  arrived: number;
  // ms the main thread took to put it on the GPU (onTileResult), 0 until then. Its buildings in finalizeCityMeshes
  applyMs: number;
  finalizeMs: number;
};

/**
 * A job of the globe's workers (FarMap) that came back, for the overlay. result: ready (with data), empty (no vector
 * tile there) or flat (no elevation tile there), failed. ms: from the request to the reply. times: in the worker (null
 * when it failed).
 */
export type FarJobRecord = {
  key: string;
  kind: 'vector' | 'dem';
  result: 'ready' | 'empty' | 'flat' | 'failed';
  ms: number;
  times: FarJobTimes | null;
};

/** What FarMap.getOverlayStats reports, see TileStreamerOverlay. */
export type FarMapStats = {
  // updated in the last second: in or past the band, or loading the tiles of a flight on its way up
  active: boolean;
  zoom: number;
  lodBias: number;
  // the tiles the view needs (the leaves of the quadtree): baked from their own sources, stand-ins (baked from an
  // ancestor's while theirs load), missing (an ancestor shows in their place)
  inView: number;
  inViewBaked: number;
  inViewStandIn: number;
  inViewMissing: number;
  // the tiles wanted (in view, their ancestors, the base levels, a flight's) and of those the ones not baked from their
  // own sources: the sources not asked for yet (no job slot free), waiting to retry, loading, loaded (waiting for a
  // bake); and the ones baked with another shading
  wanted: number;
  queued: number;
  retry: number;
  loading: number;
  toBake: number;
  stale: number;
  jobs: number;
  jobsMax: number;
  workers: number;
  // baked in the last update, and since the start
  baked: number;
  bakedTotal: number;
  // the atlas: [slots used, slots], bytes on the GPU
  slots: [number, number];
  atlasBytes: number;
  // the vector tiles (meshes) and the elevation tiles (textures) kept, by state; max: kept at most; bytes on the GPU
  vectors: { ready: number; empty: number; loading: number; failed: number; max: number; bytes: number };
  dems: { ready: number; flat: number; loading: number; failed: number; max: number; bytes: number };
  // the jobs that came back since the start
  vectorJobs: number;
  demJobs: number;
  failedJobs: number;
  last: FarJobRecord | null;
  recent: FarJobRecord[];
};

/** What WorldTileStreamer.getOverlayStats reports, see TileStreamerOverlay. */
export type TileStreamerStats = {
  // off: neither the ground nor the buildings stream (only the globe is drawn, see MapManager.setStreaming3D)
  streaming: boolean;
  idle: boolean;
  filling: boolean;
  // fetchQueue: waiting for a job slot, in view and ahead of it (the margin)
  queuedView: number;
  queuedMargin: number;
  // the jobs under way (fetched, waiting for a build worker or building), in view and ahead of it
  inFlightView: number;
  inFlightMargin: number;
  jobsMax: number;
  // the build workers, and how many of them may build at once (fewer while the page starts)
  workers: number;
  activeWorkers: number;
  // built, waiting for the main thread: results to upload, building tiles to finalize; failed, waiting to retry
  results: number;
  cityReady: number;
  failed: number;
  // the tiles in the frustum: of the ground (in the view distance) and of the buildings, and the ones of them missing
  groundInView: number;
  groundMissing: number;
  cityInView: number;
  cityMissing: number;
  // loaded, by the level of the ground (index: level, last: flat layers), and in range (the keep rings: loaded once in view)
  groundLoaded: number;
  groundLevels: number[];
  cityLoaded: number;
  groundWanted: number;
  cityWanted: number;
  // bytes on the GPU: [used, capacity]
  layers: [number, number];
  ground: [number, number];
  sunGround: [number, number];
  cityMeshes: number;
  cityTrace: [number, number];
  last: TileJobRecord | null;
  recent: TileJobRecord[];
  // the globe, null before it is made (the first time the camera reaches the band)
  far: FarMapStats | null;
  // the downloads of the 3D map and the globe, see netStats.ts
  net: NetSnapshot;
};

const UPDATE_MS = 250;
// the rates of the downloads over this much of the last updates
const RATE_WINDOW_MS = 2000;
const NET_SOURCES: [NetSource, string][] = [
  ['mapTiles', '3D tiles'], ['elevation', '3D elevation'], ['globeTiles', 'globe tiles'], ['globeElevation', 'globe elev.'],
];

const mb = (bytes: number) => (bytes / 1048576).toFixed(1);
const ms = (value: number) => `${Math.max(0, value).toFixed(0)} ms`;
const pad = (label: string) => label.padEnd(11);

/*
The overview of the tile streaming as text in the top left (the overlay param of TileStreamer, see
WorldTileStreamer.setOverlay), in 3 parts:
- the 3D map (WorldTileStreamer): the tiles waiting, under way and loaded, the ones in view, the GPU memory of the
  tiles, and the times of the last tile through the workers and the main thread.
- the globe (FarMap): its own tiles, workers and atlas. The tiles in view and how they show, the ones wanted and where
  their sources are (not asked for, loading, waiting for a bake), the vector and elevation tiles kept, the last jobs.
- the network: every download of map data of both (netStats.ts), by source: requests, under way, loaded, empty,
  failed, cancelled, MB, the mean time of one, and the MB per second over the last RATE_WINDOW_MS.
A DOM element, so it shows in every draw path and draws nothing on the GPU; updated UPDATE_MS apart. Made when the
param goes on, removed when it goes off.
 */
export default class TileStreamerOverlay {
  private element: HTMLPreElement;
  private lastUpdate = -Infinity;
  // the download counts of the last updates (the first one RATE_WINDOW_MS or more ago), for the rates
  private netHistory: { time: number; net: NetSnapshot }[] = [];

  constructor() {
    this.element = document.createElement('pre');
    Object.assign(this.element.style, {
      position: 'fixed',
      top: '8px',
      left: '8px',
      zIndex: '600',
      margin: '0',
      padding: '6px 8px',
      background: 'rgba(0, 0, 0, 0.6)',
      color: '#ddd',
      font: '12px/1.3 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace',
      pointerEvents: 'none',
      whiteSpace: 'pre',
      borderRadius: '4px',
    } as CSSStyleDeclaration);
    document.body.appendChild(this.element);
  }

  /** Whether it is time for the next update. */
  public get due(): boolean {
    return performance.now() - this.lastUpdate >= UPDATE_MS;
  }

  public update(stats: TileStreamerStats): void {
    const now = performance.now();
    this.lastUpdate = now;
    const history = this.netHistory;
    history.push({ time: now, net: stats.net });
    while (history.length > 2 && now - history[1].time >= RATE_WINDOW_MS) history.shift();
    this.element.textContent = [
      TileStreamerOverlay.format3D(stats),
      TileStreamerOverlay.formatFar(stats.far),
      TileStreamerOverlay.formatNet(stats.net, history[0]),
    ].join('\n\n');
  }

  private static format3D(s: TileStreamerStats): string {
    const usage = ([used, capacity]: [number, number]) => `${mb(used)} / ${mb(capacity)} MB`;
    // 0: not measured (it came in before the overlay was on), or not there yet
    const mainMs = (value: number) => value > 0 ? `${value.toFixed(1)} ms` : '-';
    const state = (s.streaming ? '' : 'off (globe only), ') + (s.idle ? 'idle' : s.filling ? 'filling' : 'streaming');
    const levels = s.groundLevels.map((count, level) => `${level === s.groundLevels.length - 1 ? 'flat' : `L${level}`} ${count}`).join(', ');
    const lines = [
      `3D MAP (TILE STREAMER)   ${state}`,
      `${pad('pending')}${s.queuedView + s.queuedMargin} queued (${s.queuedView} in view, ${s.queuedMargin} ahead)`,
      `${pad('processing')}${s.inFlightView + s.inFlightMargin} jobs (${s.inFlightView} in view, ${s.inFlightMargin} ahead) of ${s.jobsMax}, ` +
        `${s.workers} build workers` + (s.activeWorkers < s.workers ? ` (${s.activeWorkers} at once)` : ''),
      `${pad('to apply')}${s.results} results, ${s.cityReady} building tiles` + (s.failed ? `, ${s.failed} failed` : ''),
      `${pad('in view')}ground ${s.groundInView} (${s.groundMissing} missing), buildings ${s.cityInView} (${s.cityMissing} missing)`,
      `${pad('loaded')}ground ${s.groundLoaded} (${levels}), buildings ${s.cityLoaded}`,
      `${pad('in range')}ground ${s.groundWanted}, buildings ${s.cityWanted} (loaded once in view)`,
      `${pad('memory')}layers ${usage(s.layers)}, ground ${usage(s.ground)}`,
      `${pad('')}sun ground ${usage(s.sunGround)}, buildings ${mb(s.cityMeshes)} MB`,
      `${pad('')}trace ${usage(s.cityTrace)}`,
    ];
    const last = s.last;
    if (last) {
      const t = last.times;
      const kind = [last.terrain ? 'ground' : '', last.city ? 'buildings' : ''].filter(Boolean).join(' + ');
      lines.push(
        `${pad('last tile')}${last.key} (${kind}), ${ms(last.arrived - t.received)} in all`,
        `${pad('')}fetch ${ms(t.pbf - t.received)}` + (t.heights ? `, heights ${ms(t.heights - t.received)}` : '') +
          `, wait ${ms(t.buildStart - t.ready)}, build ${ms(t.buildEnd - t.buildStart)}`,
        `${pad('')}main thread: apply ${mainMs(last.applyMs)}` + (last.city ? `, buildings ${mainMs(last.finalizeMs)}` : ''),
      );
    }
    const built = s.recent.filter(r => r.times.buildEnd > 0);
    if (built.length > 1) {
      const mean = (f: (r: TileJobRecord) => number) => built.reduce((sum, r) => sum + f(r), 0) / built.length;
      const max = Math.max(...built.map(r => r.times.buildEnd - r.times.buildStart));
      lines.push(
        `${pad(`last ${built.length}`)}build ${ms(mean(r => r.times.buildEnd - r.times.buildStart))} (max ${ms(max)}), ` +
          `fetch ${ms(mean(r => r.times.pbf - r.times.received))}, in all ${ms(mean(r => r.arrived - r.times.received))}`,
      );
    }
    return lines.join('\n');
  }

  private static formatFar(f: FarMapStats | null): string {
    if (!f) return 'GLOBE (FAR MAP)   not made yet (made when the camera first reaches the globe)';
    const busy = f.jobs > 0 || f.queued + f.retry + f.loading + f.toBake + f.stale > 0;
    const state = !f.active ? 'not drawn' : busy ? 'loading' : 'done';
    const v = f.vectors, d = f.dems;
    const kept = (counts: Record<string, number>, total: number, max: number) => {
      const parts = Object.entries(counts).filter(([, n]) => n > 0).map(([name, n]) => `${n} ${name}`);
      return `${total} / ${max}` + (parts.length ? ` (${parts.join(', ')})` : '');
    };
    const lines = [
      `GLOBE (FAR MAP)   ${state}, zoom ${f.zoom.toFixed(1)}` + (f.lodBias > 0 ? ` (lod bias ${f.lodBias.toFixed(2)})` : ''),
      `${pad('in view')}${f.inView} tiles: ${f.inViewBaked} baked, ${f.inViewStandIn} stand-ins, ${f.inViewMissing} missing`,
      `${pad('pending')}of ${f.wanted} wanted: ${f.queued} queued, ${f.loading} loading, ${f.toBake} to bake` +
        (f.retry ? `, ${f.retry} to retry` : '') + (f.stale ? `, ${f.stale} to bake again (shading)` : ''),
      `${pad('processing')}${f.jobs} / ${f.jobsMax} jobs, ${f.workers} workers; baked ${f.baked} last frame, ${f.bakedTotal} in all`,
      `${pad('loaded')}vector ${kept({ ready: v.ready, empty: v.empty, loading: v.loading, failed: v.failed },
        v.ready + v.empty + v.loading + v.failed, v.max)}`,
      `${pad('')}elevation ${kept({ ready: d.ready, flat: d.flat, loading: d.loading, failed: d.failed },
        d.ready + d.flat + d.loading + d.failed, d.max)}`,
      `${pad('jobs done')}vector ${f.vectorJobs}, elevation ${f.demJobs}` + (f.failedJobs ? `, ${f.failedJobs} failed` : ''),
      `${pad('memory')}atlas ${f.slots[0]} / ${f.slots[1]} slots, ${mb(f.atlasBytes)} MB; vector ${mb(v.bytes)} MB, elevation ${mb(d.bytes)} MB`,
    ];
    const last = f.last;
    if (last) {
      const kind = last.kind === 'vector' ? 'vector' : 'elevation';
      const t = last.times;
      lines.push(`${pad('last job')}${kind} ${last.key} (${last.result}), ${ms(last.ms)} in all` +
        (t ? `, fetch ${ms(t.fetchMs)}, build ${ms(t.buildMs)}` + (t.bytes ? `, ${(t.bytes / 1024).toFixed(0)} KB` : '') : ''));
    }
    const recent = (kind: 'vector' | 'dem', name: string) => {
      const jobs = f.recent.filter(r => r.kind === kind && r.times);
      if (!jobs.length) return '';
      const mean = (g: (r: FarJobRecord) => number) => ms(jobs.reduce((sum, r) => sum + g(r), 0) / jobs.length);
      return `${name} ${jobs.length}: ${mean(r => r.ms)} (fetch ${mean(r => r.times!.fetchMs)}, build ${mean(r => r.times!.buildMs)})`;
    };
    const means = [recent('vector', 'vector'), recent('dem', 'elevation')].filter(Boolean);
    if (means.length && f.recent.length > 1) lines.push(`${pad(`last ${f.recent.length}`)}${means.join(', ')}`);
    return lines.join('\n');
  }

  /** The downloads by source, and the MB per second since then (the counts of an earlier update). */
  private static formatNet(net: NetSnapshot, then: { time: number; net: NetSnapshot }): string {
    const seconds = (performance.now() - then.time) / 1000;
    const columns = ['requests', 'active', 'loaded', 'empty', 'failed', 'cancel', 'MB', 'mean', 'MB/s'];
    const row = (label: string, cells: string[]) => label.padEnd(13) + cells.map((c, i) => c.padStart(i === 7 ? 8 : 9)).join('');
    const cells = (c: NetCounts, before: NetCounts | undefined) => [
      c.requested, c.active, c.loaded, c.empty, c.failed, c.cancelled,
    ].map(String).concat(
      mb(c.bytes),
      c.loaded ? ms(c.ms / c.loaded) : '-',
      seconds > 0 ? ((c.bytes - (before?.bytes ?? 0)) / 1048576 / seconds).toFixed(2) : '-',
    );
    const zero: NetCounts = { requested: 0, active: 0, loaded: 0, empty: 0, failed: 0, cancelled: 0, bytes: 0, ms: 0 };
    const total = { ...zero }, totalBefore = { ...zero };
    const lines = [row('NETWORK', columns)];
    for (const [source, label] of NET_SOURCES) {
      const c = net[source] ?? zero;
      const before = then.net[source];
      for (const k of Object.keys(zero) as (keyof NetCounts)[]) {
        total[k] += c[k];
        totalBefore[k] += before?.[k] ?? 0;
      }
      lines.push(row(label, cells(c, before)));
    }
    lines.push(row('total', cells(total, totalBefore)));
    return lines.join('\n');
  }

  public destruct(): void {
    this.element.remove();
  }
}
