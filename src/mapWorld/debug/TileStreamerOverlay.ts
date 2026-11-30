import type { JobTimes } from '../map/jobTimes';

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

/** What WorldTileStreamer.getOverlayStats reports, see TileStreamerOverlay. */
export type TileStreamerStats = {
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
};

const UPDATE_MS = 250;

/*
The overview of the tile streaming as text in the top left (the overlay param of TileStreamer, see
WorldTileStreamer.setOverlay): the tiles waiting, under way and loaded, the ones in view, the GPU memory of the tiles,
and the times of the last tile through the workers and the main thread. A DOM element, so it shows in every draw path
and draws nothing on the GPU; updated UPDATE_MS apart. Made when the param goes on, removed when it goes off.
 */
export default class TileStreamerOverlay {
  private element: HTMLPreElement;
  private lastUpdate = -Infinity;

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
    this.lastUpdate = performance.now();
    this.element.textContent = TileStreamerOverlay.format(stats);
  }

  private static format(s: TileStreamerStats): string {
    const mb = (bytes: number) => (bytes / 1048576).toFixed(1);
    const usage = ([used, capacity]: [number, number]) => `${mb(used)} / ${mb(capacity)} MB`;
    const ms = (value: number) => `${Math.max(0, value).toFixed(0)} ms`;
    const pad = (label: string) => label.padEnd(11);
    // 0: not measured (it came in before the overlay was on), or not there yet
    const mainMs = (value: number) => value > 0 ? `${value.toFixed(1)} ms` : '-';
    const state = s.idle ? 'idle' : s.filling ? 'filling' : 'streaming';
    const levels = s.groundLevels.map((count, level) => `${level === s.groundLevels.length - 1 ? 'flat' : `L${level}`} ${count}`).join(', ');
    const lines = [
      `TILE STREAMER   ${state}`,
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

  public destruct(): void {
    this.element.remove();
  }
}
