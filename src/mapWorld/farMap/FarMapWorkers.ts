import type { FarWorkerMessage, FarWorkerReply, FarWorkerRequest } from './farMapWorker';
import { receiveNetSnapshot } from '../debug/netStats';

// Distributes jobs without an id (the pool gives them one)
type Job = FarWorkerRequest extends infer R ? R extends { id: number } ? Omit<R, 'id'> : never : never;

// the times in a row (without a reply between them) a worker that failed is made again: then it is left out (a script
// that doesn't load would fail every time)
const RESTARTS_MAX = 4;
// ms a job may take at most: past it it fails (a worker killed without an error event, a decode that hangs). More than
// the fetch timeout of farMapWorker.ts
const JOB_TIMEOUT_MS = 30000;

/**
 * The far map's workers (farMapWorker.ts): a job goes to the one with the fewest jobs under way, its reply comes back
 * as a promise. A worker runs several at once: they mostly wait for their fetches. A worker that fails (its script
 * didn't load, it crashed, a reply couldn't be read) fails the jobs it had, which FarMap asks for again, and is made
 * again: else they would stay under way, and the far map waits for them (it has IN_FLIGHT_MAX at most). So does a job
 * without a reply in JOB_TIMEOUT_MS.
 */
export default class FarMapWorkers {
  // null: failed and not made again (RESTARTS_MAX)
  private readonly workers: (Worker | null)[] = [];
  private readonly busy: number[] = [];
  private readonly pending = new Map<number, { resolve: (reply: FarWorkerReply) => void; worker: number; timer: number }>();
  private nextId = 1;
  private restarts = 0;

  constructor(count: number) {
    for (let i = 0; i < count; i++) {
      this.workers.push(this.create(i));
      this.busy.push(0);
    }
  }

  private create(index: number): Worker {
    const worker = new Worker(new URL('./farMapWorker.ts', import.meta.url), { type: 'module' });
    const realm = `farMap${index}`;
    worker.onmessage = (e: MessageEvent<FarWorkerMessage>) => {
      if (e.data.type === 'net') return receiveNetSnapshot(realm, e.data.net);
      // a worker that answers works: the restarts count from here
      this.restarts = 0;
      this.settle(e.data.id, e.data);
    };
    // (not for a worker already replaced: an event of the old one that was still queued)
    worker.onerror = (e: Event) => {
      e.preventDefault();
      if (this.workers[index] === worker) this.fail(index, e instanceof ErrorEvent && e.message ? e.message : 'far map worker failed');
    };
    // a reply that couldn't be read: which job it was is unknown
    worker.onmessageerror = () => {
      if (this.workers[index] === worker) this.fail(index, 'far map worker reply unreadable');
    };
    return worker;
  }

  /** Job id is done with the reply, if it is still under way (else it failed already: a late reply is dropped). */
  private settle(id: number, reply: FarWorkerReply): void {
    const job = this.pending.get(id);
    if (!job) return;
    this.pending.delete(id);
    clearTimeout(job.timer);
    this.busy[job.worker]--;
    job.resolve(reply);
  }

  /** The worker failed: its jobs fail, it is made again (RESTARTS_MAX). */
  private fail(index: number, error: string): void {
    console.warn(`[FarMapWorkers] worker ${index}: ${error}`);
    this.workers[index]?.terminate();
    this.workers[index] = this.restarts < RESTARTS_MAX ? this.create(index) : null;
    this.restarts++;
    for (const [id, job] of this.pending) {
      if (job.worker === index) this.settle(id, { id, type: 'error', error });
    }
  }

  /** The jobs under way. */
  public get inFlight(): number {
    return this.pending.size;
  }

  public get size(): number {
    return this.workers.length;
  }

  public run(job: Job): Promise<FarWorkerReply> {
    const id = this.nextId++;
    let worker = -1;
    for (let i = 0; i < this.workers.length; i++) {
      if (this.workers[i] && (worker < 0 || this.busy[i] < this.busy[worker])) worker = i;
    }
    // none left: failed (FarMap asks again after a while)
    if (worker < 0) return Promise.resolve({ id, type: 'error', error: 'no far map workers' });
    this.busy[worker]++;
    return new Promise((resolve) => {
      const timer = window.setTimeout(() => this.settle(id, { id, type: 'error', error: 'far map job timed out' }), JOB_TIMEOUT_MS);
      this.pending.set(id, { resolve, worker, timer });
      this.workers[worker]!.postMessage({ ...job, id } as FarWorkerRequest);
    });
  }

  public destroy(): void {
    for (const worker of this.workers) worker?.terminate();
    for (const job of this.pending.values()) clearTimeout(job.timer);
    this.pending.clear();
  }
}
