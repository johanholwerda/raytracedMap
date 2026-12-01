import type { FarWorkerMessage, FarWorkerReply, FarWorkerRequest } from './farMapWorker';
import { receiveNetSnapshot } from '../debug/netStats';

// Distributes jobs without an id (the pool gives them one)
type Job = FarWorkerRequest extends infer R ? R extends { id: number } ? Omit<R, 'id'> : never : never;

/**
 * The far map's workers (farMapWorker.ts): a job goes to the one with the fewest jobs under way, its reply comes back
 * as a promise. A worker runs several at once: they mostly wait for their fetches.
 */
export default class FarMapWorkers {
  private readonly workers: Worker[] = [];
  private readonly busy: number[] = [];
  private readonly pending = new Map<number, { resolve: (reply: FarWorkerReply) => void; worker: number }>();
  private nextId = 1;

  constructor(count: number) {
    for (let i = 0; i < count; i++) {
      const worker = new Worker(new URL('./farMapWorker.ts', import.meta.url), { type: 'module' });
      const realm = `farMap${i}`;
      worker.onmessage = (e: MessageEvent<FarWorkerMessage>) => {
        if (e.data.type === 'net') return receiveNetSnapshot(realm, e.data.net);
        const job = this.pending.get(e.data.id);
        if (!job) return;
        this.pending.delete(e.data.id);
        this.busy[job.worker]--;
        job.resolve(e.data);
      };
      this.workers.push(worker);
      this.busy.push(0);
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
    let worker = 0;
    for (let i = 1; i < this.workers.length; i++) if (this.busy[i] < this.busy[worker]) worker = i;
    const id = this.nextId++;
    this.busy[worker]++;
    return new Promise((resolve) => {
      this.pending.set(id, { resolve, worker });
      this.workers[worker].postMessage({ ...job, id } as FarWorkerRequest);
    });
  }

  public destroy(): void {
    for (const worker of this.workers) worker.terminate();
    this.pending.clear();
  }
}
