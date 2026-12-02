/**
 * The GPU time of every frame and of 1 pass in it, from timestamps, always on (unlike the Profiler, which gives every
 * dispatch a pass of its own while it records). Like the Profiler, every pass writes its start and its end to queries of
 * its own (2 per pass) and only the queries written in the frame are resolved: the frame is the time from the start of
 * its first pass to the end of its last one, the gaps between its submits included; the pass asked for with
 * passWrites(true) is passMs. On an S23 (Adreno, Vulkan) the frame timer of before lost the device within a minute: most
 * passes wrote only their end, to 1 query shared by all, and the queries resolved included some not written in the
 * frame; this one, like the Profiler, didn't (which of those it was isn't known). Free: on the S23 the frames took as
 * long with it off. Read back a few frames later: reading has the latest times, and the frame index they are of.
 * Off while the Profiler records (a pass has 1 set of timestamp writes), and without the timestamp-query feature.
 */
export type GpuFrameTiming = {
  //the index of the frame (see GpuFrameTimer.frameIndex) the times are of
  frame: number;
  frameMs: number;
  //the timed pass, -1 when the frame had none
  passMs: number;
};

export default class GpuFrameTimer {
  private static readonly QUERIES = 256;
  private static readonly POOL_SIZE = 3;
  private device!: GPUDevice;
  private querySet: GPUQuerySet | null = null;
  private resolveBuffer: GPUBuffer | null = null;
  private readBuffers: { buffer: GPUBuffer; busy: boolean }[] = [];
  //in the frame being recorded: the queries written, the start query of the timed pass (-1: none yet)
  private queries = 0;
  private timedQuery = -1;
  //counts the frames that were resolved
  public frameIndex = 0;
  //the latest frame read back, null until there is one
  public reading: GpuFrameTiming | null = null;

  public init(device: GPUDevice): void {
    this.device = device;
    if (!device.features.has('timestamp-query')) return;
    this.querySet = device.createQuerySet({ type: 'timestamp', count: GpuFrameTimer.QUERIES, label: 'gpuFrameTimer' });
    this.resolveBuffer = device.createBuffer({ size: GpuFrameTimer.QUERIES * 8, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC, label: 'gpuFrameTimerResolve' });
    for (let i = 0; i < GpuFrameTimer.POOL_SIZE; i++) {
      const buffer = device.createBuffer({ size: GpuFrameTimer.QUERIES * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ, label: 'gpuFrameTimerRead' + i });
      this.readBuffers.push({ buffer, busy: false });
    }
  }

  public get available(): boolean {
    return this.querySet !== null;
  }

  /** The timestamp writes of a pass that starts now. timed: the pass whose time is passMs (1 per frame). */
  public passWrites(timed: boolean = false): GPUComputePassTimestampWrites | undefined {
    if (!this.querySet) return undefined;
    //no queries left: the frame ends at the last pass that got some
    if (this.queries + 2 > GpuFrameTimer.QUERIES) return undefined;
    const start = this.queries;
    this.queries += 2;
    if (timed && this.timedQuery < 0) this.timedQuery = start;
    return { querySet: this.querySet, beginningOfPassWriteIndex: start, endOfPassWriteIndex: start + 1 };
  }

  /** After the last submit of a frame (Renderer.update): resolves its timestamps and reads them back. */
  public endFrame(): void {
    const end = this.queries, timed = this.timedQuery;
    this.queries = 0;
    this.timedQuery = -1;
    if (!this.querySet || end === 0) return;
    const slot = this.readBuffers.find(b => !b.busy);
    //the reads of the frames before are still waiting: this one isn't read
    if (!slot) return;
    const frame = ++this.frameIndex;
    const encoder = this.device.createCommandEncoder({ label: 'gpuFrameTimer' });
    encoder.resolveQuerySet(this.querySet, 0, end, this.resolveBuffer!, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer!, 0, slot.buffer, 0, end * 8);
    this.device.queue.submit([encoder.finish()]);
    slot.busy = true;
    slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(slot.buffer.getMappedRange(0, end * 8).slice(0));
      slot.buffer.unmap();
      slot.busy = false;
      const frameMs = Number(t[end - 1] - t[0]) / 1e6;
      const passMs = timed >= 0 ? Number(t[timed + 1] - t[timed]) / 1e6 : -1;
      //a frame read back after a later one, or times that make no sense (a query of an earlier frame)
      if (this.reading && this.reading.frame > frame) return;
      if (!(frameMs > 0 && frameMs < 1000) || (timed >= 0 && !(passMs >= 0 && passMs <= frameMs))) return;
      this.reading = { frame, frameMs, passMs };
    }, () => {
      slot.busy = false;
    });
  }

  public destruct(): void {
    this.querySet?.destroy();
    this.resolveBuffer?.destroy();
    for (const b of this.readBuffers) b.buffer.destroy();
  }
}
