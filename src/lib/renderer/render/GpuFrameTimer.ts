/**
 * The GPU time of every frame and of 1 pass in it, from 4 timestamps, always on (unlike the Profiler, which gives every
 * dispatch a pass of its own while it records). The first pass of a frame writes the start of the frame (0), every pass
 * writes its end to the same query (1), so the last one of the frame is left: the frame is the time from the start of
 * its first pass to the end of its last one, the gaps between its submits included. The pass asked for with
 * passWrites(true) writes its own start and end (2, 3) instead. Read back a few frames later: reading has the latest
 * times, and the frame index they are of.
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
  private static readonly QUERIES = 4;
  private static readonly POOL_SIZE = 3;
  private device!: GPUDevice;
  private querySet: GPUQuerySet | null = null;
  private resolveBuffer: GPUBuffer | null = null;
  private readBuffers: { buffer: GPUBuffer; busy: boolean }[] = [];
  //in the frame being recorded: no pass started yet, the timed pass ran, a pass started (else nothing to resolve)
  private firstPass = true;
  private timedPass = false;
  private framePasses = 0;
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
    const writes: GPUComputePassTimestampWrites = { querySet: this.querySet };
    if (timed && !this.firstPass) {
      writes.beginningOfPassWriteIndex = 2;
      writes.endOfPassWriteIndex = 3;
      this.timedPass = true;
    } else {
      if (this.firstPass) writes.beginningOfPassWriteIndex = 0;
      writes.endOfPassWriteIndex = 1;
    }
    this.firstPass = false;
    this.framePasses++;
    return writes;
  }

  /** After the last submit of a frame (Renderer.update): resolves its timestamps and reads them back. */
  public endFrame(): void {
    const passes = this.framePasses, timed = this.timedPass;
    this.firstPass = true;
    this.timedPass = false;
    this.framePasses = 0;
    if (!this.querySet || passes === 0) return;
    const slot = this.readBuffers.find(b => !b.busy);
    //the reads of the frames before are still waiting: this one isn't read
    if (!slot) return;
    const frame = ++this.frameIndex;
    const encoder = this.device.createCommandEncoder({ label: 'gpuFrameTimer' });
    encoder.resolveQuerySet(this.querySet, 0, GpuFrameTimer.QUERIES, this.resolveBuffer!, 0);
    encoder.copyBufferToBuffer(this.resolveBuffer!, 0, slot.buffer, 0, GpuFrameTimer.QUERIES * 8);
    this.device.queue.submit([encoder.finish()]);
    slot.busy = true;
    slot.buffer.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigInt64Array(slot.buffer.getMappedRange().slice(0));
      slot.buffer.unmap();
      slot.busy = false;
      const frameMs = Number(t[1] - t[0]) / 1e6;
      const passMs = timed ? Number(t[3] - t[2]) / 1e6 : -1;
      //a frame read back after a later one, or times that make no sense (a query of an earlier frame)
      if (this.reading && this.reading.frame > frame) return;
      if (!(frameMs > 0 && frameMs < 1000) || (timed && !(passMs >= 0 && passMs <= frameMs))) return;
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
