import type { ChannelShapes } from './tileData';

/** A rectangle in the tile frame (meters, y north). */
export type Rect = { x0: number; y0: number; x1: number; y1: number };

export type BakeSettings = {
  rect: Rect;
  width: number;
  height: number;
  /** The distance range stored, in texels: +-spread maps to 0..1. */
  spread: number;
  /** 0: as is (the float reference), else the values are rounded to this many bits. */
  bits: number;
  format: 'rgba8unorm' | 'rgba16float';
};

/*
The bake, per channel, into 2 scratch textures of the output size, in texel space (x east, y down from the north edge):
1. mask (r8unorm): the polygons filled, rasterized at the texel centers: the sign.
2. dist (rg16float), min blended: r the distance to the nearest polygon edge, g the distance to the nearest line center
   minus its half width (signed). An edge where the mask is inside on both sides (the shared edge of 2 polygons of the
   channel) is skipped: its union has no boundary there.
3. resolve: d = min(inside ? -r : r, g), clamped to +-spread, 0.5 + 0.5 * d / spread, rounded to the bits, into the
   channel of output texture c / 4.
*/
const COMMON = /* wgsl */`
struct Bake {
  origin : vec2<f32>,  // the north west corner of the rect, meters
  texel : vec2<f32>,   // meters per texel
  size : vec2<f32>,    // texels
  spread : f32,
  bits : f32,
};
@group(0) @binding(0) var<uniform> bake : Bake;

fn toTexel(p : vec2<f32>) -> vec2<f32> {
  return vec2<f32>(p.x - bake.origin.x, bake.origin.y - p.y) / bake.texel;
}
fn toClip(t : vec2<f32>) -> vec4<f32> {
  return vec4<f32>(t.x / bake.size.x * 2.0 - 1.0, 1.0 - t.y / bake.size.y * 2.0, 0.0, 1.0);
}
`;

const FILL = COMMON + /* wgsl */`
@vertex fn vs(@location(0) p : vec2<f32>) -> @builtin(position) vec4<f32> {
  return toClip(toTexel(p));
}
@fragment fn fs() -> @location(0) vec4<f32> {
  return vec4<f32>(1.0);
}
`;

// a quad around segment a-b, r texels out: 6 vertices per instance
const SEGMENT = COMMON + /* wgsl */`
@group(0) @binding(1) var mask : texture_2d<f32>;
// false for the polygon edges: they have no width (their attribute 1 is not a width)
override HAS_WIDTH : bool = true;

struct Out {
  @builtin(position) position : vec4<f32>,
  @location(0) @interpolate(flat) a : vec2<f32>,
  @location(1) @interpolate(flat) b : vec2<f32>,
  @location(2) @interpolate(flat) halfWidth : f32,
};

@vertex fn vs(@builtin(vertex_index) vi : u32, @location(0) seg : vec4<f32>, @location(1) halfWidthM : f32) -> Out {
  let a = toTexel(seg.xy);
  let b = toTexel(seg.zw);
  let hw = select(0.0, halfWidthM / bake.texel.x, HAS_WIDTH);
  var dir = b - a;
  let len = length(dir);
  dir = select(vec2<f32>(1.0, 0.0), dir / len, len > 1e-6);
  let nrm = vec2<f32>(-dir.y, dir.x);
  let r = hw + bake.spread + 1.5;
  var corners = array<vec2<f32>, 6>(vec2(-1.0, -1.0), vec2(1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, -1.0), vec2(1.0, 1.0), vec2(-1.0, 1.0));
  let c = corners[vi];
  let base = select(a - dir * r, b + dir * r, c.x > 0.0);
  var out : Out;
  out.position = toClip(base + nrm * r * c.y);
  out.a = a;
  out.b = b;
  out.halfWidth = hw;
  return out;
}

fn closest(p : vec2<f32>, a : vec2<f32>, b : vec2<f32>) -> vec2<f32> {
  let ba = b - a;
  let h = clamp(dot(p - a, ba) / max(dot(ba, ba), 1e-12), 0.0, 1.0);
  return a + ba * h;
}

fn inside(t : vec2<f32>) -> bool {
  let s = vec2<i32>(bake.size) - 1;
  return textureLoad(mask, clamp(vec2<i32>(floor(t)), vec2<i32>(0), s), 0).r > 0.5;
}

@fragment fn fsEdge(in : Out) -> @location(0) vec4<f32> {
  let p = in.position.xy;
  let q = closest(p, in.a, in.b);
  let ba = in.b - in.a;
  let n = vec2<f32>(-ba.y, ba.x) / max(length(ba), 1e-6);
  if (inside(q + n * 0.75) && inside(q - n * 0.75)) { discard; }
  return vec4<f32>(length(p - q), 0.0, 0.0, 0.0);
}

@fragment fn fsLine(in : Out) -> @location(0) vec4<f32> {
  let p = in.position.xy;
  return vec4<f32>(0.0, length(p - closest(p, in.a, in.b)) - in.halfWidth, 0.0, 0.0);
}
`;

const RESOLVE = COMMON + /* wgsl */`
@group(0) @binding(1) var mask : texture_2d<f32>;
@group(0) @binding(2) var dist : texture_2d<f32>;

@vertex fn vs(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment fn fs(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
  let t = vec2<i32>(pos.xy);
  let dd = textureLoad(dist, t, 0).rg;
  let polygon = select(dd.r, -dd.r, textureLoad(mask, t, 0).r > 0.5);
  let d = clamp(min(polygon, dd.g), -bake.spread, bake.spread);
  var v = 0.5 + 0.5 * d / bake.spread;
  if (bake.bits > 0.0) {
    let levels = exp2(bake.bits) - 1.0;
    v = round(v * levels) / levels;
  }
  return vec4<f32>(v);
}
`;

type ChannelBuffers = { fill: GPUBuffer | null; fillCount: number; edges: GPUBuffer | null; edgeCount: number; lines: GPUBuffer | null; lineCount: number };

const BIG = 60000;

/** Bakes the channel shapes into 2 rgba textures of signed distances, for any rect and size (see BakeSettings). */
export default class SdfBaker {
  private readonly uniforms: GPUBuffer;
  private readonly channels: ChannelBuffers[];
  private fillPipeline: GPURenderPipeline;
  private edgePipeline: GPURenderPipeline;
  private linePipeline: GPURenderPipeline;
  private resolvePipelines = new Map<string, GPURenderPipeline>();
  private resolveModule: GPUShaderModule;
  private scratchSize = '';
  private mask!: GPUTexture;
  private dist!: GPUTexture;
  private outputKey = '';
  public outputs: GPUTexture[] = [];
  // GPU time of a bake, with the timestamp-query feature: the first pass starts it, the last ends it
  private querySet: GPUQuerySet | null = null;
  private queryResolve: GPUBuffer | null = null;
  private queryRead: GPUBuffer | null = null;
  private queryBusy = false;

  constructor(private readonly device: GPUDevice, shapes: ChannelShapes[]) {
    if (device.features.has('timestamp-query')) {
      this.querySet = device.createQuerySet({ type: 'timestamp', count: 2 });
      this.queryResolve = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
      this.queryRead = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    }
    this.uniforms = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    const upload = (data: Float32Array<ArrayBuffer>): GPUBuffer | null => {
      if (data.length === 0) return null;
      const b = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
      device.queue.writeBuffer(b, 0, data);
      return b;
    };
    this.channels = shapes.map((s) => ({
      fill: upload(s.fill), fillCount: s.fill.length / 2,
      edges: upload(s.edges), edgeCount: s.edges.length / 4,
      lines: upload(s.lines), lineCount: s.lines.length / 5,
    }));

    const fill = device.createShaderModule({ code: FILL });
    this.fillPipeline = device.createRenderPipeline({
      layout: 'auto',
      vertex: { module: fill, entryPoint: 'vs', buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }] },
      fragment: { module: fill, entryPoint: 'fs', targets: [{ format: 'r8unorm' }] },
      primitive: { topology: 'triangle-list' },
    });
    const segment = device.createShaderModule({ code: SEGMENT });
    const min: GPUBlendState = {
      color: { operation: 'min', srcFactor: 'one', dstFactor: 'one' },
      alpha: { operation: 'min', srcFactor: 'one', dstFactor: 'one' },
    };
    const segmentPipeline = (entryPoint: string, stride: number, writeMask: number) => device.createRenderPipeline({
      layout: 'auto',
      vertex: {
        module: segment, entryPoint: 'vs', constants: { HAS_WIDTH: stride === 20 ? 1 : 0 }, buffers: [{
          arrayStride: stride, stepMode: 'instance', attributes: [
            { shaderLocation: 0, offset: 0, format: 'float32x4' },
            { shaderLocation: 1, offset: stride === 20 ? 16 : 0, format: 'float32' },
          ],
        }],
      },
      fragment: { module: segment, entryPoint, targets: [{ format: 'rg16float', blend: min, writeMask }] },
      primitive: { topology: 'triangle-list' },
    });
    // the edges have no width: their attribute 1 reads ax, HAS_WIDTH ignores it
    this.edgePipeline = segmentPipeline('fsEdge', 16, GPUColorWrite.RED);
    this.linePipeline = segmentPipeline('fsLine', 20, GPUColorWrite.GREEN);
    this.resolveModule = device.createShaderModule({ code: RESOLVE });
  }

  private resolvePipeline(format: GPUTextureFormat, writeMask: number): GPURenderPipeline {
    const key = `${format}/${writeMask}`;
    let p = this.resolvePipelines.get(key);
    if (!p) {
      p = this.device.createRenderPipeline({
        layout: 'auto',
        vertex: { module: this.resolveModule, entryPoint: 'vs' },
        fragment: { module: this.resolveModule, entryPoint: 'fs', targets: [{ format, writeMask }] },
        primitive: { topology: 'triangle-list' },
      });
      this.resolvePipelines.set(key, p);
    }
    return p;
  }

  private ensureTextures(s: BakeSettings): void {
    const size = `${s.width}x${s.height}`;
    if (size !== this.scratchSize) {
      this.mask?.destroy();
      this.dist?.destroy();
      const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
      this.mask = this.device.createTexture({ size: [s.width, s.height], format: 'r8unorm', usage });
      this.dist = this.device.createTexture({ size: [s.width, s.height], format: 'rg16float', usage });
      this.scratchSize = size;
    }
    const key = `${size}/${s.format}`;
    if (key !== this.outputKey) {
      for (const t of this.outputs) t.destroy();
      this.outputs = [0, 1].map(() => this.device.createTexture({
        size: [s.width, s.height], format: s.format,
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      }));
      this.outputKey = key;
    }
  }

  /**
   * Records the bake of all channels. The outputs hold the result once the queue has run it. Resolves to the GPU time
   * of the bake in ms (timestamp-query), or -1 without the feature or while the previous reading is still mapped.
   */
  public bake(s: BakeSettings): Promise<number> {
    const device = this.device;
    this.ensureTextures(s);
    const texelX = (s.rect.x1 - s.rect.x0) / s.width, texelY = (s.rect.y1 - s.rect.y0) / s.height;
    device.queue.writeBuffer(this.uniforms, 0, new Float32Array([s.rect.x0, s.rect.y1, texelX, texelY, s.width, s.height, s.spread, s.bits]));

    const fillGroup = device.createBindGroup({ layout: this.fillPipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: this.uniforms } }] });
    const maskView = this.mask.createView();
    const distView = this.dist.createView();
    const edgeGroup = device.createBindGroup({
      layout: this.edgePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.uniforms } }, { binding: 1, resource: maskView }],
    });
    const lineGroup = device.createBindGroup({
      layout: this.linePipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: this.uniforms } }],
    });

    const encoder = device.createCommandEncoder();
    for (let c = 0; c < this.channels.length; c++) {
      const ch = this.channels[c];
      const timed = this.querySet && !this.queryBusy;
      let pass = encoder.beginRenderPass({
        colorAttachments: [{ view: maskView, loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 0] }],
        timestampWrites: timed && c === 0 ? { querySet: this.querySet!, beginningOfPassWriteIndex: 0 } : undefined,
      });
      if (ch.fill) {
        pass.setPipeline(this.fillPipeline);
        pass.setBindGroup(0, fillGroup);
        pass.setVertexBuffer(0, ch.fill);
        pass.draw(ch.fillCount);
      }
      pass.end();

      pass = encoder.beginRenderPass({ colorAttachments: [{ view: distView, loadOp: 'clear', storeOp: 'store', clearValue: [BIG, BIG, 0, 0] }] });
      if (ch.edges) {
        pass.setPipeline(this.edgePipeline);
        pass.setBindGroup(0, edgeGroup);
        pass.setVertexBuffer(0, ch.edges);
        pass.draw(6, ch.edgeCount);
      }
      if (ch.lines) {
        pass.setPipeline(this.linePipeline);
        pass.setBindGroup(0, lineGroup);
        pass.setVertexBuffer(0, ch.lines);
        pass.draw(6, ch.lineCount);
      }
      pass.end();

      const pipeline = this.resolvePipeline(s.format, 1 << (c % 4));
      const resolveGroup = device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{ binding: 0, resource: { buffer: this.uniforms } }, { binding: 1, resource: maskView }, { binding: 2, resource: distView }],
      });
      pass = encoder.beginRenderPass({
        colorAttachments: [{ view: this.outputs[c >> 2].createView(), loadOp: c % 4 === 0 ? 'clear' : 'load', storeOp: 'store', clearValue: [1, 1, 1, 1] }],
        timestampWrites: timed && c === this.channels.length - 1 ? { querySet: this.querySet!, endOfPassWriteIndex: 1 } : undefined,
      });
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, resolveGroup);
      pass.draw(3);
      pass.end();
    }
    const timed = this.querySet && !this.queryBusy;
    if (timed) {
      encoder.resolveQuerySet(this.querySet!, 0, 2, this.queryResolve!, 0);
      encoder.copyBufferToBuffer(this.queryResolve!, 0, this.queryRead!, 0, 16);
    }
    device.queue.submit([encoder.finish()]);
    if (!timed) return Promise.resolve(-1);
    this.queryBusy = true;
    const read = this.queryRead!;
    return read.mapAsync(GPUMapMode.READ).then(() => {
      const t = new BigUint64Array(read.getMappedRange());
      const ms = Number(t[1] - t[0]) / 1e6;
      read.unmap();
      this.queryBusy = false;
      return ms;
    });
  }
}
