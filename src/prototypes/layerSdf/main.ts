import SdfBaker, { type Rect } from './SdfBaker';
import { CHANNELS, layerColor, loadTile, type TileData } from './tileData';

/*
Layer distance field prototype: the ground layers of one z14 tile (around the Dam, Amsterdam) top down, flat colors, no
terrain. Each half of the screen shows one of
- geometry: the triangles the renderer draws now (buildWorldTile, flat), 4x MSAA
- exact: the distance field baked at the screen resolution for the view, in floats: the shapes the textures stand for at
  an unlimited resolution (round line joins and caps, unlike the mitered ribbons of the geometry)
- texture: the distance field baked once for the whole tile at N x N, 8 channels in 2 rgba textures, the bits per value
  as set, sampled bilinear: what the renderer would sample
*/

const DAM: [number, number] = [52.37310, 4.89300];
// meters per pixel at the closest zoom of the app (CAMERA_DISTANCE_MIN, about 90 m) at 4K: 90 * 2 tan(.5) / 2036
const APP_CLOSEST_MPP = 90 * 2 * Math.tan(0.5) / 2036;
const GROUND: [number, number, number] = [0.5, 0.5, 0.5];

type Source = 'geometry' | 'exact' | 'texture';

const VIEW_UNIFORMS = /* wgsl */`
struct View {
  center : vec2<f32>,    // meters, tile frame
  mpp : f32,             // meters per pixel
  pad0 : f32,
  screen : vec2<f32>,    // pixels
  pad1 : vec2<f32>,
};
`;

const GEOMETRY = VIEW_UNIFORMS + /* wgsl */`
@group(0) @binding(0) var<uniform> view : View;
@group(0) @binding(1) var<uniform> color : vec4<f32>;
@vertex fn vs(@location(0) p : vec2<f32>) -> @builtin(position) vec4<f32> {
  let s = (p - view.center) / (view.mpp * view.screen * 0.5);
  return vec4<f32>(s, 0.0, 1.0);
}
@fragment fn fs() -> @location(0) vec4<f32> {
  return color;
}
`;

const FULLSCREEN = /* wgsl */`
@vertex fn vs(@builtin(vertex_index) vi : u32) -> @builtin(position) vec4<f32> {
  let p = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
  return vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0);
}
`;

const COMPOSITE = VIEW_UNIFORMS + FULLSCREEN + /* wgsl */`
struct Field {
  rect : vec4<f32>,      // x0, y0, x1, y1 meters
  size : vec2<f32>,      // texels
  spread : f32,
  grid : f32,
  colors : array<vec4<f32>, 8>,
  ground : vec4<f32>,
};
@group(0) @binding(0) var<uniform> view : View;
@group(0) @binding(1) var<uniform> field : Field;
@group(0) @binding(2) var texA : texture_2d<f32>;
@group(0) @binding(3) var texB : texture_2d<f32>;
@group(0) @binding(4) var samp : sampler;

@fragment fn fs(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
  let w = view.center + vec2<f32>(pos.x - view.screen.x * 0.5, view.screen.y * 0.5 - pos.y) * view.mpp;
  let uv = vec2<f32>((w.x - field.rect.x) / (field.rect.z - field.rect.x), (field.rect.w - w.y) / (field.rect.w - field.rect.y));
  let a = textureSampleLevel(texA, samp, uv, 0.0);
  let b = textureSampleLevel(texB, samp, uv, 0.0);
  let d0 = (vec4<f32>(a) - 0.5) * 2.0 * field.spread;
  let d1 = (vec4<f32>(b) - 0.5) * 2.0 * field.spread;
  let fw0 = max(fwidth(d0), vec4<f32>(1e-4));
  let fw1 = max(fwidth(d1), vec4<f32>(1e-4));
  let c0 = clamp(0.5 - d0 / fw0, vec4<f32>(0.0), vec4<f32>(1.0));
  let c1 = clamp(0.5 - d1 / fw1, vec4<f32>(0.0), vec4<f32>(1.0));
  // derivatives before any branch (uniform control flow)
  let t = uv * field.size;
  let px = fwidth(t);
  var col = field.ground.rgb;
  let inTile = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
  if (inTile) {
    for (var i = 0; i < 4; i++) { col = mix(col, field.colors[i].rgb, c0[i]); }
    for (var i = 0; i < 4; i++) { col = mix(col, field.colors[i + 4].rgb, c1[i]); }
    if (field.grid > 0.0) {
      // the texel grid (lines between the texel centers' cells), where texels are at least 8 pixels
      if (px.x < 0.125) {
        let f = abs(fract(t) - 0.5);
        let line = max(step(0.5 - px.x, f.x), step(0.5 - px.y, f.y));
        col = mix(col, vec3<f32>(1.0, 0.2, 0.2), line * 0.35);
        // the texel centers, the sample points
        let dc = length((fract(t) - 0.5) / px);
        col = mix(col, vec3<f32>(1.0, 1.0, 0.0), step(dc, 1.5) * 0.8);
      }
    }
  }
  return vec4<f32>(col, 1.0);
}
`;

const PRESENT = FULLSCREEN + /* wgsl */`
struct Present { mode : f32, split : f32, gain : f32, pad : f32 };
@group(0) @binding(0) var<uniform> present : Present;
@group(0) @binding(1) var left : texture_2d<f32>;
@group(0) @binding(2) var right : texture_2d<f32>;

@fragment fn fs(@builtin(position) pos : vec4<f32>) -> @location(0) vec4<f32> {
  let t = vec2<i32>(pos.xy);
  let l = textureLoad(left, t, 0).rgb;
  let r = textureLoad(right, t, 0).rgb;
  var col : vec3<f32>;
  if (present.mode < 0.5) {
    col = select(r, l, pos.x < present.split);
    if (abs(pos.x - present.split) < 1.0) { col = vec3<f32>(1.0, 1.0, 1.0); }
  } else if (present.mode < 1.5) {
    col = l;
  } else if (present.mode < 2.5) {
    col = r;
  } else {
    let base = dot(l, vec3<f32>(0.33)) * 0.35;
    let d = length(l - r) * present.gain;
    col = vec3<f32>(base) + vec3<f32>(d, d * 0.3, 0.0);
  }
  return vec4<f32>(col, 1.0);
}
`;

async function main(): Promise<void> {
  const status = document.getElementById('status')!;
  if (!navigator.gpu) { status.textContent = 'no WebGPU'; return; }
  const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
  const device = await adapter!.requestDevice({ requiredFeatures: adapter!.features.has('timestamp-query') ? ['timestamp-query'] : [], requiredLimits: { maxTextureDimension2D: Math.min(8192, adapter!.limits.maxTextureDimension2D) } });
  device.addEventListener('uncapturederror', (e) => console.error((e as GPUUncapturedErrorEvent).error.message));

  const canvas = document.getElementById('canvas') as HTMLCanvasElement;
  const context = canvas.getContext('webgpu')!;
  const canvasFormat = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format: canvasFormat, alphaMode: 'opaque' });

  status.textContent = 'loading the tile…';
  const data: TileData = await loadTile(DAM[0], DAM[1]);
  (window as unknown as { tileData: TileData }).tileData = data;
  const counts = data.channels.map((c, i) => `${CHANNELS[i].key}: ${c.fill.length / 6} tris, ${c.edges.length / 4} edges, ${c.lines.length / 5} segs`);
  console.log(`[layerSdf] tile 14/${data.tile.x}/${data.tile.y}, ${data.width.toFixed(1)} x ${data.height.toFixed(1)} m\n${counts.join('\n')}`);

  const tileBaker = new SdfBaker(device, data.channels);
  const exactBaker = new SdfBaker(device, data.channels);
  const tileRect: Rect = { x0: 0, y0: 0, x1: data.width, y1: data.height };

  // --- state ---
  const ui = {
    left: document.getElementById('left') as HTMLSelectElement,
    right: document.getElementById('right') as HTMLSelectElement,
    res: document.getElementById('res') as HTMLSelectElement,
    bits: document.getElementById('bits') as HTMLSelectElement,
    spread: document.getElementById('spread') as HTMLInputElement,
    mode: document.getElementById('mode') as HTMLSelectElement,
    grid: document.getElementById('grid') as HTMLInputElement,
    info: document.getElementById('info')!,
  };
  const params = new URLSearchParams(location.search);
  for (const k of ['left', 'right', 'res', 'bits', 'spread', 'mode'] as const) {
    const v = params.get(k);
    if (v !== null) (ui[k] as HTMLInputElement | HTMLSelectElement).value = v;
  }
  if (params.has('grid')) ui.grid.checked = params.get('grid') !== '0';
  const view = {
    center: [Number(params.get('x') ?? data.focus[0]), Number(params.get('y') ?? data.focus[1])] as [number, number],
    mpp: Number(params.get('mpp') ?? APP_CLOSEST_MPP),
  };
  let split = 0.5;
  let dirty = true;
  let tileDirty = true;
  let tileInfo = '';

  // --- resources ---
  const viewBuffer = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge' });

  const geomModule = device.createShaderModule({ code: GEOMETRY });
  const geomPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: geomModule, entryPoint: 'vs', buffers: [{ arrayStride: 8, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x2' }] }] },
    fragment: { module: geomModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
    multisample: { count: 4 },
  });
  const geomLayers = data.geometry.filter((g) => g.indices.length > 0).map((g) => {
    const vb = device.createBuffer({ size: g.vertices.byteLength, usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(vb, 0, g.vertices);
    const ib = device.createBuffer({ size: g.indices.byteLength, usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(ib, 0, g.indices);
    const cb = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    device.queue.writeBuffer(cb, 0, new Float32Array([...layerColor(g.key), 1]));
    const group = device.createBindGroup({
      layout: geomPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: viewBuffer } }, { binding: 1, resource: { buffer: cb } }],
    });
    return { vb, ib, count: g.indices.length, group };
  });

  const compModule = device.createShaderModule({ code: COMPOSITE });
  const compPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: compModule, entryPoint: 'vs' },
    fragment: { module: compModule, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
    primitive: { topology: 'triangle-list' },
  });
  const FIELD_FLOATS = 4 + 4 + 8 * 4 + 4;
  const fieldBuffers = [0, 1].map(() => device.createBuffer({ size: FIELD_FLOATS * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST }));
  const colors = CHANNELS.flatMap((c) => [...layerColor(c.layers[0]), 1]);

  const presentModule = device.createShaderModule({ code: PRESENT });
  const presentPipeline = device.createRenderPipeline({
    layout: 'auto',
    vertex: { module: presentModule, entryPoint: 'vs' },
    fragment: { module: presentModule, entryPoint: 'fs', targets: [{ format: canvasFormat }] },
    primitive: { topology: 'triangle-list' },
  });
  const presentBuffer = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });

  let sides: GPUTexture[] = [];
  let msaa: GPUTexture | null = null;
  const resize = () => {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.round(canvas.clientWidth * dpr)), h = Math.max(1, Math.round(canvas.clientHeight * dpr));
    if (w === canvas.width && h === canvas.height && sides.length) return;
    canvas.width = w;
    canvas.height = h;
    for (const t of sides) t.destroy();
    msaa?.destroy();
    sides = [0, 1].map(() => device.createTexture({ size: [w, h], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING }));
    msaa = device.createTexture({ size: [w, h], format: 'rgba8unorm', sampleCount: 4, usage: GPUTextureUsage.RENDER_ATTACHMENT });
    dirty = true;
  };

  const viewRect = (): Rect => {
    const hw = canvas.width * 0.5 * view.mpp, hh = canvas.height * 0.5 * view.mpp;
    return { x0: view.center[0] - hw, y0: view.center[1] - hh, x1: view.center[0] + hw, y1: view.center[1] + hh };
  };

  const bits = () => Number(ui.bits.value);
  const spread = () => Number(ui.spread.value);
  const res = () => Number(ui.res.value);

  const bakeTile = async () => {
    const t0 = performance.now();
    const gpu = await tileBaker.bake({ rect: tileRect, width: res(), height: res(), spread: spread(), bits: bits(), format: 'rgba8unorm' });
    const ms = performance.now() - t0;
    const texel = data.width / res();
    const mb = (res() * res() * 8) / (1 << 20);
    const mb4 = bits() === 4 ? ` (${(mb / 2).toFixed(0)} MB packed at 4 bit)` : '';
    tileInfo = `texture ${res()}² x 8 ch: ${(texel * 100).toFixed(0)} cm/texel, ${mb.toFixed(0)} MB at 8 bit${mb4}, bake ${gpu >= 0 ? `${gpu.toFixed(2)} ms GPU, ` : ''}${ms.toFixed(0)} ms wall`;
    dirty = true;
  };

  const renderSide = (encoder: GPUCommandEncoder, source: Source, target: GPUTexture, index: number) => {
    if (source === 'geometry') {
      const pass = encoder.beginRenderPass({
        colorAttachments: [{ view: msaa!.createView(), resolveTarget: target.createView(), loadOp: 'clear', storeOp: 'discard', clearValue: [...GROUND, 1] }],
      });
      pass.setPipeline(geomPipeline);
      for (const g of geomLayers) {
        pass.setBindGroup(0, g.group);
        pass.setVertexBuffer(0, g.vb);
        pass.setIndexBuffer(g.ib, 'uint32');
        pass.drawIndexed(g.count);
      }
      pass.end();
      return;
    }
    const exact = source === 'exact';
    const baker = exact ? exactBaker : tileBaker;
    const rect = exact ? viewRect() : tileRect;
    const size = exact ? [canvas.width, canvas.height] : [res(), res()];
    const s = exact ? 4 : spread();
    device.queue.writeBuffer(fieldBuffers[index], 0, new Float32Array([
      rect.x0, rect.y0, rect.x1, rect.y1, size[0], size[1], s, !exact && ui.grid.checked ? 1 : 0, ...colors, ...GROUND, 1,
    ]));
    const group = device.createBindGroup({
      layout: compPipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: viewBuffer } },
        { binding: 1, resource: { buffer: fieldBuffers[index] } },
        { binding: 2, resource: baker.outputs[0].createView() },
        { binding: 3, resource: baker.outputs[1].createView() },
        { binding: 4, resource: sampler },
      ],
    });
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: target.createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    pass.setPipeline(compPipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  };

  const frame = () => {
    requestAnimationFrame(frame);
    resize();
    if (tileDirty) { tileDirty = false; void bakeTile(); }
    if (!dirty || !tileBaker.outputs.length) return;
    dirty = false;
    const left = ui.left.value as Source, right = ui.right.value as Source;
    const modeIndex = ['split', 'left', 'right', 'diff'].indexOf(ui.mode.value);
    const used = modeIndex === 1 ? [left] : modeIndex === 2 ? [right] : [left, right];
    if (used.includes('exact')) exactBaker.bake({ rect: viewRect(), width: canvas.width, height: canvas.height, spread: 4, bits: 0, format: 'rgba16float' });

    device.queue.writeBuffer(viewBuffer, 0, new Float32Array([view.center[0], view.center[1], view.mpp, 0, canvas.width, canvas.height, 0, 0]));
    device.queue.writeBuffer(presentBuffer, 0, new Float32Array([modeIndex, split * canvas.width, 4, 0]));
    const encoder = device.createCommandEncoder();
    renderSide(encoder, left, sides[0], 0);
    renderSide(encoder, right, sides[1], 1);
    const group = device.createBindGroup({
      layout: presentPipeline.getBindGroupLayout(0),
      entries: [{ binding: 0, resource: { buffer: presentBuffer } }, { binding: 1, resource: sides[0].createView() }, { binding: 2, resource: sides[1].createView() }],
    });
    const pass = encoder.beginRenderPass({ colorAttachments: [{ view: context.getCurrentTexture().createView(), loadOp: 'clear', storeOp: 'store', clearValue: [0, 0, 0, 1] }] });
    pass.setPipeline(presentPipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    device.queue.submit([encoder.finish()]);

    const texel = data.width / res();
    const appDist = view.mpp / APP_CLOSEST_MPP * 90;
    ui.info.textContent = `${(view.mpp * 100).toFixed(1)} cm/px (app camera at 4K ≈ ${appDist.toFixed(0)} m), `
      + `${(texel / view.mpp).toFixed(1)} px/texel\n${tileInfo}`;
    const q = new URLSearchParams({
      left, right, res: ui.res.value, bits: ui.bits.value, spread: ui.spread.value, mode: ui.mode.value, grid: ui.grid.checked ? '1' : '0',
      x: view.center[0].toFixed(1), y: view.center[1].toFixed(1), mpp: view.mpp.toPrecision(3),
    });
    history.replaceState(null, '', `?${q}`);
  };

  // --- input ---
  for (const el of [ui.left, ui.right, ui.mode, ui.grid]) el.addEventListener('input', () => { dirty = true; });
  for (const el of [ui.res, ui.bits, ui.spread]) el.addEventListener('input', () => { tileDirty = true; });
  ui.bits.addEventListener('input', () => { ui.spread.value = bits() === 4 ? '2' : '4'; });
  const presets: Record<string, number> = { closest: APP_CLOSEST_MPP, m300: APP_CLOSEST_MPP * 300 / 90, m1000: APP_CLOSEST_MPP * 1000 / 90 };
  for (const [id, mpp] of Object.entries(presets)) {
    document.getElementById(id)!.addEventListener('click', () => { view.mpp = mpp; dirty = true; });
  }
  document.getElementById('dam')!.addEventListener('click', () => { view.center = [...data.focus]; dirty = true; });
  document.getElementById('tile')!.addEventListener('click', () => {
    view.center = [data.width / 2, data.height / 2];
    view.mpp = Math.max(data.width / canvas.width, data.height / canvas.height) * 1.02;
    dirty = true;
  });

  let drag: { x: number; y: number; split: boolean } | null = null;
  canvas.addEventListener('pointerdown', (e) => {
    const dpr = window.devicePixelRatio || 1;
    const onSplit = ui.mode.value === 'split' && Math.abs(e.offsetX * dpr - split * canvas.width) < 8 * dpr;
    drag = { x: e.clientX, y: e.clientY, split: onSplit };
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dpr = window.devicePixelRatio || 1;
    if (drag.split) {
      split = Math.min(Math.max(e.offsetX / canvas.clientWidth, 0), 1);
    } else {
      view.center[0] -= (e.clientX - drag.x) * dpr * view.mpp;
      view.center[1] += (e.clientY - drag.y) * dpr * view.mpp;
      drag.x = e.clientX;
      drag.y = e.clientY;
    }
    dirty = true;
  });
  canvas.addEventListener('pointerup', () => { drag = null; });
  canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    const dpr = window.devicePixelRatio || 1;
    const px = e.offsetX * dpr - canvas.width / 2, py = canvas.height / 2 - e.offsetY * dpr;
    const before = [view.center[0] + px * view.mpp, view.center[1] + py * view.mpp];
    view.mpp = Math.min(Math.max(view.mpp * Math.exp(e.deltaY * 0.0015), 0.002), 20);
    view.center = [before[0] - px * view.mpp, before[1] - py * view.mpp];
    dirty = true;
  }, { passive: false });
  window.addEventListener('keydown', (e) => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement) return;
    const modes: Record<string, string> = { '1': 'split', '2': 'left', '3': 'right', '4': 'diff' };
    if (modes[e.key]) { ui.mode.value = modes[e.key]; dirty = true; }
    // flip: hold space to see the other side full screen
    if (e.key === ' ' && !e.repeat) { e.preventDefault(); ui.mode.value = ui.mode.value === 'left' ? 'right' : 'left'; dirty = true; }
  });

  status.textContent = `tile 14/${data.tile.x}/${data.tile.y}`;
  requestAnimationFrame(frame);
}

void main();
