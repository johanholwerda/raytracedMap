import Renderer from 'webGPU-framework/renderer/render/Renderer';
import ComputeShader from 'webGPU-framework/renderer/material/ComputeShader';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import { isMobile } from 'webGPU-framework/renderer/utils/Browser';
import DebugText, { DebugColor, DebugTextLine } from './DebugText';
import debugColors from './debugColors.wgsl?raw';
import lightmapDebugRecord from './lightmapDebugRecord.wgsl?raw';
import lightmapDebugGraph from './lightmapDebugGraph.wgsl?raw';

//the frames the graphs show, a bar each, and the words per frame in history (STRIDE of lightmapDebugRecord.wgsl)
const FRAME_COUNT = 512;
const HISTORY_STRIDE = 10;
//the frames the numbers of the text are the mean of
const MEAN_FRAMES = 30;
//the size of the graphs and the distance of the panel to the left and the bottom of the screen, in CSS pixels. Above
//the attribution of MapWorldUI, and on a phone above its button bar, which spans the screen there
const WIDTH = 512;
const RAYS_HEIGHT = 96;
const CELLS_HEIGHT = 64;
const GAP = 4;
const MARGIN_LEFT = 8;
const MARGIN_BOTTOM = isMobile() ? 100 : 32;

//the numbers of the text in the values buffer, written by lightmapDebugRecord.wgsl (V_*). _PCT: of the cells of the
//screen, in tenths of a percent
const VALUE = {
  TILES: 0, TILES_PCT: 1, CELLS: 2,
  SKY: 3, SKY_PCT: 4, NO_ROOM: 5, NO_ROOM_PCT: 6, RESOLVED: 7, RESOLVED_PCT: 8, LOST: 9, LOST_PCT: 10,
  CAPPED: 11, CAPPED_PCT: 12, TRACED: 13, TRACED_PCT: 14, BID: 15, BID_PCT: 16,
  TRACED_OF_BID: 17, WON_OF_BID: 18, TRACED_OF_WON: 19, NOISY: 20, NOISY_PCT: 21,
  RAYS_K: 22, TRACED_RAYS_K: 23, FRAMES: 24,
};
const VALUE_COUNT = 32;

/** What the CPU knows of the lightmap for the text of the panel, see LightmapDebugPanel.draw. */
export type LightmapDebugInfo = {
  size: number;
  tileSlots: number;
  //the lightmap updated in this frame, and its state (see VirtualLightmap.converging and settling)
  updating: boolean;
  converging: boolean;
  settling: boolean;
  //the paths per cell of the last update, and the base of the param (see VirtualLightmap.getSampleCount)
  sampleCount: number;
  baseSampleCount: number;
  //the cap of the rays per frame, in thousands
  traceSamplesMaxK: number;
  convergedPaths: number;
  //the cells of the screen and their size in pixels
  screenCells: number;
  cellSize: number;
  cityTiles: number;
  cityBytes: number;
  cityCapacityBytes: number;
};

/*
The debug panel of the virtual lightmap (its rayGraph param), in the bottom left of the screen: text over 2 graphs of
the last FRAME_COUNT frames.
-the cells of the screen per frame, stacked by what they did (the colors of the text): traced, won their bid but over
 the cap (capped), lost their bid to another cell on the same texel, on a resolved texel, no room in the lightmap, sky.
 Counted on the GPU by stats_main of updateVirtualLightmap.wgsl, a pass the lightmap dispatches only while the panel is
 on (see VirtualLightmap.update)
-the rays per frame, asked for (green) and traced (dark green), and the cap (red)
-the text: the means of the last MEAN_FRAMES updates and the tiles of the lightmap in use, and what the CPU knows
None of the counts are read back: lightmapDebugRecord.wgsl copies them into a ring (history) and works out the numbers
of the text (values), the graphs and the text read those on the GPU. Every frame the panel is drawn in gets a bar, empty
when the lightmap didn't update (see record). After a frame without a draw (the panel off, another draw path) the
graphs start empty. Made when the panel is first on: off it costs nothing.
 */
export default class LightmapDebugPanel {
  private renderer: Renderer;
  private historyBuffer: GPUBuffer;
  private valuesBuffer: GPUBuffer;
  private recordShader: ComputeShader;
  private material: VertexFragmentShader;
  private text: DebugText;
  private readonly canvasSize = new Vector2();
  private head = 0;
  //the frame number of the slot at head
  private frame = -2;
  //record was called in this frame
  private recorded = false;
  private tileSlots = 0;

  constructor(renderer: Renderer, traceArgsBuffer: GPUBuffer, tileCountBuffer: GPUBuffer) {
    this.renderer = renderer;
    this.historyBuffer = renderer.createBuffer(FRAME_COUNT * HISTORY_STRIDE * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.valuesBuffer = renderer.createBuffer(VALUE_COUNT * 4, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
    this.recordShader = new ComputeShader(renderer, 'lightmapDebugRecord', lightmapDebugRecord);
    this.recordShader.setBuffer('traceArgs', traceArgsBuffer);
    this.recordShader.setBuffer('tileCount', tileCountBuffer);
    this.recordShader.setBuffer('history', this.historyBuffer);
    this.recordShader.setBuffer('values', this.valuesBuffer);
    this.recordShader.setFloat('meanFrames', MEAN_FRAMES);
    this.material = new VertexFragmentShader(renderer, 'lightmapDebugGraph', lightmapDebugGraph, { includes: [debugColors] });
    this.material.depthWriteEnabled = false;
    this.material.depthCompare = 'always';
    //the triangles of the rect turn clockwise on the screen
    this.material.cullMode = 'none';
    this.material.setAlphaBlending();
    this.material.setBuffer('history', this.historyBuffer);
    this.text = new DebugText(renderer);
    this.text.setValues(this.valuesBuffer);
  }

  //the slot of this frame: the next one, or the first one of empty graphs after a gap
  private startFrame(): void {
    const frame = this.renderer.time.frameNumber;
    if (frame === this.frame) return;
    if (frame === this.frame + 1) {
      this.head = (this.head + 1) % FRAME_COUNT;
    } else {
      this.renderer.clearBuffer(this.historyBuffer);
      this.head = 0;
    }
    this.frame = frame;
    this.recorded = false;
  }

  private dispatchRecord(wantedIndex: number, sampleCount: number, traceCellsMax: number, counted: boolean): void {
    this.recordShader.setFloat('head', this.head);
    this.recordShader.setFloat('wantedIndex', wantedIndex);
    this.recordShader.setFloat('sampleCount', sampleCount);
    this.recordShader.setFloat('traceCellsMax', traceCellsMax);
    this.recordShader.setFloat('counted', counted ? 1 : 0);
    this.recordShader.setFloat('tileSlots', this.tileSlots);
    this.renderer.dispatchCompute(this.recordShader);
  }

  /**
   * The counts of this frame, after the update of the lightmap: traceArgs[wantedIndex] (the cells that won a bid),
   * traceArgs[3] up to traceCellsMax (the ones that traced), the paths per cell of this frame, and whether the stats pass
   * counted the cells into traceArgs[8..11] (counted, false while its pipeline is made).
   */
  public record(wantedIndex: number, sampleCount: number, traceCellsMax: number, counted: boolean, tileSlots: number): void {
    this.startFrame();
    this.tileSlots = tileSlots;
    this.dispatchRecord(wantedIndex, sampleCount, traceCellsMax, counted);
    this.recorded = true;
  }

  //the text: what the CPU knows as text, the counts as numbers of values
  private getLines(info: LightmapDebugInfo): DebugTextLine[] {
    const { Text, Dim, Green, Orange, Yellow, Blue, Red, Cyan } = DebugColor;
    const mb = (bytes: number) => (bytes / 1048576).toFixed(1);
    const state = !info.converging ? 'converged' : info.settling ? 'settling' : 'converging';
    const count = (label: string, value: number, color: DebugColor) =>
      new DebugTextLine().text(`  ${label}`, color).pad(14).number(value, 7, false, color).text(' ').percent(value + 1, color);
    return [
      new DebugTextLine().text('VIRTUAL LIGHTMAP', Cyan).text(`  ${info.size} x ${info.size}  `, Dim)
        .text(state, info.converging ? Yellow : Green).text(info.updating ? ', updating' : ', idle', Dim),
      new DebugTextLine().text('tiles', Dim).pad(14).number(VALUE.TILES, 7).text(' ').percent(VALUE.TILES_PCT)
        .text(` of ${info.tileSlots} slots`, Dim),
      new DebugTextLine().text('city', Dim).pad(14).text(`${info.cityTiles} tiles, ${mb(info.cityBytes)} of ${mb(info.cityCapacityBytes)} MB`),
      new DebugTextLine().text('rays', Dim).pad(14).number(VALUE.TRACED_RAYS_K, 6).text('k traced of').number(VALUE.RAYS_K, 6).text('k asked')
        .text(`, ${info.traceSamplesMaxK}k max`, Dim),
      new DebugTextLine().text('paths', Dim).pad(14).text(`${info.sampleCount} per cell`).text(` (sampleCount ${info.baseSampleCount}, more in the tail)`, Dim),
      new DebugTextLine().text('screen cells', Dim).pad(14).number(VALUE.CELLS, 7).text(`  of ${info.cellSize} px, mean of`, Dim)
        .number(VALUE.FRAMES, 3, false, Dim).text(' frames', Dim),
      count('traced', VALUE.TRACED, Green),
      count('capped', VALUE.CAPPED, Orange),
      count('lost bid', VALUE.LOST, Yellow),
      count('resolved', VALUE.RESOLVED, Blue),
      count('no room', VALUE.NO_ROOM, Red),
      count('sky', VALUE.SKY, Dim),
      new DebugTextLine().text('contributed', Dim).pad(14).percent(VALUE.TRACED_OF_BID, Green).text(' of the', Dim)
        .number(VALUE.BID, 7).text(' bids', Dim),
      new DebugTextLine().text('  won', Dim).pad(14).percent(VALUE.WON_OF_BID, Yellow).text(' of bids, then', Dim)
        .percent(VALUE.TRACED_OF_WON, Orange).text(' under the cap', Dim),
      new DebugTextLine().text('noisy', Dim).pad(14).number(VALUE.NOISY, 7).text(' ').percent(VALUE.NOISY_PCT)
        .text(` under ${info.convergedPaths} paths`, Dim),
      new DebugTextLine().text('graphs: cells per frame as above, rays asked / traced / max', Dim),
    ];
  }

  /**
   * Over the screen, after everything else of the frame. raysMax: the rays at the top of the graph, raysLimit: the cap
   * of the rays per frame, a red line when it is below raysMax.
   */
  public draw(info: LightmapDebugInfo, raysMax: number, raysLimit: number): void {
    this.startFrame();
    //the lightmap didn't update this frame
    if (!this.recorded) {
      this.tileSlots = info.tileSlots;
      this.dispatchRecord(4, 0, 0, false);
    }

    const canvas = this.renderer.canvas;
    const ratio = this.renderer.canvasManager.pixelRatio;
    const left = MARGIN_LEFT * ratio;
    const width = Math.max(1, Math.min(WIDTH * ratio, canvas.width - 2 * left));
    const raysHeight = Math.max(1, Math.min(RAYS_HEIGHT * ratio, canvas.height / 4));
    const cellsHeight = Math.max(1, Math.min(CELLS_HEIGHT * ratio, canvas.height / 6));
    const gap = GAP * ratio;
    const raysTop = Math.max(0, canvas.height - MARGIN_BOTTOM * ratio - raysHeight);
    const cellsTop = Math.max(0, raysTop - gap - cellsHeight);
    this.material.setVector2('canvasSize', this.canvasSize.setValues(canvas.width, canvas.height));
    this.material.setFloat('head', this.head);
    this.material.setFloat('raysMax', Math.max(raysMax, 1));
    this.material.setFloat('raysLimit', raysLimit < raysMax ? raysLimit : 0);
    this.material.setFloat('lineWidth', Math.max(1, Math.round(ratio)));
    this.renderer.startRenderPass(null, { colorClear: false, depthClear: false }, 0, 'lightmapDebugPanel');
    this.material.setUniform('rect', [left, raysTop, width, raysHeight]);
    this.material.setFloat('graph', 0);
    this.renderer.drawVertices(6, this.material);
    this.material.setUniform('rect', [left, cellsTop, width, cellsHeight]);
    this.material.setFloat('graph', 1);
    this.renderer.drawVertices(6, this.material);

    this.text.setLines(this.getLines(info));
    this.text.draw(left, Math.max(0, cellsTop - gap - this.text.height));
  }

  public destruct(): void {
    this.historyBuffer.destroy();
    this.valuesBuffer.destroy();
    this.text.destruct();
  }
}
