import Renderer from 'webGPU-framework/renderer/render/Renderer';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Texture2D from 'webGPU-framework/renderer/texture/Texture2D';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import debugColors from './debugColors.wgsl?raw';
import debugText from './debugText.wgsl?raw';

/** The colors of the debug text and graphs, see getDebugColor of debugColors.wgsl. */
export enum DebugColor {
  Text,
  Dim,
  Green,
  Orange,
  Yellow,
  Blue,
  Red,
  Cyan,
}

//the font size in CSS pixels, the line height in font sizes, and the glyphs per row of the atlas (ATLAS_COLUMNS of
//debugText.wgsl). The atlas has ASCII 32 to 126
const FONT_SIZE = 12;
const LINE_HEIGHT = 1.25;
const ATLAS_COLUMNS = 16;
const FIRST_CHAR = 32;
const LAST_CHAR = 126;
//of the bits of a code, see debugText.wgsl
const FLAG_NUMBER = 0x800;
const FLAG_DECIMAL = 0x10000000;
//the most values a number can index, and the widest field
const VALUES_MAX = 256;
const WIDTH_MAX = 15;

/**
 * A line of a DebugText: text, and numbers that are in a GPU buffer (the values of the DebugText), which the shader
 * formats where the line has them. Made fresh for every change, see DebugText.setLines.
 */
export class DebugTextLine {
  public readonly codes: number[] = [];

  /** Characters outside ASCII 32 to 126 show as a space. */
  public text(text: string, color: DebugColor = DebugColor.Text): this {
    for (let i = 0; i < text.length; i++) {
      const c = text.charCodeAt(i);
      this.codes.push((c >= FIRST_CHAR && c <= LAST_CHAR ? c : FIRST_CHAR) | (color << 8));
    }
    return this;
  }

  /**
   * The number at index of the values, right aligned in width characters (# in each when it doesn't fit). decimal: the
   * value is in tenths, shown with 1 decimal.
   */
  public number(index: number, width: number, decimal = false, color: DebugColor = DebugColor.Text): this {
    if (index < 0 || index >= VALUES_MAX || width < 1 || width > WIDTH_MAX) throw new Error(`[DebugText] no number ${index} of width ${width}`);
    for (let place = 0; place < width; place++) {
      this.codes.push(FLAG_NUMBER | (color << 8) | (index << 12) | (width << 20) | (place << 24) | (decimal ? FLAG_DECIMAL : 0));
    }
    return this;
  }

  /** A number in tenths, as a percentage: 5 characters and a %. */
  public percent(index: number, color: DebugColor = DebugColor.Text): this {
    return this.number(index, 5, true, color).text('%', color);
  }

  /** Spaces up to column. */
  public pad(column: number): this {
    while (this.codes.length < column) this.codes.push(FIRST_CHAR);
    return this;
  }
}

/*
A block of text over the screen, drawn on the GPU (debugText.wgsl) with a glyph atlas that Canvas2D draws in a
monospace font, at the pixel ratio of the canvas so a glyph is drawn pixel for pixel. Its numbers can be in a GPU buffer
(setValues): a debug view of what the GPU counts needs no readback. The characters go to the GPU only when they change.
Made when its debug view is first on, nothing of it runs before.
 */
export default class DebugText {
  private renderer: Renderer;
  private material: VertexFragmentShader;
  private codesBuffer: GPUBuffer | null = null;
  private codes = new Uint32Array(0);
  //bound while there are no values
  private emptyValues: GPUBuffer;
  private font: Texture2D | null = null;
  private fontRatio = 0;
  private readonly glyphSize = new Vector2();
  private readonly canvasSize = new Vector2();
  private columns = 0;
  private rows = 0;

  constructor(renderer: Renderer) {
    this.renderer = renderer;
    this.material = new VertexFragmentShader(renderer, 'debugText', debugText, { includes: [debugColors] });
    this.material.depthWriteEnabled = false;
    this.material.depthCompare = 'always';
    //the triangles of the rect turn clockwise on the screen
    this.material.cullMode = 'none';
    this.material.setAlphaBlending();
    this.emptyValues = renderer.createBuffer(16, GPUBufferUsage.STORAGE);
    this.material.setBuffer('values', this.emptyValues);
  }

  /** The buffer of u32 the numbers of the lines index, see DebugTextLine.number. */
  public setValues(buffer: GPUBuffer): void {
    this.material.setBuffer('values', buffer);
  }

  /** The text, a line each. Sent to the GPU when it changed. */
  public setLines(lines: DebugTextLine[]): void {
    const columns = Math.max(1, ...lines.map(l => l.codes.length));
    const rows = Math.max(1, lines.length);
    if (columns !== this.columns || rows !== this.rows) {
      this.columns = columns;
      this.rows = rows;
      this.codes = new Uint32Array(columns * rows);
    }
    const codes = new Uint32Array(columns * rows).fill(FIRST_CHAR);
    lines.forEach((line, row) => codes.set(line.codes, row * columns));
    if (this.codesBuffer && codes.length === this.codes.length && codes.every((c, i) => c === this.codes[i])) return;
    this.codes = codes;
    if (!this.codesBuffer || this.codesBuffer.size < codes.byteLength) {
      this.codesBuffer?.destroy();
      this.codesBuffer = this.renderer.createBuffer(codes.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
      this.material.setBuffer('codes', this.codesBuffer);
    }
    this.renderer.writeBuffer(this.codesBuffer, codes);
  }

  private get ratio(): number {
    return this.renderer.canvasManager.pixelRatio;
  }

  /** The padding around the text, in canvas pixels. */
  private get padding(): number {
    return Math.round(4 * this.ratio);
  }

  /** The size of the block in canvas pixels, the padding around the text included. */
  public get width(): number {
    this.updateFont();
    return this.columns * this.glyphSize.x + 2 * this.padding;
  }

  public get height(): number {
    this.updateFont();
    return this.rows * this.glyphSize.y + 2 * this.padding;
  }

  //the glyph atlas at the pixel ratio of the canvas, again when that changes
  private updateFont(): void {
    const ratio = this.ratio;
    if (this.font && ratio === this.fontRatio) return;
    this.fontRatio = ratio;
    const size = Math.max(6, Math.round(FONT_SIZE * ratio));
    const font = `${size}px ui-monospace, SFMono-Regular, Menlo, Consolas, monospace`;
    const canvas = document.createElement('canvas');
    let context = canvas.getContext('2d')!;
    context.font = font;
    const glyphWidth = Math.ceil(context.measureText('M').width);
    const glyphHeight = Math.ceil(size * LINE_HEIGHT);
    canvas.width = glyphWidth * ATLAS_COLUMNS;
    canvas.height = glyphHeight * Math.ceil((LAST_CHAR - FIRST_CHAR + 1) / ATLAS_COLUMNS);
    //a resize resets the context
    context = canvas.getContext('2d')!;
    context.font = font;
    context.fillStyle = '#fff';
    context.textBaseline = 'middle';
    for (let c = FIRST_CHAR; c <= LAST_CHAR; c++) {
      const i = c - FIRST_CHAR;
      const x = (i % ATLAS_COLUMNS) * glyphWidth;
      const y = Math.floor(i / ATLAS_COLUMNS) * glyphHeight;
      context.fillText(String.fromCharCode(c), x, y + glyphHeight / 2);
    }
    this.font?.destruct();
    this.font = new Texture2D(this.renderer, canvas.width, canvas.height);
    this.font.setImage(canvas);
    this.material.setTexture('fontTexture', this.font);
    this.glyphSize.setValues(glyphWidth, glyphHeight);
  }

  /** Over the screen, its top left at left, top in canvas pixels. After the lines were set. */
  public draw(left: number, top: number): void {
    if (!this.codesBuffer) return;
    this.updateFont();
    const canvas = this.renderer.canvas;
    this.material.setUniform('rect', [left, top, this.width, this.height]);
    this.material.setVector2('canvasSize', this.canvasSize.setValues(canvas.width, canvas.height));
    this.material.setVector2('glyphSize', this.glyphSize);
    this.material.setFloat('padding', this.padding);
    this.material.setFloat('columns', this.columns);
    this.material.setFloat('rows', this.rows);
    this.renderer.startRenderPass(null, { colorClear: false, depthClear: false }, 0, 'debugText');
    this.renderer.drawVertices(6, this.material);
  }

  public destruct(): void {
    this.codesBuffer?.destroy();
    this.emptyValues.destroy();
    this.font?.destruct();
  }
}
