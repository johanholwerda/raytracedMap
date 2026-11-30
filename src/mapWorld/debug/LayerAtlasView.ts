import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Vector2 from 'webGPU-framework/renderer/math/Vector2';
import type GroundAtlas from '../rendering/GroundAtlas';
import shaderSource from './layerAtlasView.wgsl?raw';

/**
 * The layerAtlas drawMode: the ground atlas of the far tiles (see GroundAtlas) on the screen, its texels in the colors
 * of their layers, see layerAtlasView.wgsl. The host updates the atlas for the camera first (MapGeometry.prepareGBuffer).
 */
export default class LayerAtlasView {
  private material: VertexFragmentShader;
  private readonly slotBuffer: GPUBuffer;
  private readonly slotData: Float32Array;
  private readonly resolution = new Vector2();

  constructor(private renderer: Renderer, private atlas: GroundAtlas, paletteBuffer: GPUBuffer, groundIndex: number) {
    this.material = new VertexFragmentShader(renderer, 'layerAtlasView', shaderSource);
    this.material.depthWriteEnabled = false;
    this.material.depthCompare = 'always';
    this.slotData = new Float32Array(atlas.slots.length * 4);
    this.slotBuffer = renderer.createBuffer(this.slotData.byteLength, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, false, 'layerAtlasSlots');
    this.material.setTexture('groundAtlas', atlas.texture);
    this.material.setBuffer('materialPalette', paletteBuffer);
    this.material.setBuffer('slots', this.slotBuffer);
    this.material.setFloat('atlasSize', atlas.texture.width);
    this.material.setFloat('groundIndex', groundIndex);
    this.material.setFloat('slotCount', atlas.slots.length);
  }

  /** Over the whole canvas. */
  public draw(): void {
    const used = new Set([...this.atlas.entries.values()].map(entry => entry.slot));
    this.atlas.slots.forEach((slot, i) => this.slotData.set([slot.x, slot.y, slot.size, used.has(slot) ? 1 : 0], i * 4));
    this.renderer.writeBuffer(this.slotBuffer, this.slotData);
    this.material.setVector2('resolution', this.resolution.setValues(this.renderer.canvas.width, this.renderer.canvas.height));
    this.renderer.blit(null, null, this.material);
  }

  destruct(): void {
    this.slotBuffer.destroy();
    this.material.destruct();
  }
}
