import Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import Vector4 from 'webGPU-framework/renderer/math/Vector4';
import type Frustum from 'webGPU-framework/utils/camera/Frustum';
import shader from './shaders/groundAtlasBake.wgsl?raw';
import type TerrainLayerBuffer from './TerrainLayerBuffer';
import type { TileRect } from './TerrainLayerBuffer';

/** A slot of the atlas: its corner and size in texels. */
export type AtlasSlot = { readonly x: number; readonly y: number; readonly size: number; readonly tier: number };

// the size of the atlas, and its slots per tier, the nearest tiles in the largest: 8 of 1024 (2 rows), 8 of 512 (1 row)
// and the rest in slots of 256 (6 rows of 16)
const ATLAS_SIZE = 4096;
const TIERS = [{ size: 1024, count: 8 }, { size: 512, count: 8 }, { size: 256, count: 96 }];

/** A tile in the atlas: its slot, its rect in world xz, and what it was baked from (see GroundAtlas.update). */
type Entry = { slot: AtlasSlot; rect: TileRect; version: number; layers: number };

/**
 * The ground layers of the far tiles baked into one r8uint texture, from above: per texel the material of the top layer
 * there (its palette index of MapGBuffer + 1, 0 for the ground without a layer). The gBuffer then draws only the ground
 * mesh of such a tile, which looks the material up (the define GROUND_ATLAS of mapGBuffer.wgsl), instead of the layers:
 * those are cut along every cell of the terrain grid (see TerrainGrid.drapePolygons), many more triangles than the ground,
 * and in a far tile most of them are smaller than a pixel. The material, not a color: the deferred shading takes the
 * albedo (MapGBuffer.paletteBuffer, which the params change), the water reflections and the snow from it.
 *
 * The tiles from a distance on (see update), nearest first, get the slots of the tiers in TIERS: the farther, the fewer
 * texels. The ones past the last slot keep their layers. A tile is baked when it gets a slot, when its ground came again
 * (another level of detail, see WorldTileStreamer.terrainLevel), and all of them when a layer is switched on or off.
 * The layers stay in their buffers, draped (TerrainSunMap and the bake read them).
 */
export default class GroundAtlas {
  public readonly texture: RenderTexture;
  // the tiles in the atlas, by key
  public readonly entries = new Map<string, Entry>();
  private readonly free: AtlasSlot[][];
  // per layer (parallel to the layers of update) the material that bakes it, and the one that clears a slot
  private readonly bakeMaterials: VertexFragmentShader[];
  private readonly clearMaterial: VertexFragmentShader;
  private readonly rect = new Vector4();
  private readonly candidates: { key: string; distance: number; rect: TileRect }[] = [];
  // the tiles baked in the last update, for the stats
  public baked = 0;

  /** layerMaterials: per ground layer, bottom first, the palette index of its gBuffer material. */
  constructor(private renderer: Renderer, layerMaterials: number[]) {
    this.texture = new RenderTexture(renderer, ATLAS_SIZE, ATLAS_SIZE, { formats: ['r8uint'], depth: false, sampleCount: 1 });
    let y = 0;
    this.free = TIERS.map(({ size, count }, tier) => {
      const slots: AtlasSlot[] = [];
      const perRow = ATLAS_SIZE / size;
      for (let i = 0; i < count; i++) slots.push({ x: (i % perRow) * size, y: y + Math.floor(i / perRow) * size, size, tier });
      y += Math.ceil(count / perRow) * size;
      // taken from the end: the first ones first
      return slots.reverse();
    });
    if (y > ATLAS_SIZE) throw new Error('GroundAtlas: the tiers don\'t fit');
    const create = (material: number, clear: boolean) => {
      const m = new VertexFragmentShader(renderer, 'groundAtlasBake', shader, { defines: clear ? { CLEAR: true } : {} });
      m.cullMode = 'none';
      m.setFloat('material', material);
      return m;
    };
    this.bakeMaterials = layerMaterials.map(index => create(index + 1, false));
    this.clearMaterial = create(0, true);
  }

  /**
   * The tiles of ground (with their rects) in the frustum that are distance tile sizes or more from eye, nearest first,
   * into the slots, and the ones that need it baked: a tile out of view needs none, it is baked when it comes into view.
   * layers: per layer (bottom first), whether it is on, and its buffer. distance 0: none. Returns whether the atlas or
   * its tiles changed.
   */
  public update(eye: Vector3, frustum: Frustum, ground: TerrainLayerBuffer, layers: { enabled: boolean; buffer: TerrainLayerBuffer }[], distance: number): boolean {
    const candidates = this.candidates;
    candidates.length = 0;
    if (distance > 0) {
      for (const tile of ground.tiles()) {
        const rect = tile.rect;
        if (!rect) continue;
        const { min, max } = tile;
        if (!frustum.boxInFrustum(min, max)) continue;
        const dx = Math.max(min.x - eye.x, 0, eye.x - max.x);
        const dy = Math.max(min.y - eye.y, 0, eye.y - max.y);
        const dz = Math.max(min.z - eye.z, 0, eye.z - max.z);
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz);
        if (d < distance * (rect[2] - rect[0])) continue;
        candidates.push({ key: tile.key, distance: d, rect });
      }
      candidates.sort((a, b) => a.distance - b.distance);
    }
    // the tier of each candidate by its rank, -1: no slot
    const wanted = new Map<string, number>();
    let rank = 0;
    TIERS.forEach(({ count }, tier) => {
      for (let i = 0; i < count && rank < candidates.length; i++) wanted.set(candidates[rank++].key, tier);
    });

    let changed = false;
    for (const [key, entry] of this.entries) {
      if (wanted.get(key) === entry.slot.tier) continue;
      this.free[entry.slot.tier].push(entry.slot);
      this.entries.delete(key);
      changed = true;
    }

    let layerMask = 0;
    layers.forEach((layer, i) => { if (layer.enabled) layerMask |= 1 << i; });
    const bake: { key: string; entry: Entry }[] = [];
    for (const { key, rect } of candidates) {
      const tier = wanted.get(key);
      if (tier === undefined) break;
      let entry = this.entries.get(key);
      const version = ground.tileVersion(key);
      if (!entry) {
        entry = { slot: this.free[tier].pop()!, rect, version: 0, layers: -1 };
        this.entries.set(key, entry);
      }
      entry.rect = rect;
      if (entry.version !== version || entry.layers !== layerMask) {
        entry.version = version;
        entry.layers = layerMask;
        bake.push({ key, entry });
      }
    }
    this.baked = bake.length;
    if (bake.length) this.bake(bake, layers);
    return changed || bake.length > 0;
  }

  /** The tiles into their slots, in a pass of their own: the slot cleared, then the layers that are on, bottom first. */
  private bake(tiles: { key: string; entry: Entry }[], layers: { enabled: boolean; buffer: TerrainLayerBuffer }[]): void {
    const pass = this.renderer.startRenderPass(this.texture, { colorClear: false, depthClear: false }, 0, 'groundAtlas');
    const rect = this.rect;
    for (const { key, entry } of tiles) {
      const { x, y, size } = entry.slot;
      const r = entry.rect;
      pass.setViewport(x, y, size, size, 0, 1);
      pass.setScissorRect(x, y, size, size);
      this.renderer.drawVertices(3, this.clearMaterial);
      rect.setValues(r[0], r[1], 1 / (r[2] - r[0]), 1 / (r[3] - r[1]));
      layers.forEach((layer, i) => {
        if (!layer.enabled) return;
        const material = this.bakeMaterials[i];
        material.setVector4('rect', rect);
        layer.buffer.drawTiles(material, [key], null, () => {});
      });
    }
  }

  /** Every tile out of the atlas: they are baked again when they get a slot. */
  public clear(): void {
    for (const entry of this.entries.values()) this.free[entry.slot.tier].push(entry.slot);
    this.entries.clear();
  }

  public destruct(): void {
    this.texture.destruct();
  }
}
