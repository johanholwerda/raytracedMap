import Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import Vector4 from 'webGPU-framework/renderer/math/Vector4';
import Color from 'webGPU-framework/renderer/math/Color';
import type Frustum from 'webGPU-framework/utils/camera/Frustum';
import shader from './shaders/groundAtlasBake.wgsl?raw';
import type TerrainLayerBuffer from './TerrainLayerBuffer';
import type { TileRect } from './TerrainLayerBuffer';

/** A slot of the atlas: its corner and size in texels. */
export type AtlasSlot = { readonly x: number; readonly y: number; readonly size: number; readonly tier: number };

// the size of the atlas, and its slots per tier: 8 of 1024 (2 rows), 8 of 512 (1 row) and 96 of 256 (6 rows of 16).
// until: the tier of a tile up to this many times the distance of GroundAtlas.update, the texels per meter halved with
// the distance doubled
const ATLAS_SIZE = 4096;
const TIERS = [{ size: 1024, count: 8, until: 2 }, { size: 512, count: 8, until: 4 }, { size: 256, count: 96, until: Infinity }];
// a tile keeps its tier until its distance is this part past the threshold: no bakes when it moves to and fro over it
const TIER_HYSTERESIS = .15;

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
 * The tiles in view from a distance on (see update) get a slot of the tier of their distance (TIERS), the farther the
 * fewer texels, or of a smaller tier when that one is full; the ones that find none keep their layers. A tile is baked
 * when it gets a slot, when its ground came again (another level of detail, see WorldTileStreamer.terrainLevel), and all
 * of them when a layer is switched on or off. A tile out of view keeps its slot until a tile in view needs it: turning
 * the camera bakes nothing again. By rank instead (the nearest 8 in the largest slots), a turn on a Galaxy S23 baked 92
 * times for 17 tiles, 0.2 ms each. The layers stay in their buffers, draped (TerrainSunMap and the bake read them).
 */
export default class GroundAtlas {
  public readonly texture: RenderTexture;
  // the tiles in the atlas, by key
  public readonly entries = new Map<string, Entry>();
  private readonly free: AtlasSlot[][];
  // a tile is baked into this (the size of the largest slot), cleared, and copied into its slot: a pass into the atlas
  // itself loaded and stored all 16 MB of it on a tiled GPU (0.26 ms a frame on a Galaxy S23 while the camera turned)
  private readonly scratch: RenderTexture;
  private readonly clearColor = new Color(0, 0, 0, 0);
  // per layer (parallel to the layers of update) the material that bakes it
  private readonly bakeMaterials: VertexFragmentShader[];
  private readonly rect = new Vector4();
  // the tiles in view that can be in the atlas, by update
  private readonly candidates: { key: string; distance: number; rect: TileRect; tier: number }[] = [];
  private readonly inView = new Set<string>();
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
    this.scratch = new RenderTexture(renderer, TIERS[0].size, TIERS[0].size, { formats: ['r8uint'], depth: false, sampleCount: 1 });
    this.bakeMaterials = layerMaterials.map((index) => {
      const m = new VertexFragmentShader(renderer, 'groundAtlasBake', shader);
      m.cullMode = 'none';
      m.setFloat('material', index + 1);
      return m;
    });
  }

  /**
   * The tiles of ground (with their rects) in the frustum that are distance tile sizes or more from eye into the slots,
   * nearest first, and the ones that need it baked. The tiles that are no longer that far, or gone, leave the atlas.
   * layers: per layer (bottom first), whether it is on, and its buffer. distance 0: none. Returns whether the atlas or
   * its tiles changed.
   */
  public update(eye: Vector3, frustum: Frustum, ground: TerrainLayerBuffer, layers: { enabled: boolean; buffer: TerrainLayerBuffer }[], distance: number): boolean {
    const candidates = this.candidates, inView = this.inView;
    candidates.length = 0;
    inView.clear();
    // the tiles that can stay in the atlas, in view or not
    const far = new Set<string>();
    if (distance > 0) {
      for (const tile of ground.tiles()) {
        const rect = tile.rect;
        if (!rect) continue;
        const { min, max } = tile;
        const dx = Math.max(min.x - eye.x, 0, eye.x - max.x);
        const dy = Math.max(min.y - eye.y, 0, eye.y - max.y);
        const dz = Math.max(min.z - eye.z, 0, eye.z - max.z);
        // in tile sizes over distance
        const d = Math.sqrt(dx * dx + dy * dy + dz * dz) / (distance * (rect[2] - rect[0]));
        if (d < 1) continue;
        far.add(tile.key);
        if (!frustum.boxInFrustum(min, max)) continue;
        inView.add(tile.key);
        candidates.push({ key: tile.key, distance: d, rect, tier: GroundAtlas.tierAt(d, this.entries.get(tile.key)?.slot.tier) });
      }
      candidates.sort((a, b) => a.distance - b.distance);
    }

    let changed = false;
    for (const [key, entry] of this.entries) {
      if (far.has(key)) continue;
      this.release(key, entry);
      changed = true;
    }

    let layerMask = 0;
    layers.forEach((layer, i) => { if (layer.enabled) layerMask |= 1 << i; });
    const bake: { key: string; entry: Entry }[] = [];
    for (const { key, rect, tier } of candidates) {
      let entry = this.entries.get(key);
      const current = entry?.slot.tier ?? TIERS.length;
      if (current !== tier) {
        // farther than its tier: its slot goes back first. Then a slot of its tier, or of a smaller one when that is
        // full, but not of the one it has or a smaller one (nearer than its tier: it keeps that)
        if (entry && tier > current) {
          this.release(key, entry);
          entry = undefined;
        }
        const slot = this.takeSlot(tier, entry ? current : TIERS.length);
        if (slot) {
          if (entry) this.release(key, entry);
          entry = { slot, rect, version: 0, layers: -1 };
          this.entries.set(key, entry);
          changed = true;
        }
      }
      if (!entry) continue;
      entry.rect = rect;
      const version = ground.tileVersion(key);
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

  /**
   * The tiles into their slots, each in a pass of its own into the scratch target (cleared to 0, the layers that are on
   * bottom first, in its corner of the slot's size) and a copy of that corner into the slot.
   */
  private bake(tiles: { key: string; entry: Entry }[], layers: { enabled: boolean; buffer: TerrainLayerBuffer }[]): void {
    const renderer = this.renderer;
    const rect = this.rect;
    for (const { key, entry } of tiles) {
      const { x, y, size } = entry.slot;
      const r = entry.rect;
      const pass = renderer.startRenderPass(this.scratch, { colorClear: true, clearColor: this.clearColor, depthClear: false }, 0, 'groundAtlas');
      pass.setViewport(0, 0, size, size, 0, 1);
      rect.setValues(r[0], r[1], 1 / (r[2] - r[0]), 1 / (r[3] - r[1]));
      layers.forEach((layer, i) => {
        if (!layer.enabled) return;
        const material = this.bakeMaterials[i];
        material.setVector4('rect', rect);
        layer.buffer.drawTiles(material, [key], null, () => {});
      });
      renderer.endPasses();
      renderer.start().copyTextureToTexture(
        { texture: this.scratch.gpuTexture }, { texture: this.texture.gpuTexture, origin: [x, y, 0] }, [size, size, 1],
      );
    }
  }

  /** The tier of a tile at distance d (in the distances of update), see TIERS. current: the tier it has, kept within TIER_HYSTERESIS. */
  private static tierAt(d: number, current?: number): number {
    const at = (x: number) => TIERS.findIndex(t => x < t.until);
    const tier = at(d);
    if (current === undefined || current === tier) return tier;
    return current >= at(d * (1 - TIER_HYSTERESIS)) && current <= at(d * (1 + TIER_HYSTERESIS)) ? current : tier;
  }

  /**
   * A slot of a tier from `from` up to `until` (smaller and smaller): a free one, else one of a tile out of view, which
   * leaves the atlas. Null when there is none.
   */
  private takeSlot(from: number, until: number): AtlasSlot | null {
    for (let tier = from; tier < until; tier++) {
      const free = this.free[tier];
      if (free.length) return free.pop()!;
      for (const [key, entry] of this.entries) {
        if (entry.slot.tier !== tier || this.inView.has(key)) continue;
        this.entries.delete(key);
        return entry.slot;
      }
    }
    return null;
  }

  private release(key: string, entry: Entry): void {
    this.free[entry.slot.tier].push(entry.slot);
    this.entries.delete(key);
  }

  /** Every tile out of the atlas: they are baked again when they get a slot. */
  public clear(): void {
    for (const entry of this.entries.values()) this.free[entry.slot.tier].push(entry.slot);
    this.entries.clear();
  }

  public destruct(): void {
    this.texture.destruct();
    this.scratch.destruct();
  }
}
