import Renderer from 'webGPU-framework/renderer/render/Renderer';
import RenderTexture from 'webGPU-framework/renderer/texture/RenderTexture';
import VertexFragmentShader from 'webGPU-framework/renderer/material/VertexFragmentShader';
import Vector3 from 'webGPU-framework/renderer/math/Vector3';
import Vector4 from 'webGPU-framework/renderer/math/Vector4';
import Color from 'webGPU-framework/renderer/math/Color';
import type Matrix4x4 from 'webGPU-framework/renderer/math/Matrix4x4';
import type Frustum from 'webGPU-framework/utils/camera/Frustum';
import shader from './shaders/groundAtlasBake.wgsl?raw';
import type TerrainLayerBuffer from './TerrainLayerBuffer';
import type { TileRect } from './TerrainLayerBuffer';

/** A slot of the atlas: its corner and size in texels. */
export type AtlasSlot = { readonly x: number; readonly y: number; readonly size: number; readonly tier: number };

// the size of the atlas, and its slots per tier, largest first, a row each but the last: 2 of 2048, 4 of 1024, 8 of 512,
// 16 of 256 and 64 of 128 (2 rows of 32), together the whole texture. A tile that finds its tier full takes a larger
// slot (see update). Against 8 of 1024, 16 of 512 and 64 of 256 (4K, RTX 3080): looking down from 1812 m the tiles in view need 1024
// to 2048 texels, none were in the atlas, now all are: the gBuffer of Amsterdam, Berlin and Venice 0.29 -> 0.20, 0.32 ->
// 0.22, 0.31 -> 0.24 ms. Tilted views gain a tile or 3 (Paris 0.44 -> 0.42 ms). A turn of the camera bakes more (the
// tiers are smaller): 116 times instead of 70 in Hong Kong, at most 0.16 ms in a frame either way
const ATLAS_SIZE = 4096;
/** A tier of the atlas: its slot size and how many slots, see TIERS. */
export type AtlasTier = { size: number; count: number };
export const TIERS: AtlasTier[] = [
  { size: 2048, count: 2 }, { size: 1024, count: 4 }, { size: 512, count: 8 }, { size: 256, count: 16 }, { size: 128, count: 64 },
];
// a tile keeps its tier until the texels it needs are this part past those of the tier: no bakes when it moves to and
// fro over the threshold
const TIER_HYSTERESIS = .15;

/**
 * What GroundAtlas.update needs of the view. texelPixels: how many pixels a texel may cover on screen, times the
 * tilt-shift blur there when that is more than a pixel (0: the atlas is off). pixelsPerUnit: the pixels of 1 world unit
 * at a distance of 1, the height of the target over 2 tan(fov / 2). blur: TiltShift.getBlur, the sigma in pixels at a
 * |ndc y| is slope * |ndc y|, at most max.
 */
export type AtlasView = {
  eye: Vector3; frustum: Frustum; viewProjection: Matrix4x4; pixelsPerUnit: number; texelPixels: number;
  blur: { slope: number; max: number };
};

/** A tile in the atlas: its slot, its rect in world xz, and what it was baked from (see GroundAtlas.update). */
type Entry = { slot: AtlasSlot; rect: TileRect; version: number; layers: number; flat: boolean };

/**
 * The ground layers of the far tiles baked into one r8uint texture, from above: per texel the material of the top layer
 * there (its palette index of MapGBuffer + 1, 0 for the ground without a layer). The gBuffer then draws only the ground
 * mesh of such a tile, which looks the material up (the define GROUND_ATLAS of mapGBuffer.wgsl), instead of the layers:
 * those are cut along every cell of the terrain grid (see TerrainGrid.drapePolygons), many more triangles than the ground,
 * and in a far tile most of them are smaller than a pixel. The material, not a color: the deferred shading takes the
 * albedo (MapGBuffer.paletteBuffer, which the params change), the water reflections and the snow from it.
 *
 * A tile in view goes into the atlas when a slot has texels small enough on screen at its nearest point (see AtlasView):
 * the smallest such slot (TIERS), or a larger one when that tier is full; the ones that find none keep their layers.
 * Not by distance alone: from high above, looking down, the tiles under the camera are far but in focus, without the
 * blur and the haze of the far tiles of a tilted view, and their texels showed as jagged edges. A tile is baked
 * when it gets a slot, when its ground came again (another level of detail, see WorldTileStreamer.terrainLevel), and all
 * of them when a layer is switched on or off. A tile out of view keeps its slot until a tile in view needs it: turning
 * the camera bakes nothing again. By rank instead (the nearest 8 in the largest slots), a turn on a Galaxy S23 baked 92
 * times for 17 tiles, 0.2 ms each. The layers stay in their buffers (the bake reads them).
 *
 * A tile whose layers are flat (the farthest ones, see buildWorldTile flatLayers) has nothing else to draw them: it
 * always has a slot, in view or not (it isn't taken for another tile), the finest one when no slot is fine enough, a
 * slot of the smallest tier out of view. TerrainSunMap takes its materials from here too (MapGeometry.drawMaterialMap).
 */
export default class GroundAtlas {
  public readonly texture: RenderTexture;
  // the tiles in the atlas, by key
  public readonly entries = new Map<string, Entry>();
  private readonly free: AtlasSlot[][];
  /** Every slot, free or not, largest first (the layerAtlas drawMode, see LayerAtlasView). */
  public readonly slots: AtlasSlot[] = [];
  // a tile is baked into this (the size of the largest slot), cleared, and copied into its slot: a pass into the atlas
  // itself loaded and stored all 16 MB of it on a tiled GPU (0.26 ms a frame on a Galaxy S23 while the camera turned)
  private readonly scratch: RenderTexture;
  private readonly clearColor = new Color(0, 0, 0, 0);
  // per layer (parallel to the layers of update) the material that bakes it
  private readonly bakeMaterials: VertexFragmentShader[];
  private readonly rect = new Vector4();
  // the tiles in view that can be in the atlas, by update
  private readonly candidates: { key: string; distance: number; rect: TileRect; tier: number; flat: boolean }[] = [];
  private readonly inView = new Set<string>();
  private readonly point = new Vector4();
  // the tiles baked in the last update, for the stats
  public baked = 0;
  // the version of the ground each flat tile was last baked from, see flatDataChanged
  private readonly bakedVersions = new Map<string, number>();
  /** In the last update a flat tile was baked from new data: what TerrainSunMap drew of it is stale. */
  public flatDataChanged = false;

  /** layerMaterials: per ground layer, bottom first, the palette index of its gBuffer material. */
  constructor(private renderer: Renderer, layerMaterials: number[], private readonly tiers: AtlasTier[] = TIERS) {
    this.texture = new RenderTexture(renderer, ATLAS_SIZE, ATLAS_SIZE, { formats: ['r8uint'], depth: false, sampleCount: 1 });
    let y = 0;
    this.free = this.tiers.map(({ size, count }, tier) => {
      const slots: AtlasSlot[] = [];
      const perRow = ATLAS_SIZE / size;
      for (let i = 0; i < count; i++) slots.push({ x: (i % perRow) * size, y: y + Math.floor(i / perRow) * size, size, tier });
      y += Math.ceil(count / perRow) * size;
      this.slots.push(...slots);
      // taken from the end: the first ones first
      return slots.reverse();
    });
    if (y > ATLAS_SIZE) throw new Error('GroundAtlas: the tiers don\'t fit');
    this.scratch = new RenderTexture(renderer, this.tiers[0].size, this.tiers[0].size, { formats: ['r8uint'], depth: false, sampleCount: 1 });
    this.bakeMaterials = layerMaterials.map((index) => {
      const m = new VertexFragmentShader(renderer, 'groundAtlasBake', shader);
      m.cullMode = 'none';
      m.setFloat('material', index + 1);
      return m;
    });
  }

  /**
   * The tiles of ground (with their rects) in the frustum whose texels a slot can keep small enough on screen (see
   * AtlasView) into the slots, nearest first, and the ones that need it baked. The tiles in view that no slot is good
   * enough for any more, and the ones that are gone, leave the atlas. The tiles with flat layers always (see the class).
   * layers: per layer (bottom first), whether it is on, and its buffer. Returns whether the atlas or its tiles changed.
   */
  public update(view: AtlasView, ground: TerrainLayerBuffer, layers: { enabled: boolean; buffer: TerrainLayerBuffer }[]): boolean {
    const { eye, frustum, blur } = view;
    const candidates = this.candidates, inView = this.inView;
    candidates.length = 0;
    inView.clear();
    // the tiles that are there, in view or not: a tile out of view keeps its slot
    const present = new Set<string>();
    const p = this.point;
    for (const tile of ground.tiles()) {
      const rect = tile.rect, flat = tile.flat;
      // the atlas off: only the flat tiles, until they are built again draped (WorldTileStreamer)
      if (!rect || (view.texelPixels <= 0 && !flat)) continue;
      present.add(tile.key);
      const { min, max } = tile;
      if (!frustum.boxInFrustum(min, max)) {
        // out of view: a flat tile keeps its slot or gets one of the smallest tier, the others aren't asked for
        if (flat) candidates.push({ key: tile.key, distance: Infinity, rect, tier: this.entries.get(tile.key)?.slot.tier ?? this.tiers.length - 1, flat });
        continue;
      }
      inView.add(tile.key);
      // the nearest point of the tile, where its texels are largest on screen
      const d = Math.max(Math.hypot(
        Math.min(Math.max(eye.x, min.x), max.x) - eye.x, Math.min(Math.max(eye.y, min.y), max.y) - eye.y, Math.min(Math.max(eye.z, min.z), max.z) - eye.z,
      ), 1e-9);
      // and the least blur on it: at the |ndc y| of its bounds nearest the sharp middle of the screen. A tile near the
      // camera reaches from the blurred bottom of the screen into the sharp middle
      let yMin = Infinity, yMax = -Infinity;
      for (let c = 0; c < 8; c++) {
        p.setValues(c & 1 ? max.x : min.x, c & 2 ? max.y : min.y, c & 4 ? max.z : min.z, 1).transform(view.viewProjection);
        if (p.w <= 0) {
          // behind the eye: no bound on its screen y
          yMin = -1; yMax = 1;
          break;
        }
        yMin = Math.min(yMin, p.y / p.w);
        yMax = Math.max(yMax, p.y / p.w);
      }
      const ndcY = yMin <= 0 && yMax >= 0 ? 0 : Math.min(Math.abs(yMin), Math.abs(yMax), 1);
      const sigma = Math.min(blur.slope * ndcY, blur.max);
      // the texels the tile needs across: a texel at most texelPixels pixels on screen (more under the blur)
      const texels = (rect[2] - rect[0]) * view.pixelsPerUnit / (d * Math.max(view.texelPixels, 1) * Math.max(1, sigma));
      let tier = this.tierFor(texels, this.entries.get(tile.key)?.slot.tier);
      // no slot fine enough: a flat tile takes the finest
      if (flat && tier === this.tiers.length) tier = 0;
      candidates.push({ key: tile.key, distance: d, rect, tier, flat });
    }
    candidates.sort((a, b) => a.distance - b.distance);

    let changed = false;
    for (const [key, entry] of this.entries) {
      if (present.has(key)) continue;
      this.release(key, entry);
      changed = true;
    }
    for (const key of this.bakedVersions.keys()) if (!present.has(key)) this.bakedVersions.delete(key);

    let layerMask = 0;
    layers.forEach((layer, i) => { if (layer.enabled) layerMask |= 1 << i; });
    const bake: { key: string; entry: Entry }[] = [];
    const n = this.tiers.length;
    // A slot has texels enough for a tile when its tier is the tile's or a larger one (a lower index). A tile with
    // layers never takes a smaller one, nor keeps one when it comes nearer: it keeps its layers instead. A smaller slot
    // showed its texels as blocks of several pixels when the larger tiers were full. First the tiles that need fewer
    // texels than they have, so their large slots are free for the nearer ones, then the others nearest first
    const order = [...candidates.filter(c => (this.entries.get(c.key)?.slot.tier ?? n) < c.tier),
      ...candidates.filter(c => (this.entries.get(c.key)?.slot.tier ?? n) >= c.tier)];
    for (const { key, rect, tier, flat } of order) {
      let entry = this.entries.get(key);
      const current = entry?.slot.tier ?? n;
      let slot: AtlasSlot | null = null;
      if (entry && tier > current) {
        // fewer texels: a slot of its tier, else it keeps the larger one. None any more: its layers
        if (tier === n) {
          this.release(key, entry);
          entry = undefined;
          changed = true;
        } else {
          slot = this.takeSlot([tier]);
        }
      } else if (tier < current) {
        // more texels than it has (or a slot at all): its tier, else a larger one
        const tiers: number[] = [];
        for (let t = tier; t >= 0 && t < current; t--) tiers.push(t);
        slot = this.takeSlot(tiers);
        if (!slot && flat && !entry) {
          // a flat tile has nothing else: any slot
          const smaller: number[] = [];
          for (let t = tier + 1; t < n; t++) smaller.push(t);
          slot = this.takeSlot(smaller);
        }
        if (!slot && entry && !flat) {
          // too coarse for where it is now: back to its layers
          this.release(key, entry);
          entry = undefined;
          changed = true;
        }
      }
      if (slot) {
        if (entry) this.release(key, entry);
        entry = { slot, rect, version: 0, layers: -1, flat };
        this.entries.set(key, entry);
        changed = true;
      }
      if (!entry) continue;
      entry.rect = rect;
      entry.flat = flat;
      const version = ground.tileVersion(key);
      if (entry.version !== version || entry.layers !== layerMask) {
        entry.version = version;
        entry.layers = layerMask;
        bake.push({ key, entry });
      }
    }
    this.flatDataChanged = false;
    for (const { key, entry } of bake) {
      if (!entry.flat || this.bakedVersions.get(key) === entry.version) continue;
      this.bakedVersions.set(key, entry.version);
      this.flatDataChanged = true;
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

  /**
   * The tier of a tile that needs this many texels across: the smallest slot that has them, the number of tiers when none has.
   * current: the tier it has, kept while the texels are within TIER_HYSTERESIS of what it would be.
   */
  private tierFor(texels: number, current?: number): number {
    const at = (x: number) => {
      for (let tier = this.tiers.length - 1; tier >= 0; tier--) if (this.tiers[tier].size >= x) return tier;
      return this.tiers.length;
    };
    const tier = at(texels);
    if (current === undefined || current === tier) return tier;
    return current >= at(texels * (1 + TIER_HYSTERESIS)) && current <= at(texels * (1 - TIER_HYSTERESIS)) ? current : tier;
  }

  /**
   * A slot of the first of tiers that has one: a free one, else one of a tile out of view (not a flat one), which leaves
   * the atlas. Null when there is none.
   */
  private takeSlot(tiers: number[]): AtlasSlot | null {
    for (const tier of tiers) {
      const free = this.free[tier];
      if (free.length) return free.pop()!;
      for (const [key, entry] of this.entries) {
        if (entry.slot.tier !== tier || entry.flat || this.inView.has(key)) continue;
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
