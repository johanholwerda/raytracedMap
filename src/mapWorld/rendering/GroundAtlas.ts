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
import type Mesh from 'webGPU-framework/renderer/mesh/Mesh';
import { setMeshQuantization } from './meshQuantization';
import type { TileRect } from './TerrainLayerBuffer';

/** A slot of the atlas: its corner and size in texels. */
export type AtlasSlot = { readonly x: number; readonly y: number; readonly size: number; readonly tier: number };

// the size of the atlas, and its slots per tier, largest first: 8 of 1024 (2 rows), 16 of 512 (2 rows) and 64 of 256 (4
// rows of 16). A tile that finds its tier full takes a smaller slot, so the 512s are the ones not to run short of
const ATLAS_SIZE = 4096;
const TIERS = [{ size: 1024, count: 8 }, { size: 512, count: 16 }, { size: 256, count: 64 }];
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

/**
 * The low buildings of a tile, baked into its slot as their roofs: the indices from first (count of them) of its city
 * mesh, see WorldBuildingResult.lowIndexStarts. quantization and index: the decoding of the mesh, see setMeshQuantization.
 */
export type AtlasRoofs = { mesh: Mesh; quantization: number[]; index: number; first: number; count: number };

/** A tile in the atlas: its slot, its rect in world xz, and what it was baked from (see GroundAtlas.update). */
type Entry = { slot: AtlasSlot; rect: TileRect; version: number; layers: number; roofs: AtlasRoofs | null };

/**
 * The ground layers of the far tiles baked into one r8uint texture, from above: per texel the material of the top layer
 * there (its palette index of MapGBuffer + 1, 0 for the ground without a layer). The gBuffer then draws only the ground
 * mesh of such a tile, which looks the material up (the define GROUND_ATLAS of mapGBuffer.wgsl), instead of the layers:
 * those are cut along every cell of the terrain grid (see TerrainGrid.drapePolygons), many more triangles than the ground,
 * and in a far tile most of them are smaller than a pixel. The material, not a color: the deferred shading takes the
 * albedo (MapGBuffer.paletteBuffer, which the params change), the water reflections and the snow from it.
 *
 * A tile in view goes into the atlas when a slot has texels small enough on screen at its nearest point (see AtlasView):
 * the smallest such slot (TIERS), or a smaller one when that tier is full; the ones that find none keep their layers.
 * Not by distance alone: from high above, looking down, the tiles under the camera are far but in focus, without the
 * blur and the haze of the far tiles of a tilted view, and their texels showed as jagged edges. A tile is baked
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
  // bakes the roofs of the low buildings (AtlasRoofs)
  private readonly roofMaterial: VertexFragmentShader;
  private readonly rect = new Vector4();
  // the tiles in view that can be in the atlas, by update
  private readonly candidates: { key: string; distance: number; rect: TileRect; tier: number }[] = [];
  private readonly inView = new Set<string>();
  private readonly point = new Vector4();
  // the tiles baked in the last update, for the stats
  public baked = 0;

  /**
   * layerMaterials: per ground layer, bottom first, the palette index of its gBuffer material. roofMaterial: that of the
   * buildings.
   */
  constructor(private renderer: Renderer, layerMaterials: number[], roofMaterial: number) {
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
    this.roofMaterial = new VertexFragmentShader(renderer, 'groundAtlasRoofs', shader, { defines: { QUANTIZED: true } });
    this.roofMaterial.cullMode = 'none';
    this.roofMaterial.setFloat('material', roofMaterial + 1);
  }

  /** The roofs baked into the slot of a tile, null when it has none (or no slot). */
  public roofsOf(key: string): AtlasRoofs | null {
    return this.entries.get(key)?.roofs ?? null;
  }

  /**
   * The tiles of ground (with their rects) in the frustum whose texels a slot can keep small enough on screen (see
   * AtlasView) into the slots, nearest first, and the ones that need it baked. The tiles in view that no slot is good
   * enough for any more, and the ones that are gone, leave the atlas. layers: per layer (bottom first), whether it is on,
   * and its buffer. Returns whether the atlas or its tiles changed.
   */
  // roofs: per tile (by key) its low buildings to bake, see AtlasRoofs
  public update(view: AtlasView, ground: TerrainLayerBuffer, layers: { enabled: boolean; buffer: TerrainLayerBuffer }[],
    roofs: (key: string) => AtlasRoofs | null = () => null): boolean {
    const { eye, frustum, blur } = view;
    const candidates = this.candidates, inView = this.inView;
    candidates.length = 0;
    inView.clear();
    // the tiles that are there, in view or not: a tile out of view keeps its slot
    const present = new Set<string>();
    const p = this.point;
    for (const tile of ground.tiles()) {
      const rect = tile.rect;
      if (!rect || view.texelPixels <= 0) continue;
      present.add(tile.key);
      const { min, max } = tile;
      if (!frustum.boxInFrustum(min, max)) continue;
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
      const texels = (rect[2] - rect[0]) * view.pixelsPerUnit / (d * view.texelPixels * Math.max(1, sigma));
      candidates.push({ key: tile.key, distance: d, rect, tier: GroundAtlas.tierFor(texels, this.entries.get(tile.key)?.slot.tier) });
    }
    candidates.sort((a, b) => a.distance - b.distance);

    let changed = false;
    for (const [key, entry] of this.entries) {
      if (present.has(key)) continue;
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
        // a smaller tier than it has: its slot goes back first (none: it keeps its layers). Then a slot of its tier, or
        // of a smaller one when that is full, but not of the one it has or a smaller one (it keeps that)
        if (entry && tier > current) {
          this.release(key, entry);
          entry = undefined;
        }
        const slot = this.takeSlot(tier, entry ? current : TIERS.length);
        if (slot) {
          if (entry) this.release(key, entry);
          entry = { slot, rect, version: 0, layers: -1, roofs: null };
          this.entries.set(key, entry);
          changed = true;
        }
      }
      if (!entry) continue;
      entry.rect = rect;
      const version = ground.tileVersion(key);
      const r = roofs(key), had = entry.roofs;
      const sameRoofs = r && had ? r.mesh === had.mesh && r.first === had.first && r.count === had.count : r === had;
      if (entry.version !== version || entry.layers !== layerMask || !sameRoofs) {
        entry.version = version;
        entry.layers = layerMask;
        entry.roofs = r;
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
      // the roofs over the layers
      const roofs = entry.roofs;
      if (roofs && roofs.count > 0) {
        this.roofMaterial.setVector4('rect', rect);
        setMeshQuantization(this.roofMaterial, roofs.quantization, roofs.index);
        renderer.draw(roofs.mesh, this.roofMaterial, { firstIndex: roofs.first, indexCount: roofs.count });
      }
      renderer.endPasses();
      renderer.start().copyTextureToTexture(
        { texture: this.scratch.gpuTexture }, { texture: this.texture.gpuTexture, origin: [x, y, 0] }, [size, size, 1],
      );
    }
  }

  /**
   * The tier of a tile that needs this many texels across: the smallest slot that has them, TIERS.length when none has.
   * current: the tier it has, kept while the texels are within TIER_HYSTERESIS of what it would be.
   */
  private static tierFor(texels: number, current?: number): number {
    const at = (x: number) => {
      for (let tier = TIERS.length - 1; tier >= 0; tier--) if (TIERS[tier].size >= x) return tier;
      return TIERS.length;
    };
    const tier = at(texels);
    if (current === undefined || current === tier) return tier;
    return current >= at(texels * (1 + TIER_HYSTERESIS)) && current <= at(texels * (1 - TIER_HYSTERESIS)) ? current : tier;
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
