# Shadow detail (the sun detail of the virtual lightmap)

With `shadowMode` **lightmapRaytrace**, the sun shadows come from the virtual lightmap. Each lightmap texel holds a
sky visibility and a sun visibility, and both are traced by the same paths. The texel size is a compromise. The sky term
is soft and looks fine at coarse texels. Sun shadows have hard edges, and a coarse texel turns those edges into blurry
steps.

Shadow detail separates the two. The sky texels can stay coarse. **Only where the lightmap's sun visibility is between
lit and shadowed** (a shadow edge or a penumbra) the system keeps a second, sun-only set of texels that are 1 to 3
levels finer. The shading reads these finer texels in those places and uses the plain lightmap everywhere else.

The result: shadow edges almost as sharp as one ray per pixel, with fewer sky texels than the quality without it, and
the lightmap usually converges in fewer frames.

## Files

| File | What it does |
|---|---|
| `src/mapWorld/rendering/virtualLightmap/SunDetail.ts` | Owner class: buffers, params, the per-frame dispatches, the shading bindings |
| `src/mapWorld/rendering/virtualLightmap/sunDetail.wgsl` | Shared by update and shading: buffer layout, tile hash key, `isSunPenumbra`, level of the detail texels |
| `src/mapWorld/rendering/virtualLightmap/updateSunDetail.wgsl` | The update: `claim_main` (find penumbras, claim texels) and `trace_main` (trace sun rays) |
| `src/mapWorld/rendering/virtualLightmap/sunDetailResolve.wgsl` | The shading lookup: `getSunDetail`, a bilinear gather of 4 detail texels |
| `src/mapWorld/rendering/virtualLightmap/VirtualLightmap.ts` | Owns the `SunDetail`, runs it after its own trace, clears it with the sun, counts it toward convergence |
| `src/mapWorld/rendering/deferred/deferredShading.wgsl` | `SUN_DETAIL` override; replaces the lightmap's sun in a penumbra; `SHADOW_VIEW 3` debug view |
| `src/mapWorld/rendering/sun/SunShadows.ts` | The `shadowDetail` param (off / 2x / 4x / 8x) |
| `src/mapWorld/MapWorldSettings.ts` | `SunDetailSettings`, the four `…ShadowDetail` qualities, `DrawMode.ShadowDetail` |

## Frame flow

```
VirtualLightmap.update(frame)
 ├─ setSun(...)            (each frame, before this) sun moved / reset → sunDetail.clear()
 ├─ lightmap claim + trace (sky and sun of the normal texels)
 ├─ SunDetail.update()     only if sunDetailActive
 │   ├─ claim_main         one thread per cell: penumbra? → find/insert tile → append to cell list
 │   ├─ copy args → indirect buffer
 │   └─ trace_main         indirect: sampleCount sun rays per listed cell → atomicAdd into its texel
 ├─ copy sunDetailArgs[4] (noisy cells) → traceArgs[7]
 └─ readBack()             converging if the lightmap OR the detail still has too many noisy cells

DeferredShading fs_main
 └─ lightmap = getLightmapLookup(...)
    if SUN_DETAIL && SUN_SHADOWS == 2 && facing the sun && isSunPenumbra(lightmap.zw):
        lightmap.z = getSunDetail(surface, levelF, lightmap.z).x
```

The detail is active (`VirtualLightmap.sunDetailActive`) only when the lightmap traces the sun **and** the detail would
be at least half a level finer than the sky texels (`SunDetail.isActive`). When it is not active, nothing is dispatched
and the shading compiles with `SUN_DETAIL = false`.

## How much finer: levels and shift

Lightmap levels double the texel size per level: `getTexelSize(level) = texelSizeMin * 2^level`. The sky texels of a
point are at `levelF` (from `getSurfaceLevel`, driven by `texelsPerPixel`). The detail texels are at

```
detailLevel = floor(max(levelF - shift, 0))                     // getSunDetailLevel
shift       = clamp(log2(texelsPerPixelMax / texelsPerPixel), 0, levels)   // SunDetail.getShift
```

- `levels` is the `shadowDetail` param: 0 off, 1 = 2x, 2 = 4x, 3 = 8x the resolution along a side.
- `texelsPerPixelMax` caps the detail at about that many texels per reference pixel (1080p pixel). Texels finer than
  the pixels add cost and nothing visible, so the actual shift is often fractional. Because of the `floor`, a
  fractional shift means part of the screen gets one level more and part gets one level less, which averages out to
  `shift`.

## Data: a hash table of 4 x 4 texel tiles

The detail has its own hash table in one storage buffer, `sunDetailBuffer`. The layout is defined in `sunDetail.wgsl`:

```
[0 .. TILE_COUNT)                 tile keys      (0 = empty slot; checksum of surface, level, tile; never 0)
[TILE_COUNT .. 2*TILE_COUNT)      last frame each tile was used (for eviction)
[2*TILE_COUNT .. )                texels, 16 per tile, 1 word each: hits (bits 0-15) | rays (bits 16-31)
```

- `TILE_COUNT = 262144`, which makes 18.9 MB. The buffer is only created on the first update, so qualities without
  the detail never allocate it. Until then the shading binds a 16-byte placeholder and has `SUN_DETAIL` off.
- The tiles are **4 x 4** texels, smaller than the lightmap's own tiles. Shadow edges are thin lines, so a large tile
  would be mostly texels that no pixel reads.
- The key uses a different salt (`0x5D3A`) from the lightmap's tile keys. It hashes the surface id, the detail level
  and the tile coordinate. Lookups probe linearly for up to `searchCount` slots, as the lightmap does.
- A texel counts **hits and rays**, not an average. Adding rays is then a single `atomicAdd` and needs no compare
  exchange. That matters because `atomicCompareExchangeWeak` is broken on iOS (WebKit), see `HAS_ATOMIC_CAS`. The only
  CAS left is for inserting and evicting tile keys, and there the min/max emulation (`casDetail`) is used where native
  CAS is missing.

### Insertion and eviction (`findOrInsertTile`)

1. Probe for the key. If found, mark the tile used this frame (`useTile`) and return it.
2. Otherwise, CAS the key into the first empty slot of the probe sequence.
3. If the sequence is full, take the slot that was **used longest ago, and more than `evictFrames` ago**. That is the
   same eviction age the lightmap uses that frame. CAS the key in and clear the tile's texels.
4. If no slot qualifies, return `TILE_NONE`. The cell then gets no detail this frame, and the shading falls back to the
   lightmap's own sun visibility.

## The update passes (`updateSunDetail.wgsl`)

### 1. `claim_main`: find the penumbras

- The screen is divided into **cells** of `cellSize` reference pixels, scaled by `pixelScale` to the real resolution.
  There is one thread per cell, in 8 x 8 workgroups.
- Each frame a cell picks a **random pixel** of itself, hashed from the cell and the frame. `getDetailPoint` rebuilds
  the world position, normal and lightmap surface of that pixel from the gBuffer. The trace pass recomputes the same
  pixel.
- Points facing away from the sun, sky pixels and pixels outside the screen are skipped.
- The thread looks up the lightmap's sun the way the shading does, but **stochastically**: one of the two blended levels
  is chosen by noise (`getLightmapChannelsStochastic`). That halves the lookups, and either level is a penumbra in
  about the same places as the blend.
- `isSunPenumbra(sun)`: the lightmap has paths (`sun.y > 0`) and its visibility is in `(1e-3, 1 - 1e-3)`. If it is,
  the thread finds or inserts the detail tile of the point. If the texel still has fewer than `raysMax` rays, the cell
  is claimed for tracing. While all of the texel's rays agree (all reached the sun or none did), it takes only
  `agreeingRaysMax` (32). About half of the texels end all lit or all shadowed, and they took half of the rays: the cap
  saves a third of the rays and 17% of the trace time. In the image, the pixels that are lit or shadowed in one run and
  more than 8/255 off in the other double (988 → about 2,000 of 7.8M at 4K), all single pixels on hard edges.
- Claimed cells are compacted per workgroup (a shared-memory counter plus one global `atomicAdd`) into
  `sunDetailCells`: 2 words per cell, the packed cell coordinate and the texel index. The workgroup count for
  `trace_main` is built in `sunDetailArgs[0..2]` along the way.
- There are **no bids** like the lightmap's claim. A detail texel is about one cell or smaller, so two cells rarely hit
  the same texel in one frame, and when they do, both just add their rays.

The counters in `sunDetailArgs`, read with `SunDetail.readStats()` for tests:

| Index | Meaning |
|---|---|
| 0..2 | Indirect dispatch of `trace_main` |
| 3 | Cells that trace this frame |
| 4 | Of those, cells whose texel has fewer than `raysMax * 0.5` rays, or than its `agreeingRaysMax` (**noisy**, for convergence) |
| 5 | Cells in a penumbra, with or without a tile |
| 7 | Tiles inserted into an empty slot since the last clear (not reset each frame) |

### 2. `trace_main`: trace the sun

- An indirect dispatch with 64 threads per workgroup. Each listed cell gets `lanes` threads, one ray each. `lanes` is
  the largest power of 2 that is ≤ `sampleCount` and divides 64.
- The ray goes to a point on the **sun disc** (`getSunRay`). It uses blue noise plus an R2 sequence, indexed by the
  texel's current ray count + lane. That way successive frames walk one low-discrepancy sequence per texel instead of
  repeating samples. The seed is the texel's position in the buffer.
- The ray starts at the cell's pixel with a normal offset of `max(MIN_DIST, distance * 1e-4)`. A ray that points into
  the surface counts as a miss without being traced. Otherwise `isOccluded` traces it through the city BVH (buildings
  and trees; the hills come from the terrain sun map, as for all lightmap sun).
- The hits of a cell's lanes are summed in shared memory, and lane 0 does one `atomicAdd(texel, hits | lanes << 16)`.

## Invalidation

| Event | What happens |
|---|---|
| Sun moved (`VirtualLightmap.setSun` → sun clear) | `sunDetail.clear()`: the whole buffer and the args are zeroed on the next update |
| Lightmap reset | Same |
| `shadowDetail` levels changed | `markChanged()`. Old tiles use other levels in their keys, so nobody reads them and they age out through eviction |
| A city tile came or went (`CityScene` changes) | Per detail tile, in `useTile`. On the first use in a frame, if the tile was last used before the change and the change's box can shadow the point (`sunPassesBox`, widened by the sun radius), its 16 texels are cleared |
| Tile evicted | Its texels are cleared when the new key takes the slot |

## Shading (`sunDetailResolve.wgsl`, `deferredShading.wgsl`)

`SunDetail.bindShading` sets `SUN_DETAIL`, the buffer, `sunDetailShift` and `sunDetailRaysMax` on the deferred shading
material when `VirtualLightmap` binds itself. The shading only reads the detail when **all** of these hold:

- `SUN_DETAIL` is on (the detail is active and its buffer exists),
- `SUN_SHADOWS == 2` (lightmapRaytrace),
- the pixel faces the sun,
- `isSunPenumbra(lightmap.zw)`: the normal lightmap lookup says partial sun.

Fully lit and fully shadowed pixels never touch the detail buffer, which keeps the shading cost small. The lookup runs
at **full resolution** even when the lightmap itself is resolved at half resolution (`LIGHTMAP_HALF_RES`).

`getSunDetail(surface, levelF, sun)`:

1. Find the 4 detail texels around the point at `detailLevel`. That is 1 to 4 tile lookups, depending on whether
   the 2 x 2 footprint crosses tile borders.
2. Weight each texel by `bilinear * min(rays, raysMax * 0.25)`. Above a quarter of `raysMax` all texels weigh the same,
   as the lightmap's own gather does (`GATHER_COUNT_MAX`). A texel with no rays or no tile weighs 0.
3. visibility = weighted mean of `hits / rays`.
4. Blend in the lightmap's coarse sun as a **prior** worth 4 rays. It fades out linearly as the bilinear ray count
   reaches `raysMax * 0.25`, so a freshly inserted texel with 1 or 2 rays doesn't flicker between 0 and 1.
5. Return `(visibility, part of the result that came from the detail)`. The second value drives the debug view.

If all four texels are empty, the lightmap's own visibility is returned unchanged.

## Convergence

The host stops redrawing a still view when the lightmap has converged. The detail is part of that:

- `claim_main` counts the claimed cells whose texel has fewer than `raysMax * CONVERGED_RAYS` (0.5) rays in
  `sunDetailArgs[4]`, or fewer than `agreeingRaysMax` when that is lower and its rays all agree.
- `VirtualLightmap.update` copies that into `traceArgs[7]`, next to the lightmap's own unconverged count in
  `traceArgs[6]`.
- `readBack` keeps **converging** while either `traceArgs[6] > convergedFraction * cellCount` or
  `traceArgs[7] > convergedFraction * detailCells`. Settling uses the same rule with `settleFraction`.
- While the detail shaders are still compiling (async pipelines), `detailCells = -1` forces converging, so a still view
  doesn't settle on an image without the detail.

## Settings

### Params

| Param | Group | Default | Meaning |
|---|---|---|---|
| `shadowDetail` | shading (`SunShadows`) | off | `levels`: off / 2x / 4x / 8x |
| `sunDetail.raysMax` | lightmap | 128 | Rays a detail texel takes before it stops being claimed |
| `sunDetail.agreeingRaysMax` | lightmap | 32 | Rays a detail texel takes while they all agree (all lit or all shadowed). At `raysMax` or above: off |
| `sunDetail.sampleCount` | lightmap | 8 | Sun rays per claimed cell per frame (rounded down to a power of 2, ≤ 64) |
| `sunDetail.cellSize` | lightmap | 2 | Cell size in reference pixels. Each cell samples one pixel per frame, so a texel is visited about once per `cellSize²` frames per covering pixel |
| `sunDetail.texelsPerPixelMax` | lightmap | 1 | Cap on detail texels per reference pixel along a side |

Picking a quality sets all of them (`MapRenderer.applyQuality` → `sun.detail` and `sunDetail.setQuality`).

### Qualities

Each shadow-detail quality copies its base quality, lowers the sky to 3/4 of its `texelsPerPixel`, and adds the
detail. They are listed under their base quality in the dropdown. Their enum values come after the existing ones
(`Quality.MaxShadowDetail` = 6 … `LowShadowDetail` = 9), so existing quality indices did not change.

| Quality | Sky texels/px (base → SD) | `levels` | `texelsPerPixelMax` | Effective shift | Detail texels/px | `cellSize` | `raysMax` |
|---|---|---|---|---|---|---|---|
| max shadow-detail | 1 → 0.75 | 1 | 1.5 | 1 | 1.5 | 2 | 128 |
| high shadow-detail | 0.6 → 0.45 | 2 | 1 | ≈1.15 | 1.0 | 2 | 128 |
| medium shadow-detail | 0.3 → 0.225 | 3 | 1 | ≈2.15 | 1.0 | 3 | 96 |
| low shadow-detail | 0.15 → 0.1125 | 3 | 1 | 3 (capped) | 0.9 | 4 | 64 |

All four use `sampleCount` 8. **Low shadow-detail** also switches `shadowMode` from the shadow map to lightmapRaytrace;
plain low uses the shadow map.

## Debugging

- **Draw mode `shadow detail`** (`DrawMode.ShadowDetail` → `SHADOW_VIEW 3`): the sun shadow term in grey, tinted red
  by how much of each pixel's sun came from the detail texels. Red appears only along shadow edges, and it should
  saturate as the detail converges.
- `lightmap converging` draw mode and the `[VirtualLightmap] converging/converged` log show whether the detail is
  holding the view in the converging state.
- `SunDetail.readStats()` returns `{ tracing, noisy, penumbra, tiles, cells }` for the last update. The `tiles`
  count shows how full the hash table is: 104k of 262k tiles for 8x detail at half the sky texels of medium in Paris at
  1080p.
- `video/gpuProfile.mjs --qualities` accepts the shadow-detail indices 6 to 9 for A/B timings.

## Cost and results (from the commits that added it)

- Paris, medium, 1080p, RTX: the two detail passes take **0.19–0.26 ms** while converging, and the shading takes
  **0.03–0.05 ms** more. A still, converged view does neither pass, because the lightmap no longer updates.
- With half the sky texels plus 8x detail, shadow edges were as sharp as a ray per pixel, and the lightmap converged in
  a third of the frames.
- Against a reference of one sun ray per pixel (Paris and Amsterdam, 1080p), the shadow-detail qualities have
  **2–4x less error along shadow edges** than their base quality. The sky is 0.02–0.2 levels further off, from the
  coarser sky texels. They need fewer frames to converge, except low and max in Amsterdam.
- Memory: 18.9 MB for the tile buffer, only once a detail quality has run, plus 8 bytes per cell for the cell list.

## Limitations and notes

- The detail only fills in where the **lightmap already sees a penumbra**. A shadow much thinner than a sky texel that
  no lightmap path has hit yet (visibility still exactly 1) gets no detail until the lightmap's own rays find it.
- A pixel whose detail tile could not be inserted (hash sequence full of tiles used recently) falls back to the
  coarse sun for that frame.
- `LEVEL2_PRIOR` is fixed to `false` for the detail shaders. It is the lightmap lookup option that reads level + 2
  where level + 1 has no paths, used for the half-resolution lookup.
- The detail traces only buildings and trees, the same as all lightmap sun rays. Hill shadows come from the terrain sun
  map in the shading.
