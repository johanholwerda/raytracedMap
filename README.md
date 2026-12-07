raytraced map
=============

**[Live demo](https://johanholwerda.github.io/raytracedMap/)** (needs WebGPU)

A WebGPU renderer for OpenStreetMap cities, anywhere in the world. Sky light and sun shadows are ray traced against the extruded building footprints and cached in a virtual lightmap: a sparse, view dependent lightmap whose tiles live in a hash table. It is the scheme of [virtualLightmaps](https://github.com/johanholwerda/virtualLightmaps) with the albedo at 0: a texel holds the part of the sky its point sees and the part of the sun disc it sees, nothing else.

The geometry is streamed as vector tiles while the camera moves, so nothing is baked. A view converges in a few hundred frames at most, after which nothing is traced or drawn until the camera, the sun or the geometry changes.

[![Lower Manhattan at noon](docs/images/downtown.webp)](docs/images/downtown.webp)

[![Midtown Manhattan from above Central Park](docs/images/midtown.webp)](docs/images/midtown.webp)

[![Central Park at sunset, trees casting shadows](docs/images/park.webp)](docs/images/park.webp)

[![A waterfront city at sunset with tilt-shift depth of field](docs/images/sunset.webp)](docs/images/sunset.webp)

The frame
---------

1. gBuffer, 1 pass with a jittered camera: the lightmap surface id, the normal (octahedral, 2 x 10 bits), a material index, and on walls the position in the wall atlas. 12 bytes per pixel plus the depth.
2. The lightmap update, 3 compute passes: claim, select, trace. See below.
3. Optional: the lightmap lookup at half resolution, the water reflection rays for 1 pixel in 2 or 4, and the horizon of the hills over the water per 4 x 4 pixels.
4. Deferred shading: `albedo * (sunLight * n.l * sunVisibility + skyLight(n) * skyVisibility)`, the water reflections, tone map, fog. The light of the sun and of the sky come from a model of the atmosphere (see Sky). A reflection ray traced through the city gives its nearest hit, which is lit by the lightmap there (see Water).
5. TAA, tilt shift blur, cars.

Charts
------

A lightmap needs a 2D parametrization of the surfaces. It is made per map tile in the worker that builds the geometry (`cityLayout.ts`), and a point on it is a 32 bit surface id plus a 2D position in world units:

- The ground is 1 chart for the whole map: world xz.
- The roofs are world xz too, but not in the chart of the ground: 1 chart per roof height, in steps of 25 cm. The chart id is part of the tile hash, so a roof and the ground under it get different tiles and never share a texel. Roofs of the same height that touch do share theirs. (In 1 chart with the ground, a texel on the outline of a roof would average the open roof and the occluded ground at the foot of its walls.)
- The walls of a map tile are unrolled into strips, 1 per footprint ring: u along the ring, v the height above the base. The strips are cut at corners into chunks of at most 64 m and packed in rows into an atlas per map tile, in Morton order of their buildings, so a coarse texel that spans 2 chunks mixes walls that are near each other in the world.

Ground and roof pixels get their chart position from the depth. Wall pixels read it from the gBuffer, 19 bits per axis in steps of 1 cm. The atlas is as large as it needs to be: only the parts that pixels use take room in the lightmap.

The virtual lightmap
--------------------

- **Levels.** Texels are `texelSizeMin * 2^level` in size (20 cm at level 0). The level of a pixel follows from its distance, so there are `texelsPerPixel` texels per pixel (.15 to 1 by quality). A grazing view angle adds up to 2 levels, and where the tilt shift blur is wider than a texel the level follows the blur instead.
- **Tiles.** A level of a chart is divided in tiles of 8 x 8 texels. A tile is identified by a 32 bit hash of (surface id, level, tile xy), and stored in an open addressing hash table with linear probing over `searchCount` slots (8 or 16). The slot index is also the place of the tile's 64 texels in the lighting buffer, so there is no indirection table. Only the hash is stored, not the key.
- **Eviction.** A tile is stamped with the frame it was last used in. When the probe sequence of a new tile has no empty slot, it takes the place of the tile that is unused the longest, if that is more than `evictFrames` (30, down to 2 while the camera travels). When nothing can be evicted, the cell uses the texel of a coarser level.
- **Texels.** 1 `u32` per texel, holding ray counts: sky rays that reached the sky (9 bits), sky rays (9 bits), sun rays that reached the sun (7 bits), sun rays (7 bits). The visibility is hits / rays. The cap is 508 sky paths and 127 sun rays per texel. All writes are a compare exchange on that 1 word, so the sky and the sun of a batch go in together and a field can not overflow into the next.

A lightmap of 4096 x 4096 texels (high quality) is 262144 tiles. Its lighting buffer is 64 MB, at 4 bytes per texel. The update needs a second buffer of the same size: 1 word per texel for the bids of the cells (see claim below), which also records the frame the texel was last sampled in. So 128 MB in all.

The update
----------

The screen is divided in cells of 1.5 to 4 pixels along a side (at 1080p, scaled with the pixel count). Each frame:

1. **claim.** Every cell picks a random pixel in it, reads the gBuffer and finds its texel, inserting the tiles of its level and of 2 coarser levels. If the texel still takes samples, the cell bids on it: a word per texel with the frame in the high bits and a random number below it, where a compare exchange keeps the highest. Many cells show the same texel, 1 of them wins.
2. **select.** The winners are compacted into a list, which becomes the indirect dispatch of the trace. The rays per frame are capped (`traceSamplesMax`, 256k to 4096k by quality): above the cap a random part of the winners is left out.
3. **trace.** Only the winners trace, `sampleCount` rays each (8 to 32), spread over up to 8 threads per cell. The first thread sums the results and adds them to the texel and to the 2 coarser texels above it, coarse to fine. A texel without rays starts from the coarser one as at most `seedCount` (32) rays.

So the ray count follows the number of texels in view that have not converged, not the number of pixels. When few cells still win a bid, each of them traces more rays (up to 128) to finish the texels that cells rarely pick.

Sky samples
-----------

A sky sample is 1 any hit ray: it reaches the sky or it does not. There are no bounces, so no hit point, normal or material is needed.

- The direction is cosine weighted around the normal. The random numbers are a 2 channel blue noise texture, read at the place of the texel in the lightmap and moved along the R2 sequence by the number of paths the texel has taken so far. A texel walks 1 low discrepancy sequence without gaps over the frames, whichever cells sample it.
- The texel average is then the cosine weighted sky visibility: 1 on an open roof, .5 on an open wall. The shading multiplies it by the sky color.
- The ground is not in the BVH. A ray that goes down ends on the ground or on a building, which both add nothing, so it is a miss without a trace. On a wall, half of the lobe goes down. There only the upper half of the lobe is sampled and each ray counts as 2 paths: itself and its mirror image down, which is 0. Twice the information per traced ray.
- The ray starts 2 cm off the surface.

The sky visibility does not depend on the light. A change of the time of day changes the sky color in the shading and leaves the sky half of the texels as it is.

Sun samples
-----------

The sun visibility is in the same texels, traced by the same cells in the same pass, and replaces a shadow map.

- Of the `sampleCount` rays of a cell, 1 in 8 goes to the sun while both channels take samples. All of them (16 at most) go to the sun when only the sun is left, which is the case after the sun moved. None when the sun field is full.
- A sun ray goes to a uniformly distributed point on the disc of the sun (angular radius .01 rad by default). The points come from the same blue noise in another R2 dimension, indexed by the sun rays the texel took so far.
- The ray starts off the surface by 1e-4 times the camera distance. A ray into the surface (a face away from the sun, or the part of the disc below its horizon) is a miss without a trace.
- Sun and sky rays go through 1 call of the traversal, so the threads of a subgroup stay in the same loop.

Most texels are fully lit or fully in shadow, and the sun field has room for only 127 rays. So the count is adaptive:

- While all sun rays of a texel agree, a ray counts as several: the sun count goes up in step with the sky count and the texel is done with a quarter to an eighth of the rays.
- The first ray that disagrees marks the texel as in a penumbra. Its count is scaled back to the rays that were actually traced, and from then on a ray counts once, up to 127 traced rays. The cell also splits its rays between the sun and the sky by the room each has left, so both fill up together.

At a sunset the penumbras are wide (20 m per 100 m of shadow) and cover many texels. Measured on New York at sunset, 1080p, high quality, the noise on the shadow edges went from .057 (1 sun ray per 16 paths, numbered by the frame) to .018, for 241 instead of 223 frames to converge. Counting every sun ray once in every texel gives .0175 but takes 316 frames.

When the sun moves, 1 compute pass clears the sun fields of all texels and keeps the sky fields. The shading looks up the sun only on faces that face it.

Shadow detail
-------------

A texel size that suits the sky is too coarse for the sun: the sky light is soft, a shadow has a sharp edge, and a coarse texel draws that edge as blurry steps. The shadow detail qualities (`max`, `high`, `medium` and `low shadow-detail`) make the sky texels coarser, 3/4 of the `texelsPerPixel` of their base quality, and add a second set of texels for the sun alone, 1 to 3 levels finer (the `shadowDetail` param: 2x, 4x or 8x along a side, at most about 1 texel per pixel), only where the lightmap's sun visibility is neither 0 nor 1: on the shadow edges and in the penumbras (`SunDetail.ts`). They are in a hash table of their own, of 4 x 4 texel tiles since a shadow edge is a thin line, 18.9 MB, made by the first update that needs it. A texel counts its hits and rays, so a cell adds its rays with 1 atomic add and without the compare exchange that WebKit can't compile. After the trace of the lightmap, 2 more passes: a cell of 2 to 4 pixels picks a random pixel, and where the lightmap sees a penumbra it claims the detail texel there and traces 8 sun rays into it, up to 64 to 128 rays per texel by quality, or 32 while all of them agree. The shading reads the detail only in a penumbra: the 4 texels around the point, weighted by their ray counts, with the lightmap's sun as a prior worth 4 rays so that a new texel doesn't flicker.

Against 1 sun ray per pixel (Paris and Amsterdam, 1080p), the shadow edges have 2 to 4 times less error than in the base quality, and the view mostly converges in fewer frames. On medium in Paris at 1080p the 2 passes take .19 to .26 ms while the view converges, and the shading .03 to .05 ms more. A shadow thinner than a sky texel gets no detail until a ray of the lightmap has found it. The `shadow detail` draw mode tints the pixels whose sun comes from the detail red.

Coarse levels first
-------------------

Most of the sky light is a steady gradient: across a street or a roof it changes slowly, and a texel of 20 cm says nothing there that a texel of 80 cm does not. So the rays of a cell go to the coarsest of its 3 levels first, and a finer level is traced only where it can add something (the `adaptive` param, on by default). That is where a plane fitted through the 3 x 3 full coarse texels around the point leaves more than `adaptiveThreshold` (.04) rms of sky visibility, where the sun of those texels does not all agree (all lit or all in shadow), or where something is near: `adaptiveNearRays` (2) of the rays of a cell hit within `adaptiveNear` (2) texels of the level, for which the trace returns the distance of a hit. The last rule is for what a coarse texel can't see inside itself, such as the dark line under a ledge or in a groove of a facade. A texel that had such hits keeps a bit in its claim word, so a zoom in on a converged view traces the new level there. Everywhere else the finer texels are filled from the coarse level, the sky as a plane through the 4 x 4 coarse texels around them, and stored as full texels: the shading reads the lightmap as before. Measured at 4K on Toronto, the image is within the run to run difference of the update without it, with 40 to 60% fewer rays: 227M instead of 385M at high quality (387 instead of 447 frames to converge), 274M instead of 653M at max. In a flight at high quality the 3 passes take .64 instead of 1.27 ms per frame. The claim pass costs .03 to .05 ms more, the memory is the same since the tiles of all levels are still inserted, and it is not measured on a phone yet.

What the rays hit
-----------------

Not triangles. A building is its footprint polygon extruded from a base to a flat roof, and is intersected as such (`skyVisibilityTrace.wgsl`): the ray is tested against every edge of the footprint in 2D with a height test, and where it crosses the plane of the roof or the floor an even-odd test says whether it is inside the footprint. A building record is 1 vec4 plus 1 vec4 per edge. A tree is 2 boxes, a trunk and a crown.

Each map tile has a BVH over its buildings and trees, built in the worker. A top level BVH over the tiles (1024 at most) is rebuilt when a tile comes or goes. All nodes are in world space in 1 storage buffer of 128 MB, so the 2 levels are traversed as 1 tree in 1 loop, with a stack of 16 (8 on mobile). Any hit ends the ray, the near child is visited first.

The same buffer is traced for the water reflections, the per pixel shadow mode and the lighting of the cars.

Streaming
---------

Tiles come and go while the lightmap holds samples of the buildings of before. Every tile that comes or goes leaves a box with a frame number (16 at most, merged when there are more). The frame part of a texel's claim is when it was last sampled. In the claim pass, a texel that was last sampled before a change gets stale:

- its sky visibility, when it is within 2 times the height of the tallest building around the box,
- its sun visibility, when a ray from it to the sun passes through the box, at any distance. At a sunset the shadows are 10 times as long as the buildings are high.

A stale texel keeps its value to show, with a count of next to nothing: the cell bids on it again and the first new rays replace it. The 8 texels around it are tested too, since the bilinear lookup reads texels that no pixel shows, such as the ones under a building that just arrived.

The lookup
----------

Per pixel, from its surface point and its fractional level (`skyVisibilityResolve.wgsl`):

- The 4 texels around the point at a level are blended bilinearly, weighted by their ray counts. Each needs a hash table lookup when they are in different tiles. Both channels come from the same lookups.
- 2 levels are blended, in the middle half of a level only. With the TAA on, a pixel reads 1 of the 2 levels, picked by noise per pixel and frame.
- A level with few rays leans on the coarser level above it, which gets the rays of 4 times as many cells. The weight of the coarser level fades out at 254 rays.
- No texel at any level: the visibility of an open sky, `n.y * .5 + .5`, and lit by the sun.

The lookup is the most expensive part of the shading. On medium quality it is done for 1 pixel per 2 x 2, into a target that also holds a key of the surface point (a hash of the surface id, the level, and the position at that level). A full resolution pixel blends the samples around it whose key matches its own surface point. On low it samples them bilinearly without the test.

Convergence
-----------

The select pass counts the winning cells whose texel has less than 256 rays, and the count is read back. Below .5% of the cells the lightmap counts as converged. When the TAA has converged as well (32 static frames) and the water is not animated, the map is not drawn again and the last image is presented.

Quality
-------

| | lightmap | texels per pixel | rays per frame, max | rays per cell | cell | lookup | buildings in the water |
|---|---|---|---|---|---|---|---|
| very high | 6144 | 1 | 4096k | 32 | 1.5 px | per pixel | lit by the lightmap, 1 ray per 2 px |
| high | 4096 | .6 | 1536k | 16 | 2 px | per pixel | darker water, 1 ray per 2 px |
| medium | 3072 | .3 | 256k | 8 | 4 px | half res | darker water, 1 ray per 2 x 2 px |
| low | 2048 | .15 | 256k | 8 | 4 px | half res, bilinear | none |

High is the default on desktop, medium on mobile. Low uses cascaded variance shadow maps for the sun instead of the lightmap. Very low and forward have no lightmap. The ripples move only on very high, and the finer ripples close up are on high and very high.

The `drawMode` param has debug views: the overdraw, every triangle in a random color, the bounding boxes of the buildings, the sky light alone, the lightmap itself, its tiles, its levels, the texels that still converge, the shadows alone, the wall atlas and the ground atlas (`layer atlas`). `rayGraph` in the virtual lightmap group shows a debug panel in the bottom left: graphs of the rays per frame and of what the cells of the screen did (traced, capped, lost their bid, resolved, no room in the lightmap, sky), and the state of the lightmap as text, all counted on the GPU without a readback. `overlay` in the TileStreamer group shows the tile streaming as text in the top left: the tiles queued, under way, in view and loaded, their GPU memory, and the times of the last tiles in the workers and on the main thread.

Sky
---

The sky, the light of the sky on the surfaces, the light of the sun and the fog come from 1 model of the atmosphere (`atmosphere.ts`, `MapSky.ts`): single scattering of the sun by the air (Rayleigh) and the haze (Mie), with the absorption of ozone, seen from the ground. The model and its constants are those of [MinimalAtmosphere](https://github.com/Fewes/MinimalAtmosphere). It is evaluated on the CPU whenever the sun or a param changes, so the parts agree with each other without a read back from the GPU:

- **the sky**: a table of 33 x 32 directions, the azimuth from the sun (the sky is symmetric about the vertical plane through it) and the elevation, with more rows near the horizon. Without the phase functions, which the shader applies per pixel: the glow of the haze around the sun stays sharp in a coarse table.
- **the sky light**: the light of the sky on a surface by its normal, in 9 spherical harmonics. Warm toward a low sun, blue away from it. Uniforms, not a buffer: the same storage address read per pixel cost .09 ms at 4K.
- **the sun light**: the color of the sun at the ground, red when it is low.
- **the fog**: of the distance across the ground, it ends on the sky at the horizon behind the point. The horizon is in the buffer as it goes on the screen (tone mapped), a tone map less per pixel.

The `timeOfDay` param (sunrise, morning, noon, afternoon, sunset; random at the start, sunset twice as likely, kept in the url as `time`) sets the sun, the exposure, the haze, the brightness of the sky and the sky light. The sun is that of the 21st of March at the latitude of the place: it rises due east, at noon it stands south north of the equator and north south of it, and where it never gets as high as a time of day asks (the morning at a high latitude) it takes noon.

Water
-----

The water is a mirror on animated ripples. What it mirrors: the buildings and the trees (rays through the BVH of the lightmap), the hills (see Elevation), the sky of the atmosphere and the sun.

- **The rays.** A ray is the view mirrored on the normal of the ripples at the pixel. It only goes up, so it can only hit a building, a tree or a hill. For the colors the trace finds the nearest hit, its face and its distance; without them any hit ends it, and the water is only darker there.
- **Fewer rays.** At 4K with a quarter of the screen water, the rays were over half of the deferred shading (1.05 of 1.7 ms on an RTX 3080). A pass before the shading traces 1 ray per 2 x 1 or 2 x 2 pixels (`WaterReflectionHalfRes.ts`), into a sample of 8 bytes: the hit, the ray, and the color as 11, 11 and 10 bits. The shading blends the samples around a pixel by how alike their rays are to its own. The traced pixel of a block rotates every frame and the TAA averages them, so a still view has every pixel traced. 1.7 ms becomes 1.4 at half the rays and 1.1 at a quarter.
- **The colors.** The face a ray hits is lit as the shading lights the gBuffer: by the lightmap texels at that point, with their sun, at the level the screen claims for that point (a face in the mirror is mostly one the screen shows too, and the lightmap only has the texels the screen claims). A face the lightmap has no texels of (an underside, a side away from the camera) is shaded from its normal. The hit fades with the fog on its way to the water. The colors came from the TAA history of the frame before at first: a frame late, and only where the screen showed the hit.
- **The ripples.** A 512 x 512 texture of slopes in 3 octaves (`WaterRippleTexture.ts`), drawn again every frame while they move. Sampled anisotropically over the footprint of 3 pixels, which is many times longer along the view than across it far away: the ripples average out along the view and the reflections don't flicker when the camera moves. Close up the texture is laid over itself again, 4 times smaller and turned 37 degrees, so the water doesn't go smooth. Those finer ripples cost about .2 ms at 4K, and not in reading the texture: the rougher water scatters the rays, which then diverge through the BVH.
- **The sun.** A glint where the ray sees the sky, in the shadows of the buildings, brighter at grazing angles. The fresnel term of the facet of the ripples mixes the mirror with the color of the water.

Elevation
---------

The height of the ground is from the terrarium elevation tiles of the AWS terrain tiles (Mapzen), at zoom 12, fetched and decoded in the worker that also fetches the map tiles (`ElevationService.ts` in `tileFetchWorker.ts`), which hands each tile with its heights to a build worker. Each map tile gets a grid of 65 x 65 heights, 1 cell per pixel of the elevation tiles, relative to the ground at the projection center. The `elevation` toggle in the layers turns it off.

### Bad heights

The elevation tiles are a mix of sources, and some of them are wrong in ways that show:

- **False mountains** (`demSpikes.ts`). North of 60 degrees the source is ArcticDEM in places, a surface model from satellite stereo images whose matching fails on water: around Reykjavik the sea had blobs and needles of 300 to 1000 m that cast shadows across the city at sunset. They rise straight up from the ground around them, by up to 50 times the width of a pixel in 1 pixel; the steepest real walls in the data (El Capitan, Half Dome) stay under 13. A pixel more than 15 pixel widths (and 200 m) above a neighbour seeds a region, which grows over the blob and the low ramp beside it, and the region is filled in from the heights around it. A region of more than a sixteenth of the tile is a real massif and stays. Tested on the tiles around Reykjavik (blobs of up to 1010 m gone) and on 22 steep places from Yosemite to the Matterhorn and the fjords, where not a pixel changed.
- **The ellipsoid** (`arcticDem.ts`, `geoid.ts`). ArcticDEM's heights are above the WGS84 ellipsoid, not above the sea: Iceland was 66 m too high, its coasts walls of 66 m where the tiles fall back to a coarse source. A tile is ArcticDEM when its flat ground is about the geoid height above the z10 tile, which is the coarse source everywhere there; it then gets the geoid height off (EGM96 on a 1 degree grid). The airports of Reykjavik, Keflavik and Akureyri were 63 to 65 m too high and are within 3 m now. Only where the geoid is 40 m or more (Iceland, the Faroes, the south and east of Greenland): further down it can't be told from the offsets of the other sources.
- **The sea** (`seaMask.ts`). The grid points in the sea polygons of the vector tile get the height of the sea. The coastline is OpenStreetMap's, so the islands, sea stacks and cliffs keep their heights, and the points next to the land keep their slope down to the coast. The lakes are not flattened: their level isn't known.

The hills are not in the BVH. The rays still trace only the buildings and the trees, and a ray that goes down still misses. What the hills do to the light comes from height fields instead: the grid of a tile for its mesh, and a map of the ground around the camera, top down, for their shadows and their reflections in the water.

### The ground

The build worker makes from the grid of a tile (`terrainGrid.ts`):

- **the mesh**: a right triangulated irregular network (RTIN, as Martini), the 2 triangles of the tile split in halves again and again where a triangle is more than a tolerance off the heights. The error of a triangle is its grid point farthest from its plane, not only its middle point, which can add up to more than the tolerance over the levels. The tolerance is the level of detail: 1, 4 and 16 m, by the distance of the eye to the tile (level 1 from 1.5 tile sizes, the `terrainLod` param, level 2 from twice that, with some hysteresis). The vertices on the edge of a tile come from the heights of that edge alone (within 1 m), so 2 neighbours at different levels have the same ones. A point on an edge that only 1 of them needs is put on the line between them: no cracks.
- **the normals**: smooth, at the grid points from the heights around them (the grid has a ring of the neighbour tiles' heights, so both sides of a tile edge get the same ones), interpolated inside a triangle of the ground. A ground or layer vertex has its normal in the free .w of its vec4, x and z in 11 bits each, as an integer a float holds exactly (`terrainNormal.wgsl`). The water keeps the normal up, the buildings the flat one of the fragment shader.
- **the ground layers**: cut along the lines the triangles of the mesh split along before they are triangulated, so every piece lies on 1 triangle of the ground, and lifted to it. The far tiles (level 2) keep them flat while the ground atlas is on: it bakes them into a texture of material indices that the ground of those tiles reads.
- **the buildings**: from the lowest ground under the footprint, on the heights of level 0 at every level. A part over the ground (a tower on a podium) from the ground of the part around its center. A building that a tile edge cuts stands on the same ground in both tiles. Trees from the ground at their center.

The main thread keeps the same grids (`TerrainHeightField.ts`) for what moves over the ground: the cars stand on it, sheared along the slope under them, the orbit pivot eases to the ground under it, and the plane flies at its height over the ground, its pivot where the view ray meets the terrain.

Above the snow line the ground is snow: a height by latitude (`snowLine.ts`, 2.6 km in the Alps, 1 km in western Norway), broken up by noise and the slope (`snow.wgsl`). The glaciers of the land cover are drawn in the color of the snow.

### Light on a slope

- **Sun.** `n.l` with the smooth normal: the side of a hill away from the sun is dark without a ray.
- **Sky.** The sky rays of the ground are cosine weighted around its own normal, as on a roof, and the ones that go below the horizontal count as hitting the ground. So a slope sees the part of its lobe above the horizontal: .93 at 30 degrees, .75 at 60. The hills around a valley don't take sky light away; there is no ray that could hit them.
- **Level.** The ground takes its lightmap level as if its normal were up: the smooth normal changes when a tile switches its level of detail, and with it a pixel could tip to a level whose tiles aren't there yet.

### Hills in the sun

A hill shades the ground behind it, other hills, its own lower slopes and the buildings and trees in its shadow. The sun rays of the lightmap can't see it, so the shadow of the hills is a second term, multiplied with theirs (`TerrainSunMap.ts`, `terrainSunHeight.wgsl`, `terrainSun.wgsl`):

1. The ground is drawn top down into a map of 1024 x 1024 heights, centered under the camera, 1.25 times the view distance to a side of the center. It is the full grid of every tile, not the mesh that is drawn: at a sun 17 degrees high a coarse tile, 16 m off, moved the edges of its hills' shadows about 50 m when it switched its level.
2. The highest ground per cell of 4, 16, 64 and all texels, each from the one before.
3. Per texel, a march toward the sun: the height `H` a point there has to be at to see the sun over the ground, `H = max over s of (ground(x + s * toSun) - s * rise)`. Steps of 1 texel, longer far away (2% of the distance), a cell of 16 skipped when all its ground is below the line, and the march ends where the line is above the highest ground of the map.
4. The shading compares the height of the point with `H` at its place, interpolated bilinearly: 0 below it, 1 above it, smooth over the penumbra in between.

`H` is a max of continuous functions, so it is continuous too, and interpolated the edge of a shadow is a smooth curve. A depth map rendered from the sun (as this was before) jumps at every ridge, its edges are the texel grid, stretched into long stairs at a low sun. These texels lie on the ground and don't stretch.

The penumbra is the angular radius of the sun times the distance to the ridge that sets `H`: sharp at the foot of a cliff, wide in a valley behind a far ridge. The map is `rgba16float` so the sampler filters it in 1 fetch: the ground height in 2 channels (within 1 mm), `H` above the ground, and the penumbra. The point goes a quarter of a texel off its surface first, and a point below the ground of the map (on a coarser mesh) is taken up onto it, so a coarse tile doesn't shade itself.

The map is drawn again only when the sun moves, a tile comes or goes, or the camera drifts more than a fifth of the view distance from its center, the center snapped to the texel grid so the shadows don't crawl. The same term goes on the per pixel ray traced shadows and the cars. Low quality has the ground in its shadow cascades instead.

### Hills in the water

The reflection rays of the water trace the buildings and the trees. Where they miss, the same height map is marched for the hills, in world space, so the mountains beside and behind the view are in the lake too (`WaterTerrainHorizon.ts`, `terrainReflection.wgsl`, `terrainHorizonLookup.wgsl`).

A march per water pixel took .31 ms at 1080p with half the screen water under a hill, more than the rest of the shading. So the pixels share it: 1 march per block of 4 x 4 pixels, along the mirror ray of the flat water of the block, gives

- the horizon: the steepest angle at which the ground is in the way, a tangent.
- the color of the ground the mirror ray hits, found by bisection to 1/64 of a texel: shaded as the deferred shading does the ground, with the material from a top down map of the materials of the ground, the normal from the heights, the snow, the sun in the shadow of the hills and the light of an open sky. No lightmap: the shadows of the buildings aren't in the reflected hills.

Each water pixel then tilts its ray by the ripples and compares it with the horizons of the 4 blocks around it: it hits the ground where it goes up less steeply. The ray stays per pixel, so the edge of a hill in the water is as sharp as with a march per pixel. A ripple that turns the ray sideways looks the horizon up at the water that mirrors in that direction, on screen; without that the reflection of a hill ended in vertical streaks.

A horizon only has to be right for the rays near its mirror ray, so its march starts at the mirror ray tilted down by the most the ripples tilt it, skips the ground below that line a cell at a time, and ends once the line is above the highest ground. At 4K on an RTX 3080 that took the pass from .54 to .30 ms (Lugano), and from .21 to .105 in Stockholm. Where no ground is high enough above the water the shader is compiled without any of this.

A building in the mirror is in front of the hill, which shows only where the ray misses the buildings, with the fresnel term of the sky it takes the place of. A pixel with no water block around it (a creek) marches its own ray and only darkens.

### Limits

- The hills cast no sky shadow: a deep valley gets the sky light of the open plain.
- The shadows and reflections of the hills reach only as far as the map: 1.25 view distances from its center.
- Outside the US most sources are surface models, with the buildings in them: Amsterdam's center is a mound of some 12 m.

Ground atlas
------------

The ground layers of a tile are cut along every triangle of its ground, so a far tile is mostly triangles smaller than a pixel. The far tiles get their layers baked into 1 texture of 4096 x 4096 `r8uint` instead (`GroundAtlas.ts`): per texel the material of the top layer there, from above. The gBuffer draws only the ground mesh of such a tile, which looks its material up. The material and not a color: the shading takes the albedo and the snow from it as it does from the layers.

- **Slots.** 2 of 2048 texels, 4 of 1024, 8 of 512, 16 of 256 and 64 of 128. A tile in view takes the smallest slot whose texels are small enough on the screen at its nearest point (times the blur of the tilt shift there), a larger one when that tier is full, and keeps its layers when none is left. Not by distance: from high above, the tiles under the camera are far but sharp, and coarse texels showed as jagged edges there.
- **Bakes.** A tile is baked when it gets a slot, when its ground is built again at another level of detail, and all of them when a layer is switched on or off. A tile out of view keeps its slot until a tile in view needs it, so turning the camera bakes nothing again.
- **Flat layers.** The farthest tiles (level 2 of the ground) are built with their layers flat, not cut along the ground at all: about 5.5 ms of worker time less per tile. They always have a slot.

Looking down from 1812 m, the gBuffer pass went from .29 to .20 ms in Amsterdam, .32 to .22 in Berlin and .31 to .24 in Venice (4K, RTX 3080). The map of the materials of the ground for the hills in the water is drawn from it too.

Loading
-------

- **Workers.** 1 worker fetches (`tileFetchWorker.ts`): the vector tile and the elevation tiles of a map tile at once, the elevation tiles decoded once for all. When both are there the job goes to the first build worker that is free, which sends its result to the main thread itself. The main thread only asks for a tile and puts it on the GPU. Before, it fetched and decoded the elevation tiles itself (8 ms and more each, in the middle of a drag), and the workers stood still while a frame took long.
- **Ahead of the view.** The tiles in the view widened by 1.5 times (`PREFETCH_MARGIN`) are asked for too, after the ones in view. A tile asked for in view took 150 to 250 ms to be drawn. In a drag of 5 camera distances per second over Amsterdam, the seconds that tiles were in view while missing went from 11.3 to 2.9; in a turn of the camera in 3 s, from 18.5 to 8.4.
- **Per frame.** At most 4 MB of ground and 3 ms of the main thread go to the GPU per frame, 4 times that while a place first loads and the screen is still empty.
- **Shaders.** A missing pipeline is made with `createRenderPipelineAsync`: the frame draws without it until the driver has compiled it, instead of stopping.
- **Far trees.** The trees of a tile are left out of the gBuffer where its largest tree is less than 3 pixels on the screen (`treeCullPixels`). Their shadows and their sky visibility stay in the lightmap. On the Veluwe from 1.8 km the gBuffer went from .60 to .36 ms, the image .2 / 255 off on average.
- **Culling.** The tiles of the ground layers are culled to the frustum.

Devices
-------

iOS 27.2 (WebKit) can't compile `atomicCompareExchangeWeak`, which the lightmap update writes every texel and tile with. The renderer tries a shader with it at the start (`HAS_ATOMIC_CAS`); where it fails, the compare exchange is emulated with `atomicMax` toward a larger value and `atomicMin` toward a smaller one. That is exact unless another thread changed the word in between, and then at worst a sample is lost or 2 tiles race for 1 slot in a frame. Never a hang: a spinlock on `atomicExchange` lost the device on an iPhone. Elsewhere the native compare exchange stays inline at the call sites: wrapped in functions it crashed the GPU process of Chrome on a Galaxy S23 (Adreno). `?emulateCas` uses the emulation on desktop.

Data
----

Ground layers and building footprints with heights are OpenFreeMap vector tiles (OpenMapTiles schema, zoom 14), 1 request per tile, fetched, decoded and triangulated in workers. Addresses of clicked buildings are from Nominatim. The heights of the ground are the terrain tiles of Mapzen, see Elevation. © OpenFreeMap © OpenMapTiles, data © OpenStreetMap contributors. Terrain Tiles © Mapzen.

Running
-------

    npm i
    npm run dev

`npm run build` builds to `dist`, `npm run preview` serves it, `npm run typecheck` runs the type check.

To debug on a phone, open the page of the dev server with `?remote` (through a cloudflared quick tunnel, for an iPhone): it sends its console, its errors, its WebGPU errors and its fps to the dev server, and runs JavaScript sent from this machine:

    node tools/remote.mjs clients               the connected pages, their fps
    node tools/remote.mjs tail                  follow the log
    node tools/remote.mjs eval "return 1+1"     run code on the page, print the result
    node tools/remote.mjs screenshot out.jpg    the next frame of the canvas

The endpoints only answer requests to localhost, not through the tunnel.
