// The gBuffer of MapWorld, see MapGBuffer.ts and the packing in mapGBufferPacking.wgsl. The targets are cleared to 0
// and the depth to 0 (reversed), which is the sky. The camera distance is the depth.
// WALLS: the buildings and the trees, with the lightmap attribute (see city/cityLayout.ts) and in .w the feature id for
// the selection highlight, or on a tree its palette entry (see map/worldTrees.ts), with the flat normal of the triangle.
// Without it the ground layers and the ground quad, on the ground chart of the lightmap, with the smooth normal of the
// terrain in .w (see terrainNormal.wgsl).
// SNOW: the ground and the layers the snow lies on: above the snow line (getSnowField of snow.wgsl, included with the
// define) the pixel takes snowMaterial instead, a hard edge the TAA antialiases like the edges of the geometry. See
// MapGeometry.setSnow.

struct VertexInput {
#ifdef WALLS
  // unorm16: position * positionScale + positionOffset, see quantizeVertices in worldGeometryCore.ts
  @location(0) position : vec4<f32> /* unorm16 */,
  // a wall: its atlas position (u, v); a roof: (roof chart, -1). See buildBuildings in worldGeometryCore.ts
  @location(1) lightmap : vec2<f32>,
#else
  @location(0) position : vec4<f32>,
#endif
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  // the position relative to the camera: the difference of 2 close f32 positions is exact, the world position far from
  // the projection center is not (the atlas position along a wall below)
  @location(0) relative : vec3<f32>,
#ifdef WALLS
  // flat: the attribute of the first vertex of the triangle, on a wall the start of it (its bottom corner, in corner),
  // see buildBuildings in worldGeometryCore.ts
  @location(1) @interpolate(flat) lightmap : vec2<f32>,
  @location(2) @interpolate(flat) selected : u32,
  @location(3) @interpolate(flat) material : u32,
  // relative to the camera, like relative
  @location(4) @interpolate(flat) corner : vec3<f32>,
#else
  // the smooth normal of the ground, see terrainNormal.wgsl
  @location(1) normal : vec3<f32>,
#endif
};

struct Uniforms {
  viewProjection : mat4x4<f32>,
  cameraPosition : vec3<f32>,
  // the index of the albedo in the palette of MapGBuffer
  material : u32,
  // the step of the wall atlas positions, see MapGBuffer.atlasStep
  atlasStep : f32,
  // the global id of the selected building (slot * 65536 + feature id), -1 for none. tileID: the slot of the mesh
  selectedID : i32,
  tileID : u32,
  // the map tile of the mesh (x, y), whose wall atlas the walls are on, see getWallSurfaceId
  wallTile : vec2<f32>,
  // the palette index of the first tree color (the trunk), see MapGeometry
  treeMaterial : u32,
  // WALLS: the decoding of the unorm16 vertices of the mesh, see quantizeVertices in worldGeometryCore.ts
  positionScale : vec4<f32>,
  positionOffset : vec4<f32>,
#ifndef WALLS
  // of the depth of this pass, see MapGBuffer.depthParams: 1 / the view depth is depth * x + y
  depthParams : vec2<f32>,
  // x: how far (world units) the ground can be in front of a building (of view depth) or above a roof (of height) that
  // still covers it, 0: no buildings. y: up to this far in front of the roof (of view depth). See buildingDepth
  buildingBias : vec2<f32>,
#endif
#ifdef SNOW
  // the material of the snow (that of the glaciers), the snow line in world y, how far (m) the noise moves it, and the
  // meters per world unit
  snowMaterial : u32,
  snowLine : f32,
  snowNoise : f32,
  snowMetersPerUnit : f32,
#endif
#ifdef GROUND_ATLAS
  // the tile of this draw: its rect in world xz (minX, minZ), 1 / its size, and its slot in groundAtlas (corner and size
  // in texels), see GroundAtlas.ts
  atlasTileMin : vec2<f32>,
  atlasTileScale : vec2<f32>,
  atlasSlot : vec2<f32>,
  atlasSlotSize : f32,
  // a bit per palette index: the snow lies on that layer
  snowyMaterials : u32,
  // a bit per palette index: the water, which is flat however the coarse ground mesh under it slopes (as the draped
  // water layers of the near tiles, NO_NORMAL in terrainGrid.ts)
  waterMaterials : u32,
#endif
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;

#ifndef WALLS
// The depth of the buildings alone (MapGBuffer.render draws them first, then copies the depth). The ground and its
// layers leave the pixels where a building is less than buildingBias.x behind them to it, so they don't stick out of a
// building they are just above (a roof under a coarse ground mesh, a wall on a slope), while a hill further in front of
// it still covers it. A test in this shader, not a depth bias: the depth this pass stores stays that of the surface of
// the pixel, which the readers make its position of
@group(0) @binding(2) var buildingDepth : texture_depth_2d;
// Target 0 of the buildings alone, for their normal (getGBufferNormal). Along a ray that skims the ground, the ground a
// meter above a roof is many meters in front of it: where the building behind the ground is a roof, the ground also
// leaves the pixel to it while it is less than buildingBias.x of height above the point of the roof on the ray (the
// roof is flat, so that is its height above the roof), up to buildingBias.y in front of it. Not on a wall, whose part
// under the ground would then show through the ground in front of it
@group(0) @binding(3) var buildingSurface : texture_2d<u32>;
#endif

#ifdef GROUND_ATLAS
// GROUND_ATLAS: the ground mesh of a far tile, with the material of its layers from the atlas (the palette index + 1, 0:
// the ground itself), see GroundAtlas.ts. With SNOW
@group(0) @binding(1) var groundAtlas : texture_2d<u32>;
#endif

#ifdef SNOW
// whether the snow can be anywhere in view (MapGeometry.setSnow): off, the pipeline has none of its code
override SNOW_IN_SCENE : bool = false;
#endif

// the .w of a tree vertex with palette entry k is TREE_MATERIAL_BASE_ID - k, see map/worldTrees.ts
const TREE_MATERIAL_BASE_ID = -2.0;

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
#ifdef WALLS
  let q = input.position * uniforms.positionScale;
  // the offset minus the camera first: the 2 are close, so that is exact
  output.relative = q.xyz + (uniforms.positionOffset.xyz - uniforms.cameraPosition);
  output.position = uniforms.viewProjection * vec4<f32>(q.xyz + uniforms.positionOffset.xyz, 1.0);
  output.lightmap = input.lightmap;
  output.corner = output.relative;
  // like shading.wgsl with FEATURE_IDS
  let featureId = round(q.w + uniforms.positionOffset.w);
  output.selected = 0u;
  if (featureId >= 0.0 && uniforms.selectedID >= 0) {
    let globalId = uniforms.tileID * 65536u + u32(featureId + 0.5);
    output.selected = select(0u, 1u, globalId == u32(uniforms.selectedID));
  }
  output.material = uniforms.material;
  if (featureId < TREE_MATERIAL_BASE_ID + 0.5) {
    output.material = uniforms.treeMaterial + u32(TREE_MATERIAL_BASE_ID - featureId + 0.5);
  }
#else
  output.position = uniforms.viewProjection * vec4<f32>(input.position.xyz, 1.0);
  output.relative = input.position.xyz - uniforms.cameraPosition;
  output.normal = decodeTerrainNormal(input.position.w);
#endif
  return output;
}

struct FragmentOutput {
  @location(0) surface : vec2<u32>,
  @location(1) atlas : u32,
}

@fragment
fn fs_main(input : VertexOutput) -> FragmentOutput {
#ifdef WALLS
  // the flat normal facing the camera
  var n = normalize(cross(dpdx(input.relative), dpdy(input.relative)));
  if (dot(n, input.relative) > 0.0) {
    n = -n;
  }
#else
  if (uniforms.buildingBias.x > 0.) {
    // the view depths of the building (b) and this fragment (g) from their depths: b - g < bias as 1/g - 1/b < bias / (g * b),
    // where 1/g - 1/b is the difference of the 2 depths times depthParams.x: exact, no cancellation. A fragment behind
    // the building goes too, which the depth test drops anyway
    let coord = vec2<u32>(input.position.xy);
    let building = textureLoad(buildingDepth, coord, 0);
    let invDepth = vec2(input.position.z, building) * uniforms.depthParams.x + uniforms.depthParams.y;
    let behind = (input.position.z - building) * uniforms.depthParams.x;
    if (building > 0. && behind < uniforms.buildingBias.y * invDepth.x * invDepth.y) {
      var covered = behind < uniforms.buildingBias.x * invDepth.x * invDepth.y;
      if (!covered) {
        // the height of this fragment above the point of the building on its ray: the y of that point is relative.y * b / g
        let above = -input.relative.y * behind / invDepth.y;
        covered = above < uniforms.buildingBias.x && unpackGBufferNormal(textureLoad(buildingSurface, coord, 0).y).y > .5;
      }
      if (covered) {
        discard;
      }
    }
  }
  var n = normalize(input.normal);
#endif
  var id = SURFACE_GROUND;
  var atlas = vec2<u32>(0u);
  var selected = false;
  var material = uniforms.material;
#ifdef WALLS
  // on a wall the atlas position of its start corner plus the distance along the wall and the height over the corner
  var lightmap = vec4<f32>(input.lightmap.x, 0.0, -1.0, -1.0);
  if (input.lightmap.y >= 0.0) {
    lightmap = vec4<f32>(input.lightmap + vec2<f32>(length(input.relative.xz - input.corner.xz), input.relative.y - input.corner.y), uniforms.wallTile);
  }
  let surface = getAttributeSurface(lightmap, input.relative + uniforms.cameraPosition);
  id = surface.id;
  // a roof is on world xz, like the ground: only a wall stores its position
  if ((id & SURFACE_WALL) != 0u) {
    atlas = vec2<u32>(clamp(round(surface.position / uniforms.atlasStep), vec2(0.), vec2(f32(GBUFFER_ATLAS_MAX))));
  }
  selected = input.selected != 0u;
  material = input.material;
#endif
  var snowy = true;
#ifdef GROUND_ATLAS
  {
    let world = input.relative + uniforms.cameraPosition;
    let uv = clamp((world.xz - uniforms.atlasTileMin) * uniforms.atlasTileScale, vec2(0.), vec2(1.));
    let size = u32(uniforms.atlasSlotSize);
    let texel = vec2<u32>(uniforms.atlasSlot) + min(vec2<u32>(uv * uniforms.atlasSlotSize), vec2(size - 1u));
    let baked = textureLoad(groundAtlas, texel, 0).x;
    if (baked != 0u) {
      material = baked - 1u;
      snowy = ((uniforms.snowyMaterials >> material) & 1u) != 0u;
      if (((uniforms.waterMaterials >> material) & 1u) != 0u) {
        n = vec3(0., 1., 0.);
      }
    }
  }
#endif
#ifdef SNOW
  if (SNOW_IN_SCENE && snowy) {
    let world = input.relative + uniforms.cameraPosition;
    if (isSnowPossible(world.y, uniforms.snowLine, uniforms.snowNoise, uniforms.snowMetersPerUnit)
      && getSnowField(world, n, uniforms.snowLine, uniforms.snowNoise, uniforms.snowMetersPerUnit) > 0.) {
      material = uniforms.snowMaterial;
    }
  }
#endif
  let g = packGBuffer(id, n, material, selected, atlas);
  return FragmentOutput(g.xy, g.z);
}
