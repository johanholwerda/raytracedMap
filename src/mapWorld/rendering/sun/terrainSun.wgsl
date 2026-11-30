// The terrain in the way of the sun, from TerrainSunMap.ts: the ray traced sun shadows trace only the buildings and the
// trees (skyVisibilityTrace.wgsl), this adds the hills. The including shader declares
//   terrainSunMap : texture_2d<f32> (a map of the ground top down, per texel the height of the ground above
//   terrainSunHeightBase (x + w), the height a point there has to be at to see the sun above the ground (y) and the
//   half width of the penumbra there (z), world units, see pack of terrainSunHeight.wgsl), terrainSunSampler : sampler
//   (linear)
// and the uniforms terrainSunViewProjection (mat4x4<f32>, world to the map), terrainSunOffset and terrainSunHeightBase
// (f32), see TerrainSunMap.bind.

// 1 where no ground is between the point p (with normal n) and the sun, 0 behind a hill, soft over the penumbra: the
// height of p against the height the map has there, interpolated bilinearly. That height is continuous, so the edge is
// a smooth curve and not the texel grid. p goes off the surface along n by terrainSunOffset first (a part of a texel):
// the map has the ground interpolated between its texels, the triangles of the ground are a little off that. A wall goes
// up by it too: off a wall along its normal is sideways. A point below the ground of the map is taken up onto it (and
// off it by terrainSunOffset, as the ground there): the ground of a tile is drawn at a level of detail
// (WorldTileStreamer.terrainLevel), up to 16 m off the full grid of its heights the map has (TerrainSunMap). Compared as
// it is, the ground of a coarse level below the full grid shaded itself (2.5% of the far ground of the Inn valley in
// the afternoon). Where it is above, it stays: the buildings and the trees are above the ground too, they can't be told
// apart here. So the shadows on the coarse ground still move a little where it switches its level. Lit outside the map
fn getTerrainSunShadow(p : vec3<f32>, n : vec3<f32>) -> f32 {
  let q = p + (n + vec3<f32>(0.0, 1.0 - abs(n.y), 0.0)) * uniforms.terrainSunOffset;
  let clip = uniforms.terrainSunViewProjection * vec4<f32>(q, 1.0);
  // texture v runs down, ndc y up (as in the cascades)
  let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
  if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
    return 1.0;
  }
  // bilinear, by the sampler: H above the ground is linear in H, so H is interpolated as it was
  let m = textureSampleLevel(terrainSunMap, terrainSunSampler, uv, 0.0);
  let ground = uniforms.terrainSunHeightBase + m.x + m.w;
  let h = ground + m.y;
  let y = max(q.y, ground + uniforms.terrainSunOffset);
  // smoothstep(h - m.z, h + m.z, y), but without the edges falling together where the penumbra is 0 (subnormal in 16
  // bits): a division by 0
  let t = clamp((y - h) / max(2.0 * m.z, 1e-9) + 0.5, 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}
