//The sun detail of the virtual lightmap, see SunDetail.ts: sun visibility only, in texels sunDetailShift levels finer
//than the ones of the sky, where the sun of the lightmap is between lit and shadowed (a shadow edge or a penumbra). A
//hash table of tiles of its own (SUN_DETAIL_TILE_SIZE x SUN_DETAIL_TILE_SIZE texels) in 1 buffer, sunDetailBuffer:
//the keys of the tiles (SUN_DETAIL_TILE_COUNT words), the frame each was last used in (as many), then the texels of
//each tile. A texel is 1 word: the sun rays that reached the sun (bits 0-15) and the sun rays (16-31).
//Included by the update (updateSunDetail.wgsl) and by the shading (with sunDetailResolve.wgsl). Needs
//cityLightmap.wgsl and uniforms.sunDetailShift

//the tile slots of the hash table, set by SunDetail
override SUN_DETAIL_TILE_COUNT: u32 = 131072u;
//texels along the side of a tile: the shadow edges are thin, a tile of the sky's size would be mostly texels no pixel
//reads
const SUN_DETAIL_TILE_SIZE = 4u;
const SUN_DETAIL_TEXELS_PER_TILE = SUN_DETAIL_TILE_SIZE * SUN_DETAIL_TILE_SIZE;
//the sun visibility of the lightmap that counts as lit or as shadowed, with a margin for the rounding of its blends
const SUN_DETAIL_MARGIN = 1e-3;

//the start of the frames the tiles were last used in, and of the texels, in sunDetailBuffer
fn getSunDetailTimeStart() -> u32 {
	return SUN_DETAIL_TILE_COUNT;
}

fn getSunDetailTexelStart() -> u32 {
	return 2u * SUN_DETAIL_TILE_COUNT;
}

//the sun of the lightmap (visibility, paths: zw of getLightmapChannels) is between lit and shadowed: the detail is
//sampled and read there
fn isSunPenumbra(sun: vec2<f32>) -> bool {
	return sun.y > 0. && sun.x > SUN_DETAIL_MARGIN && sun.x < 1. - SUN_DETAIL_MARGIN;
}

//the level of the detail texels of a point whose sky is at levelF, see SunDetail.shift
fn getSunDetailLevel(levelF: f32) -> u32 {
	return u32(max(levelF - uniforms.sunDetailShift, 0.));
}

//the checksum (never 0, an empty slot) and the first slot of a detail tile
fn getSunDetailTileKey(surface: u32, level: u32, tile: vec2<u32>) -> vec2<u32> {
	let key = max(tileHash(tile.x ^ tileHash(tile.y ^ tileHash(surface ^ tileHash(level ^ 0x5D3Au)))), 1u);
	let slot = tilePcg(tile.x + tilePcg(tile.y + tilePcg(surface + tilePcg(level + 0x5D3Au))));
	return vec2(key, slot % SUN_DETAIL_TILE_COUNT);
}

//the index in sunDetailBuffer of a texel of the tile at tileIndex
fn getSunDetailTexelIndex(tileIndex: u32, texel: vec2<u32>) -> u32 {
	let t = texel % SUN_DETAIL_TILE_SIZE;
	return getSunDetailTexelStart() + (tileIndex * SUN_DETAIL_TILE_SIZE + t.y) * SUN_DETAIL_TILE_SIZE + t.x;
}

//the hits and the rays of a texel word
fn unpackSunDetail(word: u32) -> vec2<u32> {
	return vec2(word & 0xFFFFu, word >> 16u);
}
