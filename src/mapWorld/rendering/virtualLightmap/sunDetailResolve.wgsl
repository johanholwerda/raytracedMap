//The sun detail of the lightmap (sunDetail.wgsl, SunDetail.ts) in the shading: the sun visibility of a point in a
//penumbra of the lightmap from the detail texels around it. Needs sunDetail.wgsl, the binding sunDetailBuffer
//(array<u32>), and uniforms.searchCount and sunDetailRaysMax

//the slot of a detail tile, TILE_NONE when it isn't there
fn findSunDetailTile(surface: u32, level: u32, tile: vec2<u32>) -> u32 {
	let keySlot = getSunDetailTileKey(surface, level, tile);
	var index = keySlot.y;
	for(var i = 0u; i < uniforms.searchCount; i++){
		let existing = sunDetailBuffer[index];
		if(existing == keySlot.x){
			return index;
		}
		if(existing == 0u){
			break;
		}
		index = (index + 1u) % SUN_DETAIL_TILE_COUNT;
	}
	return TILE_NONE;
}

//the hits and the rays of a detail texel, 0 without its tile
fn loadSunDetail(tileIndex: u32, texel: vec2<u32>) -> vec2<f32> {
	if(tileIndex == TILE_NONE){
		return vec2(0.);
	}
	return vec2<f32>(unpackSunDetail(sunDetailBuffer[getSunDetailTexelIndex(tileIndex, texel)]));
}

//above this part of sunDetailRaysMax the texels of the bilinear blend weigh the same, as GATHER_COUNT_MAX of
//skyVisibilityResolve.wgsl
const SUN_DETAIL_GATHER_MAX = .25;
//the rays of the sun of the lightmap (the coarser texels) a point starts with while its detail texels have few, and
//the part of sunDetailRaysMax from which they no longer count
const SUN_DETAIL_PRIOR_RAYS = 4.;
const SUN_DETAIL_PRIOR_END = .25;

//The sun visibility at a surface point whose sky level is levelF, sun: the visibility of the lightmap there (x), in a
//penumbra (isSunPenumbra). The 4 detail texels around the point bilinearly, weighted by their rays, as gather of the
//sky; the lightmap's visibility counts as SUN_DETAIL_PRIOR_RAYS rays while they have few. y: the part of the result
//that is of the detail texels (0 without any)
fn getSunDetail(surface: Surface, levelF: f32, sun: f32) -> vec2<f32> {
	let level = getSunDetailLevel(levelF);
	let q = surface.position / getTexelSize(level) - .5;
	let f = fract(q);
	let texel0 = vec2<u32>(vec2<i32>(floor(q)) + vec2(TEXEL_OFFSET));
	let texel1 = texel0 + 1u;
	let t0 = texel0 / SUN_DETAIL_TILE_SIZE;
	let t1 = texel1 / SUN_DETAIL_TILE_SIZE;
	let i00 = findSunDetailTile(surface.id, level, t0);
	var i10 = i00;
	var i01 = i00;
	var i11 = i00;
	if(t1.x != t0.x){
		i10 = findSunDetailTile(surface.id, level, vec2(t1.x, t0.y));
		i11 = i10;
	}
	if(t1.y != t0.y){
		i01 = findSunDetailTile(surface.id, level, vec2(t0.x, t1.y));
		i11 = i01;
		if(t1.x != t0.x){
			i11 = findSunDetailTile(surface.id, level, t1);
		}
	}
	let l00 = loadSunDetail(i00, texel0);
	let l10 = loadSunDetail(i10, vec2(texel1.x, texel0.y));
	let l01 = loadSunDetail(i01, vec2(texel0.x, texel1.y));
	let l11 = loadSunDetail(i11, texel1);
	let rays = vec4(l00.y, l10.y, l01.y, l11.y);
	let bilinear = vec4((1. - f.x) * (1. - f.y), f.x * (1. - f.y), (1. - f.x) * f.y, f.x * f.y);
	let weights = bilinear * min(rays, vec4(uniforms.sunDetailRaysMax * SUN_DETAIL_GATHER_MAX));
	let weight = dot(weights, vec4(1.));
	if(weight == 0.){
		return vec2(sun, 0.);
	}
	let visibility = dot(vec4(l00.x, l10.x, l01.x, l11.x) / max(rays, vec4(1.)), weights) / weight;
	let count = dot(bilinear, rays);
	let prior = SUN_DETAIL_PRIOR_RAYS * max(1. - count / (uniforms.sunDetailRaysMax * SUN_DETAIL_PRIOR_END), 0.);
	return vec2((visibility * count + sun * prior) / (count + prior), count / (count + prior));
}
