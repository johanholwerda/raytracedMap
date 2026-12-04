//The update of the sun detail of the lightmap (sunDetail.wgsl, see SunDetail.ts), after the update of the lightmap
//itself (updateVirtualLightmap.wgsl), 2 passes:
//1 claim_main: a cell of SUN_DETAIL_CELL_SIZE pixels takes a random pixel of it. Where the sun of the lightmap there
//  (the lookup of the shading, 1 level picked by noise) is between lit and shadowed, it finds or inserts the detail tile
//  of the point, and when its texel still takes rays, the cell goes in the list of the cells that trace (sunDetailCells).
//  A texel takes sunDetailRaysMax rays, agreeingRaysMax while they all agree
//2 trace_main: per cell of the list sunDetailSampleCount rays to points on the disc of the sun (a thread each), added
//  to its texel with 1 atomicAdd: a texel counts the rays, so it needs no compare exchange
//No bids as the lightmap's: a detail texel is about a cell or smaller, so seldom 2 cells on it in a frame, and then
//both add their rays. A tile that a change of the city (CityScene) may have put in another shadow since it was last
//used is cleared before its rays, see useTile.
//Needs hash.wgsl, r2.wgsl, cameraRay.wgsl, cityLightmapSurface.wgsl, mapGBufferPacking.wgsl, cityLightmap.wgsl,
//skyVisibilityTexel.wgsl, skyVisibilityResolve.wgsl (the lookup of the lightmap), skyVisibilityTrace.wgsl and
//sunDetail.wgsl

override WORK_GROUP_SIZE_X: u32;
override WORK_GROUP_SIZE_Y: u32;
//the pixels along the side of a cell
override SUN_DETAIL_CELL_SIZE: u32;
//the threads of a workgroup of trace_main
const SUN_DETAIL_TRACE_GROUP = 64u;

struct Uniforms {
	resolution : vec2<f32>,
	inverseProjection : mat4x4<f32>,
	inverseView : mat4x4<f32>,
	viewProjection : mat4x4<f32>,
	cameraPosition : vec3<f32>,
	frame : u32,
	//the level of the texels, see cityLightmap.wgsl
	pixelSize : f32,
	pixelScale : f32,
	texelsPerPixel : f32,
	texelSizeMin : f32,
	levelAngle : f32,
	blurSlope : f32,
	blurMax : f32,
	blurTexelScale : f32,
	//the lookup of the lightmap, see skyVisibilityResolve.wgsl
	searchCount : u32,
	accumulationMax : f32,
	ancestorWeight : f32,
	levelBlend : f32,
	//see MapGBuffer
	atlasStep : f32,
	depthParams : vec2<f32>,
	//the city the rays trace and its changes, see CityScene.bind
	cityTileCount : u32,
	cityRoot : u32,
	changeCount : u32,
	changeEnd : u32,
	//toward the sun, and the angular radius of its disc
	sunDirection : vec3<f32>,
	sunRadius : f32,
	//the frames a tile has to be unused before another can take its place, see VirtualLightmap.getEvictFrames
	evictFrames : u32,
	//the levels the detail texels are finer than the sky's, see SunDetail.shift
	sunDetailShift : f32,
	//the rays a detail texel takes at most, and from which it no longer counts as converging
	sunDetailRaysMax : f32,
	sunDetailConvergedRays : f32,
	//the rays of a cell per frame, the threads of trace_main per cell: a divisor of SUN_DETAIL_TRACE_GROUP
	sunDetailSampleCount : u32,
	//the rays a detail texel takes at most while they all agree (all reached the sun or none did), at most
	//sunDetailRaysMax, see claim_main
	agreeingRaysMax : f32,
}

const SUN_RAY_BIAS = 1e-4;
const TAU : f32 = 6.28318530718;

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
//the detail tiles, see sunDetail.wgsl
@group(0) @binding(1) var<storage, read_write> sunDetailBuffer : array<atomic<u32>>;
//the lightmap, read as the shading reads it
@group(0) @binding(2) var<storage, read> tileBuffer : array<u32>;
@group(0) @binding(3) var<storage, read> lightingBuffer : array<u32>;
@group(0) @binding(4) var<storage, read> cityBuffer : array<vec4<f32>>;
//per cell that traces 2 words: the cell (x | y << 16) and the index of its texel in sunDetailBuffer
@group(0) @binding(5) var<storage, read_write> sunDetailCells : array<u32>;
//the workgroups of trace_main (x, y, z), the cells that trace, the ones of them whose texel has fewer than
//sunDetailConvergedRays rays (or than the rays it takes, when those are fewer), the cells in a penumbra (whether they
//got a tile or not), 6 unused, and in 7 the tiles inserted in an empty slot since the detail was cleared (the host
//clears 0 to 6 every frame)
@group(0) @binding(6) var<storage, read_write> sunDetailArgs : array<atomic<u32>, 8>;
@group(0) @binding(7) var gBufferTexture: texture_2d<u32>;
@group(0) @binding(8) var gBufferAtlasTexture: texture_2d<u32>;
@group(0) @binding(9) var gBufferDepth: texture_depth_2d;
@group(0) @binding(10) var blueNoiseTexture: texture_2d<f32>;

//the pixel a cell samples this frame and its surface point. valid is false for the sky and outside the screen
struct DetailPoint {
	valid : bool,
	worldPosition : vec3<f32>,
	n : vec3<f32>,
	surface : Surface,
}

//a random pixel of the cell, the same one in both passes of a frame
fn getDetailPoint(cellID: vec2<u32>) -> DetailPoint {
	var point: DetailPoint;
	point.valid = false;
	let rand = hash34uf(vec3<u32>(cellID, uniforms.frame ^ 0x5D3A5D3Au)).zw;
	let coord = cellID * SUN_DETAIL_CELL_SIZE + vec2<u32>(rand * f32(SUN_DETAIL_CELL_SIZE));
	if(coord.x >= u32(uniforms.resolution.x) || coord.y >= u32(uniforms.resolution.y)){
		return point;
	}
	let g0 = textureLoad(gBufferTexture, coord, 0).xy;
	if(g0.x == SURFACE_NONE){
		return point;
	}
	let g = vec3(g0, textureLoad(gBufferAtlasTexture, coord, 0).x);
	point.n = getGBufferNormal(g);
	let uv = (vec2<f32>(coord) + .5) / uniforms.resolution;
	let d = getGBufferDistance(textureLoad(gBufferDepth, coord, 0), uv, uniforms.inverseProjection, uniforms.depthParams);
	point.worldPosition = depthToPosition(d, uv * 2. - 1.);
	point.surface = getGBufferSurface(g, point.worldPosition, uniforms.atlasStep);
	point.valid = true;
	return point;
}

//whether a ray from p to a point on the disc of the sun can pass through a box, as in updateVirtualLightmap.wgsl
fn sunPassesBox(p: vec3<f32>, boxMin: vec3<f32>, boxMax: vec3<f32>) -> bool {
	let l = uniforms.sunDirection;
	if(l.y <= 0.){
		return false;
	}
	let margin = uniforms.sunRadius * max(boxMax.y - p.y, 0.) / l.y;
	let inverse = 1. / select(l, vec3(1e-6), abs(l) < vec3(1e-6));
	let t0 = (boxMin - margin - p) * inverse;
	let t1 = (boxMax + margin - p) * inverse;
	let near = min(t0, t1);
	let far = max(t0, t1);
	return max(max(near.x, near.y), max(near.z, 0.)) <= min(far.x, min(far.y, far.z));
}

//a tile of the city came or went after frame after where it can shadow p, see getChangeFrames in
//updateVirtualLightmap.wgsl
fn sunChangedSince(p: vec3<f32>, after: u32) -> bool {
	for(var i = 0u; i < uniforms.changeCount; i++){
		let a = cityBuffer[CITY_CHANGE_START + i * 2u];
		if(bitcast<u32>(a.w) <= after){
			continue;
		}
		let b = cityBuffer[CITY_CHANGE_START + i * 2u + 1u];
		if(sunPassesBox(p, a.xyz, b.xyz)){
			return true;
		}
	}
	return false;
}

#ifndef HAS_ATOMIC_CAS
//the compare exchange of a word of sunDetailBuffer without the native one, as casTile of updateVirtualLightmap.wgsl
struct CasResult {
	old_value : u32,
	exchanged : bool,
}

fn casDetail(index: u32, compare: u32, value: u32) -> CasResult {
	if(value == compare){
		let old = atomicLoad(&sunDetailBuffer[index]);
		return CasResult(old, old == compare);
	}
	var old : u32;
	if(value > compare){
		old = atomicMax(&sunDetailBuffer[index], value);
	} else {
		old = atomicMin(&sunDetailBuffer[index], value);
	}
	return CasResult(old, old == compare || (old > min(compare, value) && old < max(compare, value)));
}
#endif

fn clearTile(index: u32) {
	let start = getSunDetailTexelIndex(index, vec2(0u));
	for(var t = 0u; t < SUN_DETAIL_TEXELS_PER_TILE; t++){
		atomicStore(&sunDetailBuffer[start + t], 0u);
	}
}

//the tile at index is used this frame by the point p. The first use of a frame clears it when a change of the city
//since its last use can shadow p: its rays are of the buildings of before
fn useTile(index: u32, p: vec3<f32>) {
	let frame = uniforms.frame;
	let last = atomicMax(&sunDetailBuffer[getSunDetailTimeStart() + index], frame);
	if(last < frame && uniforms.changeCount > 0u && last < uniforms.changeEnd && sunChangedSince(p, last)){
		clearTile(index);
	}
}

//the slot of a detail tile, inserted when it isn't there: in an empty slot of its probe sequence, else in place of the
//tile there that was used longest ago, more than evictFrames ago. TILE_NONE when there is no such slot
fn findOrInsertTile(surface: u32, level: u32, tile: vec2<u32>, p: vec3<f32>) -> u32 {
	let keySlot = getSunDetailTileKey(surface, level, tile);
	let key = keySlot.x;
	var index = keySlot.y;
	var i = 0u;
	for(; i < uniforms.searchCount; i++){
		let existing = atomicLoad(&sunDetailBuffer[index]);
		if(existing == key){
			useTile(index, p);
			return index;
		}
		if(existing == 0u){
			break;
		}
		index = (index + 1u) % SUN_DETAIL_TILE_COUNT;
	}
	//the empty slots from there on
	for(; i < uniforms.searchCount; i++){
#ifdef HAS_ATOMIC_CAS
		let cmp = atomicCompareExchangeWeak(&sunDetailBuffer[index], 0u, key);
#else
		let cmp = casDetail(index, 0u, key);
#endif
		if(cmp.exchanged){
			atomicAdd(&sunDetailArgs[7], 1u);
		}
		if(cmp.exchanged || cmp.old_value == key){
			atomicMax(&sunDetailBuffer[getSunDetailTimeStart() + index], uniforms.frame);
			return index;
		}
		index = (index + 1u) % SUN_DETAIL_TILE_COUNT;
	}
	//full: the oldest unused tile of the sequence
	let frame = uniforms.frame;
	var evictIndex = TILE_NONE;
	var evictKey = 0u;
	var evictAge = uniforms.evictFrames;
	index = keySlot.y;
	for(var s = 0u; s < uniforms.searchCount; s++){
		let existing = atomicLoad(&sunDetailBuffer[index]);
		let age = frame - min(atomicLoad(&sunDetailBuffer[getSunDetailTimeStart() + index]), frame);
		if(age > evictAge){
			evictAge = age;
			evictIndex = index;
			evictKey = existing;
		}
		index = (index + 1u) % SUN_DETAIL_TILE_COUNT;
	}
	if(evictIndex == TILE_NONE){
		return TILE_NONE;
	}
#ifdef HAS_ATOMIC_CAS
	let cmp = atomicCompareExchangeWeak(&sunDetailBuffer[evictIndex], evictKey, key);
#else
	let cmp = casDetail(evictIndex, evictKey, key);
#endif
	if(cmp.exchanged){
		atomicMax(&sunDetailBuffer[getSunDetailTimeStart() + evictIndex], frame);
		clearTile(evictIndex);
		return evictIndex;
	}
	return select(TILE_NONE, evictIndex, cmp.old_value == key);
}

var<workgroup> claimCount: atomic<u32>;
var<workgroup> claimNoisy: atomic<u32>;
var<workgroup> claimPenumbra: atomic<u32>;
var<workgroup> claimBase: u32;

@compute @workgroup_size(WORK_GROUP_SIZE_X, WORK_GROUP_SIZE_Y, 1)
fn claim_main(
	@builtin(global_invocation_id) GlobalInvocationID : vec3<u32>,
	@builtin(local_invocation_index) localIndex : u32
) {
	if(localIndex == 0u){
		atomicStore(&claimCount, 0u);
		atomicStore(&claimNoisy, 0u);
		atomicStore(&claimPenumbra, 0u);
	}
	workgroupBarrier();
	let cellID = GlobalInvocationID.xy;
	var texelIndex = TILE_NONE;
	var local = 0u;
	let point = getDetailPoint(cellID);
	if(point.valid && dot(point.n, uniforms.sunDirection) > 0.){
		let levelF = getSurfaceLevel(point.surface.id, point.worldPosition, point.n);
		//1 of the 2 levels the shading blends, picked by noise: half the lookups, and either is a penumbra about where
		//the blend of both is
		let noise = hash34uf(vec3<u32>(cellID, uniforms.frame ^ 0x9E3779B9u)).x;
		let sun = getLightmapChannelsStochastic(point.surface, levelF, noise, true).zw;
		if(isSunPenumbra(sun)){
			atomicAdd(&claimPenumbra, 1u);
			let level = getSunDetailLevel(levelF);
			let texel = getTexel(point.surface, level);
			let tileIndex = findOrInsertTile(point.surface.id, level, texel / SUN_DETAIL_TILE_SIZE, point.worldPosition);
			if(tileIndex != TILE_NONE){
				let index = getSunDetailTexelIndex(tileIndex, texel);
				let hitsRays = unpackSunDetail(atomicLoad(&sunDetailBuffer[index]));
				let rays = f32(hitsRays.y);
				//a texel whose rays all agree (all reached the sun or none did) takes fewer: it is all lit or all
				//shadowed, as half of the texels are (Amsterdam, sunset, 4K, High), and those took half of the rays.
				//A third fewer rays, the trace 17% faster
				let agree = hitsRays.x == 0u || hitsRays.x == hitsRays.y;
				let raysMax = select(uniforms.sunDetailRaysMax, min(uniforms.agreeingRaysMax, uniforms.sunDetailRaysMax), agree);
				if(rays < raysMax){
					texelIndex = index;
					local = atomicAdd(&claimCount, 1u);
					if(rays < min(uniforms.sunDetailConvergedRays, raysMax)){
						atomicAdd(&claimNoisy, 1u);
					}
				}
			}
		}
	}
	workgroupBarrier();
	if(localIndex == 0u){
		let count = atomicLoad(&claimCount);
		if(count > 0u){
			claimBase = atomicAdd(&sunDetailArgs[3], count);
		}
		let noisy = atomicLoad(&claimNoisy);
		if(noisy > 0u){
			atomicAdd(&sunDetailArgs[4], noisy);
		}
		let penumbra = atomicLoad(&claimPenumbra);
		if(penumbra > 0u){
			atomicAdd(&sunDetailArgs[5], penumbra);
		}
	}
	workgroupBarrier();
	if(texelIndex == TILE_NONE){
		return;
	}
	let index = claimBase + local;
	sunDetailCells[index * 2u] = cellID.x | (cellID.y << 16u);
	sunDetailCells[index * 2u + 1u] = texelIndex;
	if(index % (SUN_DETAIL_TRACE_GROUP / uniforms.sunDetailSampleCount) == 0u){
		atomicAdd(&sunDetailArgs[0], 1u);
	}
	if(index == 0u){
		atomicStore(&sunDetailArgs[1], 1u);
		atomicStore(&sunDetailArgs[2], 1u);
	}
}

//2 uniform random numbers for sample index, as getBlueNoise of updateVirtualLightmap.wgsl
fn getBlueNoise(coord: vec2<u32>, index: u32, dimension: u32) -> vec2<f32> {
	let size = textureDimensions(blueNoiseTexture);
	let offset = vec2<u32>(getR2(dimension + 1u) * vec2<f32>(size));
	let start = textureLoad(blueNoiseTexture, (coord + offset) % size, 0).xy;
	return fract(start + getR2(index));
}

//the direction of sun ray index of a texel: toward a point on the disc of the sun, as getSunRay of
//updateVirtualLightmap.wgsl
fn getSunRay(seed: vec2<u32>, index: u32) -> vec3<f32> {
	let l = uniforms.sunDirection;
	let r = getBlueNoise(seed, index, 1u);
	let t = normalize(cross(l, select(vec3(0., 1., 0.), vec3(1., 0., 0.), abs(l.y) > .5)));
	let b = cross(l, t);
	let radius = uniforms.sunRadius * sqrt(r.x);
	let phi = TAU * r.y;
	return normalize(l + (t * cos(phi) + b * sin(phi)) * radius);
}

//the seed of the random numbers of a texel: its place in the tiles
fn getDetailSeed(texelIndex: u32) -> vec2<u32> {
	let i = texelIndex - getSunDetailTexelStart();
	let t = vec2(i % SUN_DETAIL_TILE_SIZE, (i / SUN_DETAIL_TILE_SIZE) % SUN_DETAIL_TILE_SIZE);
	let tile = i / SUN_DETAIL_TEXELS_PER_TILE;
	return t + vec2(tile % 64u, (tile / 64u) % 64u) * SUN_DETAIL_TILE_SIZE;
}

var<workgroup> traceHits: array<u32, SUN_DETAIL_TRACE_GROUP>;
var<workgroup> traceCellCount: u32;

@compute @workgroup_size(SUN_DETAIL_TRACE_GROUP, 1, 1)
fn trace_main(
	@builtin(global_invocation_id) GlobalInvocationID : vec3<u32>,
	@builtin(local_invocation_index) localIndex : u32
) {
	let lanes = uniforms.sunDetailSampleCount;
	let cell = GlobalInvocationID.x / lanes;
	let lane = GlobalInvocationID.x % lanes;
	if(localIndex == 0u){
		traceCellCount = atomicLoad(&sunDetailArgs[3]);
	}
	workgroupBarrier();
	var hit = 0u;
	var texelIndex = TILE_NONE;
	if(cell < traceCellCount){
		let packed = sunDetailCells[cell * 2u];
		texelIndex = sunDetailCells[cell * 2u + 1u];
		let point = getDetailPoint(vec2(packed & 0xFFFFu, packed >> 16u));
		if(point.valid){
			//the rays the texel took so far: they walk its sequence of points on the sun
			let rays = unpackSunDetail(atomicLoad(&sunDetailBuffer[texelIndex])).y;
			let rd = getSunRay(getDetailSeed(texelIndex), rays + lane);
			let d = distance(point.worldPosition, uniforms.cameraPosition);
			let ro = point.worldPosition + point.n * max(MIN_DIST, d * SUN_RAY_BIAS);
			//into the surface: a miss without a trace, as in trace_main of updateVirtualLightmap.wgsl
			if(dot(point.n, rd) > 0. && !isOccluded(ro, rd)){
				hit = 1u;
			}
		}else{
			texelIndex = TILE_NONE;
		}
	}
	traceHits[localIndex] = hit;
	workgroupBarrier();
	if(texelIndex == TILE_NONE || lane != 0u){
		return;
	}
	var hits = 0u;
	for(var i = 0u; i < lanes; i++){
		hits += traceHits[localIndex + i];
	}
	atomicAdd(&sunDetailBuffer[texelIndex], hits | (lanes << 16u));
}
