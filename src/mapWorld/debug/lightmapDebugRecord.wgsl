//the debug panel of the virtual lightmap, see LightmapDebugPanel.ts: the counts of this frame into the ring of the
//graphs (history), and the numbers of its text (values: the means of the last frames that updated). 1 thread, only while
//the panel is on. Nothing of it goes to the CPU: the graphs and the text read history and values on the GPU

//the words of a frame in history. The layout is HISTORY_* of LightmapDebugPanel.ts
const STRIDE = 10u;
//the rays the cells that won a bid asked for (before the cap) and the ones traced
const F_RAYS = 0u;
const F_TRACED_RAYS = 1u;
//the cells of the screen by what they did, see stats_main of updateVirtualLightmap.wgsl
const F_SKY = 2u;
const F_NO_ROOM = 3u;
const F_RESOLVED = 4u;
const F_BID = 5u;
//of the ones that bid: they won the bid of their texel, and they traced (under traceCellsMax)
const F_WON = 6u;
const F_TRACED = 7u;
//the ones that won on a texel with less than convergedPaths paths (traceArgs[6])
const F_NOISY = 8u;
const F_FLAGS = 9u;
//the lightmap updated this frame, and the cells were counted (the stats pass ran: its pipeline is there)
const FLAG_UPDATED = 1u;
const FLAG_COUNTED = 2u;

//the numbers of values, see VALUE of LightmapDebugPanel.ts. *_PCT: of the cells of the screen, in tenths of a percent
const V_TILES = 0u;
const V_TILES_PCT = 1u;
const V_CELLS = 2u;
const V_SKY = 3u;
const V_NO_ROOM = 5u;
const V_RESOLVED = 7u;
const V_LOST = 9u;
const V_CAPPED = 11u;
const V_TRACED = 13u;
const V_BID = 15u;
//traced / bid (the bids that got their samples in), won / bid, traced / won, in tenths of a percent
const V_TRACED_OF_BID = 17u;
const V_WON_OF_BID = 18u;
const V_TRACED_OF_WON = 19u;
const V_NOISY = 20u;
const V_RAYS_K = 22u;
const V_TRACED_RAYS_K = 23u;
//the frames the cell counts are the mean of
const V_FRAMES = 24u;

struct Uniforms {
	//the slot of this frame in history
	head : u32,
	//the slot of traceArgs with the cells that won a bid this frame: 4 + the parity of the frame
	wantedIndex : u32,
	//the paths per cell of this frame, 0 when the lightmap didn't update
	sampleCount : u32,
	//the most cells that trace in a frame, see select_main
	traceCellsMax : u32,
	//1: traceArgs[8..11] hold the counts of the cells of this frame
	counted : u32,
	//the tile slots of the lightmap
	tileSlots : u32,
	//the frames the text averages
	meanFrames : u32,
}

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
//traceArgs of updateVirtualLightmap.wgsl, read only here. 8 to 11: sky, no room, resolved and bid, see stats_main there
@group(0) @binding(1) var<storage, read> traceArgs : array<u32, 12>;
//the tile slots in use, see findOrInsert of updateVirtualLightmap.wgsl
@group(0) @binding(2) var<storage, read> tileCount : array<u32, 1>;
@group(0) @binding(3) var<storage, read_write> history : array<u32>;
@group(0) @binding(4) var<storage, read_write> values : array<u32>;

//part of whole in tenths of a percent
fn permille(part : u32, whole : u32) -> u32 {
	return u32(round(f32(part) * 1000. / f32(max(whole, 1u))));
}

//a count and its part of the cells of the screen, at index and index + 1
fn setCount(index : u32, count : u32, cells : u32) {
	values[index] = count;
	values[index + 1u] = permille(count, cells);
}

@compute @workgroup_size(1, 1, 1)
fn compute_main() {
	let frameCount = arrayLength(&history) / STRIDE;
	let base = uniforms.head * STRIDE;
	for(var i = 0u; i < STRIDE; i++){
		history[base + i] = 0u;
	}
	var flags = 0u;
	if(uniforms.sampleCount > 0u){
		flags = FLAG_UPDATED;
		let won = traceArgs[uniforms.wantedIndex];
		//traceArgs[3] counts every winner that tried to get a slot, also the ones past the cap
		let traced = min(traceArgs[3], uniforms.traceCellsMax);
		history[base + F_RAYS] = won * uniforms.sampleCount;
		history[base + F_TRACED_RAYS] = traced * uniforms.sampleCount;
		history[base + F_WON] = won;
		history[base + F_TRACED] = traced;
		history[base + F_NOISY] = traceArgs[6];
		if(uniforms.counted != 0u){
			flags |= FLAG_COUNTED;
			for(var i = 0u; i < 4u; i++){
				history[base + F_SKY + i] = traceArgs[8u + i];
			}
		}
	}
	history[base + F_FLAGS] = flags;

	//the means of the last meanFrames frames that counted the cells (so the numbers don't flicker), and of the rays of
	//the last ones that updated. A frame that didn't update keeps the numbers of the ones before
	var cells = array<u32, 7>();
	var rays = vec2(0u);
	var counted = 0u;
	var updated = 0u;
	for(var i = 0u; i < frameCount; i++){
		if(counted >= uniforms.meanFrames && updated >= uniforms.meanFrames){
			break;
		}
		let b = ((uniforms.head + frameCount - i) % frameCount) * STRIDE;
		let f = history[b + F_FLAGS];
		if((f & FLAG_UPDATED) != 0u && updated < uniforms.meanFrames){
			updated++;
			rays += vec2(history[b + F_RAYS], history[b + F_TRACED_RAYS]);
		}
		if((f & FLAG_COUNTED) != 0u && counted < uniforms.meanFrames){
			counted++;
			for(var k = 0u; k < 7u; k++){
				cells[k] += history[b + F_SKY + k];
			}
		}
	}
	let n = max(counted, 1u);
	let sky = cells[0] / n;
	let noRoom = cells[1] / n;
	let resolved = cells[2] / n;
	let bid = cells[3] / n;
	let won = min(cells[4] / n, bid);
	let traced = min(cells[5] / n, won);
	let noisy = cells[6] / n;
	let total = sky + noRoom + resolved + bid;

	let tiles = tileCount[0];
	values[V_TILES] = tiles;
	values[V_TILES_PCT] = permille(tiles, uniforms.tileSlots);
	values[V_CELLS] = total;
	setCount(V_SKY, sky, total);
	setCount(V_NO_ROOM, noRoom, total);
	setCount(V_RESOLVED, resolved, total);
	setCount(V_LOST, bid - won, total);
	setCount(V_CAPPED, won - traced, total);
	setCount(V_TRACED, traced, total);
	setCount(V_BID, bid, total);
	values[V_TRACED_OF_BID] = permille(traced, bid);
	values[V_WON_OF_BID] = permille(won, bid);
	values[V_TRACED_OF_WON] = permille(traced, won);
	setCount(V_NOISY, noisy, total);
	let raysMean = rays / max(updated, 1u);
	values[V_RAYS_K] = (raysMean.x + 500u) / 1000u;
	values[V_TRACED_RAYS_K] = (raysMean.y + 500u) / 1000u;
	values[V_FRAMES] = counted;
}
