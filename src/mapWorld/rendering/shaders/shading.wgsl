override DRAW_DEPTH: bool = false;
// the tone map of the linear color, see TONE_MAP of deferredShading.wgsl (SKY_ATMOSPHERE)
override TONE_MAP : bool = true;

// Unified map vertex: xyz position + `.w` tile-local building id (or a negative
// sentinel for geometry with no id). One stride-4 layout shared by terrain,
// ground and buildings so they all draw through one pipeline.
struct VertexInput {
#ifdef QUANTIZED
  // the building meshes of mapWorld: unorm16, position * positionScale + positionOffset (see quantizeVertices in
  // mapWorld/map/worldGeometryCore.ts)
  @location(0) position : vec4<f32> /* unorm16 */,
#else
  @location(0) position : vec4<f32>,
#endif
};

struct VertexOutput {
  @builtin(position) position : vec4<f32>,
  @location(0) world : vec3<f32>,
#ifdef FEATURE_IDS
  @location(1) @interpolate(flat) globalId : u32,
#endif
#ifdef TREE_COLORS
  // the palette index of a tree vertex, 0xFFFFFFFF for baseColor
  @location(2) @interpolate(flat) treeMaterial : u32,
#endif
#ifdef TERRAIN_NORMALS
  // mapWorld's ground: the smooth normal in .w, see terrainNormal.wgsl (included with the define)
  @location(3) normal : vec3<f32>,
#endif
};

struct Uniforms {
  viewProjection : mat4x4<f32>,
  lightDirection : vec3<f32>,
  baseColor : vec3<f32>,
  cameraPosition : vec3<f32>,
  // the radiance of the sun at the ground, linear, and the scale of the light of the sky, see deferredShading.wgsl
  sunLight : vec3<f32>,
  skyLight : f32,
  // the light of the sky in spherical harmonics, see getSkyLight of skyAtmosphere.wgsl (MapSky)
  skySH0 : vec3<f32>,
  skySH1 : vec3<f32>,
  skySH2 : vec3<f32>,
  skySH3 : vec3<f32>,
  skySH4 : vec3<f32>,
  skySH5 : vec3<f32>,
  skySH6 : vec3<f32>,
  skySH7 : vec3<f32>,
  skySH8 : vec3<f32>,
  exposure : f32,
  distanceFog : f32,
  // where the fog is 1 (mapWorld), 0 only the exp, see getFog
  viewDistanceMax : f32,
  shadowStrength : f32,
  VSMBleedThreshold : f32,
  varianceMin : f32,
  shadowDebug : u32,
  contrast : f32,
  selectedID : i32,
  tileID : u32,
  // TREE_COLORS: the palette index of the first tree color, see mapWorld/map/worldTrees.ts
  treeMaterial : u32,
  // QUANTIZED: the decoding of the vertices
  positionScale : vec4<f32>,
  positionOffset : vec4<f32>,
  // SNOW: the snow on the ground of mapWorld, see snow.wgsl (included with the define) and setSnow of
  // MapGeometry
  snowLine : f32,
  snowNoise : f32,
  snowMetersPerUnit : f32,
  snowColor : vec3<f32>,
};

struct ShadowMapData {
  shadowMapViewProjection : mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> uniforms : Uniforms;
@group(0) @binding(1) var shadowMapSampler : sampler;
// the 4 cascades, one layer each (ShadowMap.cascadeTexture)
@group(0) @binding(2) var shadowMaps : texture_2d_array<f32>;
@group(0) @binding(6) var<storage, read> shadowMapData : array<ShadowMapData>;
#ifdef TREE_COLORS
// the albedos of the gBuffer of mapWorld (MapGBuffer.paletteBuffer): a vertex with a .w of -2 - k (a tree, see
// mapWorld/map/worldTrees.ts) has the one at treeMaterial + k
@group(0) @binding(7) var<storage, read> materialPalette : array<vec4<f32>>;
#endif

#ifdef SKY_ATMOSPHERE
// the sky of the atmosphere (the shaded map, not the depth passes): its light on the map and the color the fog ends
// on, see skyAtmosphere.wgsl (included with the define, with toneMap.wgsl)
@group(0) @binding(8) var<storage, read> skyBuffer : array<vec4<f32>>;

fn getForwardSkyLight(n : vec3<f32>) -> vec3<f32> {
  return getSkyLight(n) * uniforms.skyLight;
}

// a linear color as it goes on the screen, see toDisplay of skyAtmosphere.wgsl
fn toForwardDisplay(c : vec3<f32>) -> vec3<f32> {
  return toDisplay(c, uniforms.exposure, uniforms.contrast, TONE_MAP);
}

// the color the fog of the point p ends on: the sky at the horizon behind it, as the sky pass draws it (forwardSky.wgsl)
fn getForwardFogColor(p : vec3<f32>) -> vec3<f32> {
  return getSkyFogColor(p - uniforms.cameraPosition);
}
#else
fn getForwardSkyLight(n : vec3<f32>) -> vec3<f32> {
  return vec3(0.);
}

fn toForwardDisplay(c : vec3<f32>) -> vec3<f32> {
  return sqrt(max(c, vec3(0.)));
}

fn getForwardFogColor(p : vec3<f32>) -> vec3<f32> {
  return vec3(0.);
}
#endif

@vertex
fn vs_main(input : VertexInput) -> VertexOutput {
  var output : VertexOutput;
#ifdef QUANTIZED
  let vertex = input.position * uniforms.positionScale + uniforms.positionOffset;
  let featureId = round(vertex.w);
#else
  let vertex = input.position;
  let featureId = input.position.w;
#endif
  let world = vertex.xyz;

  output.position = uniforms.viewProjection * vec4<f32>(world, 1.0);
#ifdef DEPTH_CLAMP
  // the sun's orthographic views (SunShadows, TerrainSunMap): a caster in front of the near plane is put on it instead of
  // clipped ("pancaking"), so a hill far toward a low sun still shadows. What they store is the world height, which this
  // doesn't change
  output.position.z = max(output.position.z, 0.0);
#endif
  output.world = world;
#ifdef TERRAIN_NORMALS
  output.normal = decodeTerrainNormal(vertex.w);
#endif
#ifdef FEATURE_IDS
  // `.w` is the tile-local feature id, or negative (NO_FEATURE_ID) for untagged
  // geometry. Map "no id" to 0xFFFFFFFF so it never matches the selection;
  // otherwise pack (tileID, featureId) into the global id (the selection highlight).
  if (featureId < 0.0) {
    output.globalId = 0xFFFFFFFFu;
  } else {
    output.globalId = uniforms.tileID * 65536u + u32(featureId + 0.5);
  }
#endif
#ifdef TREE_COLORS
  output.treeMaterial = 0xFFFFFFFFu;
  if (featureId < -1.5) {
    output.treeMaterial = uniforms.treeMaterial + u32(-2.0 - featureId + 0.5);
  }
#endif
  return output;
}

// --- Variance shadow map sampling ------------------------------------------

fn shadowUVDepthStrength(p : vec3<f32>, i : u32) -> vec4<f32> {
	let screen = shadowMapData[i].shadowMapViewProjection * vec4<f32>(p, 1.0);
	let uv = screen.xy / screen.w;
	// Compare in world height (-y), not view-space depth. The cascade matrix is
	// only used for the UV lookup; the occluder selection (nearest to the sun) is
	// done by the depth test when rendering the shadow map. Height is a correct
	// occlusion order along a sun ray and keeps the moments at a small, well-
	// conditioned scale (NDC depth squashed everything near 0.5 / 1.0, which broke
	// the VSM variance on part of the view -> the hard lit/shadow seam).
	let depth = -p.y * 1.;
	// Fade out over the outer 60% of the cascade, so the transition to the next one is gradual instead of a seam where
	// the shadows change thickness. The next one is twice as large: this is its inner 30%, where it has its full weight.
	let s2 = vec2<f32>(1.) - smoothstep(vec2<f32>(0.4), vec2<f32>(1.0), abs(uv));
	return vec4<f32>(uv, depth, min(s2.x, s2.y));
}

fn sampleShadowMoments(i : u32, uv : vec2<f32>) -> vec2<f32> {
	return textureSampleLevel(shadowMaps, shadowMapSampler, uv, i, 0.0).xy;
}

fn shadowCascade(uv : vec2<f32>, i : u32, dist : f32) -> f32 {
	var shadowMapUV = uv * 0.5 + 0.5;
	shadowMapUV.y = 1.0 - shadowMapUV.y;
	let moments = sampleShadowMoments(i, shadowMapUV);
	let lit = step(dist, moments.x);
	var variance = moments.y - moments.x * moments.x;
	variance = max(variance, uniforms.varianceMin * uniforms.varianceMin);
	let d = dist - moments.x;
	let s = variance / (variance + d * d);
	// The smoothstep clamps the upper variance tail, removing most VSM light
	// bleeding on the blurred depth.
	return smoothstep(uniforms.VSMBleedThreshold, 1.0, max(lit, s));
}

// how many texels of a cascade a point goes off its surface along its normal before the lookup: the ground at a low sun
// spans many texels along the sun (tens of meters each in the far cascades), its own heights in them would shadow it
const SHADOW_NORMAL_OFFSET = 1.5;

// the size of a texel of cascade i in world units: its half-extent is 1 over the length of the first row of its matrix
fn shadowTexelSize(i : u32) -> f32 {
	let m = shadowMapData[i].shadowMapViewProjection;
	return 2.0 / (f32(textureDimensions(shadowMaps).x) * length(vec3<f32>(m[0].x, m[1].x, m[2].x)));
}

// The cascades front to back, each taking its weight (1 inside, fading out over its edge) of what the ones before it
// left. Each cascade is re-rendered around a center of its own, so the next one need not cover the edge of the one
// before it: that point goes on to the first one that does. What no cascade covers is lit, so past the last cascade the
// shadows fade out instead of ending at a hard edge.
fn getShadowMap(p : vec3<f32>, n : vec3<f32>) -> f32 {
	var shadow = 0.0;
	var remaining = 1.0;
	for (var i = 0u; i < 4u; i++) {
		let u = shadowUVDepthStrength(p + n * (SHADOW_NORMAL_OFFSET * shadowTexelSize(i)), i);
		if (u.w > 0.0) {
			shadow += remaining * u.w * shadowCascade(u.xy, i, u.z);
			remaining *= 1.0 - u.w;
			if (remaining <= 0.0) {
				break;
			}
		}
	}
	return shadow + remaining;
}

// Debug: tint each cascade's coverage region a distinct colour so it's obvious
// which part of the view each cascade covers (and where coverage runs out).
fn cascadeDebugColor(p : vec3<f32>) -> vec3<f32> {
	for (var i = 0u; i < 4u; i++) {
		let u = shadowUVDepthStrength(p, i);
		if (u.w > 0.0) {
			var col = vec3<f32>(0.4);
			if (i == 0u) { col = vec3<f32>(1.0, 0.3, 0.3); }
			else if (i == 1u) { col = vec3<f32>(0.3, 1.0, 0.3); }
			else if (i == 2u) { col = vec3<f32>(0.3, 0.5, 1.0); }
			else { col = vec3<f32>(1.0, 1.0, 0.3); }
			return col * (0.4 + 0.6 * u.w);
		}
	}
	return vec3<f32>(0.25);
}

// The distance fog: exponential (distanceFog per world unit), with a smoothstep from .7 of viewDistanceMax that takes
// it to 1 at viewDistanceMax, where the loaded map ends (see MapRenderer.viewDistanceMax). 0 (not set): only the exp.
// d is the horizontal (xz) distance to the camera, not the 3d one: the map is loaded in a radius around the camera in
// xz, and a camera that goes up and looks down gets no more fog (the far plane reaches past it, see
// MapWorld.applyViewDistanceMax).
// The same in deferredShading.wgsl, cars.wgsl, reprojectedSSAOComposite.wgsl and shading.wgsl.
fn getFog(d : f32) -> f32 {
	let end = select(1., 1. - smoothstep(.7 * uniforms.viewDistanceMax, uniforms.viewDistanceMax, d), uniforms.viewDistanceMax > 0.);
	return 1. - exp(-d * uniforms.distanceFog) * end;
}

@fragment
fn fs_main(input : VertexOutput) -> @location(0) vec4<f32> {
 var n = normalize(cross(dpdy(input.world), dpdx(input.world)));
#ifdef TERRAIN_NORMALS
  n = normalize(input.normal);
#endif

  if (DRAW_DEPTH) {
#ifdef SUN_DEPTH
    // TerrainSunMap: how far toward the sun (lightDirection) the surface is. Unlike the height it doesn't change across
    // the sun: a point compared with the texels next to its own isn't a texel higher or lower than them, which at a low
    // sun is many texels along it (the stripes of a slope shadowing itself)
    let d = dot(input.world, uniforms.lightDirection);
#else
    let d = -input.world.y * 1.;
#endif
    return vec4<f32>(d, d * d, 0.0, 1.0);
  }

  if (uniforms.shadowDebug > 0u) {
    return vec4<f32>(cascadeDebugColor(input.world), 1.0);
  }

	let l = uniforms.lightDirection.xyz;
	let nDotL = max(dot(n, l), 0.0);

	// the light of the open sky on the normal (the forward shading has no sky visibility)
	let skyLight = getForwardSkyLight(n);
	let sunColor = uniforms.sunLight;

	var baseColor = uniforms.baseColor;
#ifdef TREE_COLORS
	if (input.treeMaterial != 0xFFFFFFFFu) {
		baseColor = materialPalette[input.treeMaterial].rgb;
	}
#endif
#ifdef SNOW
	// The hard edge of the snow, antialiased over the change of its field to the next pixels: the field at the point and
	// normal one pixel over, from their derivatives. Those are taken here, in uniform control flow, so the field is only
	// evaluated where the snow can reach (isSnowPossible), which fwidth of the field couldn't be in, and at the neighbours
	// only near the edge (getSnowCoverAt)
	let dWorldX = dpdx(input.world);
	let dWorldY = dpdy(input.world);
	let dNormalX = dpdx(n);
	let dNormalY = dpdy(n);
	if (isSnowPossible(input.world.y, uniforms.snowLine, uniforms.snowNoise, uniforms.snowMetersPerUnit)) {
		let cover = getSnowCoverAt(input.world, n, dWorldX, dNormalX, dWorldY, dNormalY, uniforms.snowLine, uniforms.snowNoise,
			uniforms.snowMetersPerUnit);
		baseColor = mix(baseColor, uniforms.snowColor, cover);
	}
#endif
	let albedo = baseColor * baseColor;

	let shadow = mix(1.0, getShadowMap(input.world, n), uniforms.shadowStrength);

	var c = albedo * sunColor * (nDotL * shadow);
#ifdef SKY_ALBEDO
	// with the albedo, like the deferred shading of mapWorld: without it a light sky washes out the sun, the shadows
	// and the colors of the layers
	c += albedo * skyLight;
#else
	c += skyLight;
#endif

	// the exposure, the tone map, the gamma and the contrast of the deferred shading, then the fog, which ends on the sky
	// at the horizon as the sky pass draws it
	c = toForwardDisplay(c);
	c = mix(c, getForwardFogColor(input.world), getFog(distance(input.world.xz, uniforms.cameraPosition.xz)));

 	var h = hash23ff(input.position.xy);
    c += (h.y + h.z - 1.) / 255.;
    c = clamp(c, vec3(0.), vec3(1.));
#ifdef FEATURE_IDS
  if (uniforms.selectedID >= 0 && input.globalId == u32(uniforms.selectedID)) {
    c = mix(c, vec3<f32>(0.9, 0.1, 0.1), 0.6);
  }
#endif

	return vec4<f32>(c, 1.0);
}
