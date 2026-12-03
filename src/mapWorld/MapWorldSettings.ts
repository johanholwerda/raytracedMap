import { LightmapResolution, LightmapView } from './rendering/virtualLightmap/VirtualLightmap';

// The quality param: the renderer (forward or deferred) and the settings of the virtual lightmap, the TAA and
// the tilt-shift it sets.
// The ones with ShadowDetail: the sky texels of the lightmap coarser than the quality without, the sun shadows from the
// sun detail of the lightmap (SunDetail) along their edges. After the others, so the values of those stay what they were
export enum Quality {
  Max,
  High,
  Medium,
  Low,
  VeryLow,
  // forward shaded instead of deferred: the sun with its shadows and the sky term only
  Forward,
  MaxShadowDetail,
  HighShadowDetail,
  MediumShadowDetail,
  LowShadowDetail,
}

// The options of the quality param, label to Quality, in the order of the dropdown
export const QUALITIES: Record<string, Quality> = {
  'max': Quality.Max,
  'max shadow-detail': Quality.MaxShadowDetail,
  'high': Quality.High,
  'high shadow-detail': Quality.HighShadowDetail,
  'medium': Quality.Medium,
  'medium shadow-detail': Quality.MediumShadowDetail,
  'low': Quality.Low,
  'low shadow-detail': Quality.LowShadowDetail,
  'very low': Quality.VeryLow,
  'forward': Quality.Forward,
};

// The shadowMode param: where the sun shadows come from. The values are the SUN_SHADOWS override of deferredShading.wgsl.
export enum ShadowMode {
  None,
  // the cascaded VSM shadow map of SunShadows
  ShadowMap,
  // the sun visibility the texels of the virtual lightmap hold (VirtualLightmap.setSun): rays per texel,
  // fewer than 1 per pixel. Needs the lightmap, else it is raytrace
  LightmapRaytrace,
  // a ray per pixel against the city of the lightmap, soft with the TAA and hard without
  Raytrace,
}

export const SHADOW_MODES = ['none', 'shadowMap', 'lightmapRaytrace', 'raytrace'];

// The shadowDetail param of SunShadows: the sun detail of lightmapRaytrace, its texels the index levels finer than the
// sky's, see SunDetail
export const SHADOW_DETAILS = ['off', '2x', '4x', '8x'];

// The reflectionRays param: the water pixels that share a ray of the reflections of the buildings. The rays are over half
// of the deferred shading at 4K with a quarter of the screen water (RTX 3080: 1.7 ms, 1.4 with half of the rays, 1.1
// with a quarter, their pass included). With fewer, the reflections are a little softer: the streaks of the ripples 1
// pixel thin the most
export enum ReflectionRays {
  // a ray per water pixel, in the deferred shading
  PerPixel,
  // 1 per 2 x 1 pixels, traced before the shading (WaterReflectionHalfRes), which blends them
  Half,
  // 1 per 2 x 2 pixels
  Quarter,
}

export const REFLECTION_RAYS = ['per pixel', '1 per 2 pixels', '1 per 4 pixels'];

// the block of pixels of a ray along x and y, per ReflectionRays
export const REFLECTION_BLOCKS: [number, number][] = [[1, 1], [2, 1], [2, 2]];

// what the buildings and trees in the water look like (the reflectionType param of MapWorld)
export enum ReflectionType {
  // not reflected: only the sky, the sun and the ripples
  None,
  // only darkening the water (no REFLECTION_COLORS)
  SolidColor,
  // in their colors, all shaded as a face the lightmap has no texels of (getUnseenReflectionColor in
  // waterReflectionColor.wgsl)
  Lit,
  // in their colors, lit by the lightmap where the rays hit them
  Lightmap,
}

export const REFLECTION_TYPES = ['none', 'solid color', 'lit', 'lightmap'];

export type QualitySettings = {
  // where the map ends, in world units from the camera (the viewDistanceMax param of MapRenderer): the fog is 1 there, the
  // ground tiles load that far and the pixels beyond skip the shading
  viewDistanceMax: number;
  // forward shaded (MapGeometry.drawForward) instead of the gBuffer and the deferred shading
  forward: boolean;
  // the virtual lightmap, else the sky term
  skyVisibility: boolean;
  // the TAA, else no jitter and no history (no anti-aliasing)
  TAAEnabled: boolean;
  tiltShiftEnabled: boolean;
  // the tilt-shift blurs at half resolution (the halfRes param of TiltShift), a quarter of their cost
  tiltShiftHalfRes: boolean;
  // one of LIGHTMAP_SIZE_OPTIONS of VirtualLightmap
  lightMapSize: number;
  // lightmap texels per screen pixel along a side, at a screen height of 1080
  texelsPerPixel: number;
  // the most paths per frame, times 1000
  traceSamplesMax: number;
  // the GPU ms a frame may take: the trace takes fewer paths than traceSamplesMax while the frame would take longer (it
  // converges later, to the same lightmap), 0 for no limit. See VirtualLightmap.updateTraceScale. 14.5: 60 fps with
  // some room, on the phones that have timestamp queries (not the iPhone)
  traceFrameBudgetMs: number;
  // the paths a cell traces per frame while the view changes (the sampleCount param of VirtualLightmap): the
  // rays of a moving view are the cells that won a texel times this, mostly under traceSamplesMax
  sampleCount: number;
  // the update cell of the lightmap in pixels along a side, on a 1920 x 1080 screen, scaled by pixel count (the referenceCellSize param of
  // VirtualLightmap). Smaller cells converge in fewer frames (a cell picks the thin texels sooner), but the
  // claim, select and trace cost per frame while the view changes grows with the cell count
  referenceCellSize: number;
  // the slots of the tile table of the lightmap a tile is looked for in (the searchCount param of
  // VirtualLightmap). The table is full in practice at about 70%: a new tile then has no room where all of its
  // slots hold tiles in use (4% of the tiles of a view at 8), and its cells sample a coarser texel. Very high, with a
  // texel per pixel, fills the table: at 16 a tenth of those are left, for 7% more claim time
  searchCount: number;
  // the lightmap lookup per pixel or for 1 pixel per 2 x 2 (LightmapResolveHalfRes), see LightmapResolution. Where a
  // texel covers about 3 pixels or more (texelsPerPixel .3 and less) the half resolution samples are closer together
  // than the texels
  lightmapResolution: LightmapResolution;
  // the buildings in the water, ray traced against the city of the lightmap (needs skyVisibility), see ReflectionType
  reflectionType: ReflectionType;
  // the water pixels per ray of those reflections, see ReflectionRays
  reflectionRays: ReflectionRays;
  // the water mirrored on animated ripples, with the sun reflected in it (no skyVisibility needed). The buildings are
  // only reflected with a reflectionType other than None
  waterRipples: boolean;
  // the ripples move, which draws the map every frame. Off, they're frozen and a still view stops being drawn
  animateWater: boolean;
  // the strength of the ripples 4 times smaller laid over them close up (the rippleDetail param), see getRippleNormal of
  // waterReflection.wgsl. Their rougher water scatters the rays of the reflections: about 0.2 ms at 4K at .8
  rippleDetail: number;
  // caps the device pixel ratio of the canvas, -1 means no cap
  pixelRatioMax: number;
  // MSAA on the cars (CarTraffic), off where the map has no TAA either, and on medium for its cost on mobile
  carsMSAA: boolean;
  // the sun rays and the lightmap lookup of the cars per pixel, else per car (a compute pass, interpolated over the car)
  carsPerPixelLighting: boolean;
  // where the sun shadows come from, see ShadowMode. The forward shading only has the shadow map
  shadowMode: ShadowMode;
  // the sun detail of the lightmap (with shadowMode LightmapRaytrace), see SunDetailSettings
  sunDetail: SunDetailSettings;
};

// The sun detail of the lightmap, see SunDetail: the shadowDetail param of SunShadows (levels) and its params
export type SunDetailSettings = {
  // the levels the sun texels are finer than the sky's (0 off, 1 2x, 2 4x, 3 8x along a side), at most texelsPerPixelMax
  levels: number;
  // the detail texels per reference pixel at most
  texelsPerPixelMax: number;
  // the cells that look for the penumbras, in reference pixels: their claim pass runs for each every frame the lightmap
  // updates, and a texel is sampled in about 1 / cellSize^2 of those
  cellSize: number;
  // the sun rays of a cell per frame
  sampleCount: number;
  // the rays a detail texel takes
  raysMax: number;
};

const NO_SUN_DETAIL: SunDetailSettings = { levels: 0, texelsPerPixelMax: 1, cellSize: 2, sampleCount: 8, raysMax: 128 };

const baseQualitySettings = {
  [Quality.Max]: {
    viewDistanceMax: 8,
    forward: false,
    skyVisibility: true,
    TAAEnabled: true,
    tiltShiftEnabled: true,
    tiltShiftHalfRes: true,
    lightMapSize: 6144,
    texelsPerPixel: 1,
    traceSamplesMax: 4096,
    traceFrameBudgetMs: 0,
    sampleCount: 32,
    referenceCellSize: 1.5,
    searchCount: 16,
    lightmapResolution: LightmapResolution.Full,
    reflectionType: ReflectionType.Lightmap,
    reflectionRays: ReflectionRays.Half,
    waterRipples: true,
    animateWater: true,
    rippleDetail: .8,
    pixelRatioMax: -1,
    carsMSAA: true,
    carsPerPixelLighting: true,
    shadowMode: ShadowMode.LightmapRaytrace,
    sunDetail: NO_SUN_DETAIL,
  },
  [Quality.High]: {
    viewDistanceMax: 8,
    forward: false,
    skyVisibility: true,
    TAAEnabled: true,
    tiltShiftEnabled: true,
    tiltShiftHalfRes: true,
    lightMapSize: 4096,
    texelsPerPixel: .6,
    traceSamplesMax: 1536,
    traceFrameBudgetMs: 0,
    sampleCount: 16,
    referenceCellSize: 3,
    searchCount: 8,
    lightmapResolution: LightmapResolution.Full,
    reflectionType: ReflectionType.SolidColor,
    reflectionRays: ReflectionRays.Half,
    waterRipples: true,
    animateWater: false,
    rippleDetail: .8,
    pixelRatioMax: -1,
    carsMSAA: true,
    carsPerPixelLighting: true,
    shadowMode: ShadowMode.LightmapRaytrace,
    sunDetail: NO_SUN_DETAIL,
  },
  [Quality.Medium]: {
    viewDistanceMax: 6,
    forward: false,
    skyVisibility: true,
    TAAEnabled: true,
    tiltShiftEnabled: true,
    tiltShiftHalfRes: true,
    lightMapSize: 3072,
    texelsPerPixel: .3,
    traceSamplesMax: 256,
    traceFrameBudgetMs: 14.5,
    sampleCount: 8,
    referenceCellSize: 6,
    searchCount: 8,
    lightmapResolution: LightmapResolution.Half,
    reflectionType: ReflectionType.SolidColor,
    reflectionRays: ReflectionRays.Quarter,
    waterRipples: true,
    animateWater: false,
    rippleDetail: 0,
    pixelRatioMax: 2,
    carsMSAA: false,
    carsPerPixelLighting: false,
    shadowMode: ShadowMode.LightmapRaytrace,
    sunDetail: NO_SUN_DETAIL,
  },
  [Quality.Low]: {
    viewDistanceMax: 4,
    forward: false,
    skyVisibility: true,
    TAAEnabled: true,
    tiltShiftEnabled: true,
    tiltShiftHalfRes: true,
    lightMapSize: 2048,
    texelsPerPixel: .15,
    traceSamplesMax: 256,
    traceFrameBudgetMs: 14.5,
    sampleCount: 8,
    referenceCellSize: 6,
    searchCount: 8,
    lightmapResolution: LightmapResolution.HalfBilinear,
    reflectionType: ReflectionType.None,
    reflectionRays: ReflectionRays.Quarter,
    waterRipples: false,
    animateWater: false,
    rippleDetail: 0,
    pixelRatioMax: 1,
    carsMSAA: false,
    carsPerPixelLighting: false,
    shadowMode: ShadowMode.ShadowMap,
    sunDetail: NO_SUN_DETAIL,
  },
  // the lightmap settings only count when skyVisibility is turned on by hand
  [Quality.VeryLow]: {
    viewDistanceMax: 4,
    forward: false,
    skyVisibility: false,
    TAAEnabled: false,
    tiltShiftEnabled: true,
    tiltShiftHalfRes: true,
    lightMapSize: 1024,
    texelsPerPixel: .1,
    traceSamplesMax: 256,
    traceFrameBudgetMs: 14.5,
    sampleCount: 8,
    referenceCellSize: 4,
    searchCount: 8,
    lightmapResolution: LightmapResolution.HalfBilinear,
    reflectionType: ReflectionType.None,
    reflectionRays: ReflectionRays.Quarter,
    waterRipples: false,
    animateWater: false,
    rippleDetail: 0,
    pixelRatioMax: 1,
    carsMSAA: false,
    carsPerPixelLighting: false,
    shadowMode: ShadowMode.ShadowMap,
    sunDetail: NO_SUN_DETAIL,
  },
  // no SSAO, sky visibility, AA or tilt-shift: they need the gBuffer. The lightmap settings are those of very low
  // no cars either: they're drawn over the deferred image
  [Quality.Forward]: {
    viewDistanceMax: 4,
    forward: true,
    skyVisibility: false,
    TAAEnabled: false,
    tiltShiftEnabled: false,
    tiltShiftHalfRes: false,
    lightMapSize: 1024,
    texelsPerPixel: .1,
    traceSamplesMax: 256,
    traceFrameBudgetMs: 14.5,
    sampleCount: 8,
    referenceCellSize: 4,
    searchCount: 8,
    lightmapResolution: LightmapResolution.HalfBilinear,
    reflectionType: ReflectionType.None,
    reflectionRays: ReflectionRays.Quarter,
    waterRipples: false,
    animateWater: false,
    rippleDetail: 0,
    pixelRatioMax: 1,
    carsMSAA: false,
    carsPerPixelLighting: false,
    shadowMode: ShadowMode.ShadowMap,
    sunDetail: NO_SUN_DETAIL,
  },
} satisfies Record<Quality.Max | Quality.High | Quality.Medium | Quality.Low | Quality.VeryLow | Quality.Forward, QualitySettings>;

export const qualitySettings: Record<Quality, QualitySettings> = {
  ...baseQualitySettings,
  // 3/4 of the sky texels of max, the sun at 1.5 texels per pixel (2x the sky)
  [Quality.MaxShadowDetail]: {
    ...baseQualitySettings[Quality.Max],
    texelsPerPixel: .75,
    sunDetail: { levels: 1, texelsPerPixelMax: 1.5, cellSize: 2, sampleCount: 8, raysMax: 128 },
  },
  // 3/4 of the sky texels of high, the sun at a texel per pixel (2.2x the sky)
  [Quality.HighShadowDetail]: {
    ...baseQualitySettings[Quality.High],
    texelsPerPixel: .45,
    sunDetail: { levels: 2, texelsPerPixelMax: 1, cellSize: 2, sampleCount: 8, raysMax: 128 },
  },
  // 3/4 of the sky texels of medium, the sun at a texel per pixel (4.4x the sky)
  [Quality.MediumShadowDetail]: {
    ...baseQualitySettings[Quality.Medium],
    texelsPerPixel: .225,
    sunDetail: { levels: 3, texelsPerPixelMax: 1, cellSize: 3, sampleCount: 8, raysMax: 96 },
  },
  // the lightmap's sun instead of the shadow map of low, 3/4 of its sky texels, the sun at .9 texels per pixel (8x the sky)
  [Quality.LowShadowDetail]: {
    ...baseQualitySettings[Quality.Low],
    texelsPerPixel: .1125,
    shadowMode: ShadowMode.LightmapRaytrace,
    sunDetail: { levels: 3, texelsPerPixelMax: 1, cellSize: 4, sampleCount: 8, raysMax: 64 },
  },
};

// The drawMode param: the full shading, or a debug view.
export enum DrawMode {
  Full,
  // everything additively, straight to the screen
  Overdraw,
  // the full shading with the bounding boxes of the building meshes over it
  BoundingBoxes,
  // the virtual lightmap with one of its views, see LightmapView
  SkyLight,
  VirtualLightmap,
  LightmapTiles,
  LightmapLevels,
  LightmapConverging,
  // the 4 cascades of the sun shadow map, see SunShadows.drawView. Not in DRAW_MODES
  ShadowMap,
  // the shadow lookup of each pixel alone (getSunShadow of deferredShading.wgsl, the rays or the shadow map), white is lit
  Shadows,
  // the cascade of each pixel in a color, see cascadeDebugColor. Not in DRAW_MODES
  ShadowMapCascades,
  // the wall atlas of the last city tile that finished, see WallAtlasView
  WallAtlas,
  // every triangle of the map in a random color, straight to the screen, see MapGeometry.drawTriangles
  Triangles,
  // the ground atlas of the far tiles, their layers in their colors, see LayerAtlasView
  LayerAtlas,
  // as Shadows, red by the part of the sun of a pixel that is of the sun detail of the lightmap (the shadowDetail param of
  // SunShadows)
  ShadowDetail,
}

// The options of the drawMode param, label to DrawMode. Without ShadowMap and ShadowMapCascades
export const DRAW_MODES: Record<string, DrawMode> = {
  'full': DrawMode.Full,
  'overdraw': DrawMode.Overdraw,
  'triangles': DrawMode.Triangles,
  'bounding boxes': DrawMode.BoundingBoxes,
  'sky light': DrawMode.SkyLight,
  'virtual lightmap': DrawMode.VirtualLightmap,
  'lightmap tiles': DrawMode.LightmapTiles,
  'lightmap levels': DrawMode.LightmapLevels,
  'lightmap converging': DrawMode.LightmapConverging,
  'shadows': DrawMode.Shadows,
  'shadow detail': DrawMode.ShadowDetail,
  'wall atlas': DrawMode.WallAtlas,
  'layer atlas': DrawMode.LayerAtlas,
};

// The view of the virtual lightmap per draw mode, the others shade with it.
// The SHADOW_VIEW of deferredShading.wgsl per draw mode, the others shade.
export const SHADOW_VIEWS: Partial<Record<DrawMode, number>> = {
  [DrawMode.Shadows]: 1,
  [DrawMode.ShadowMapCascades]: 2,
  [DrawMode.ShadowDetail]: 3,
};

export const SKY_VISIBILITY_VIEWS: Partial<Record<DrawMode, LightmapView>> = {
  [DrawMode.SkyLight]: LightmapView.Light,
  [DrawMode.VirtualLightmap]: LightmapView.Lightmap,
  [DrawMode.LightmapTiles]: LightmapView.Tiles,
  [DrawMode.LightmapLevels]: LightmapView.Levels,
  [DrawMode.LightmapConverging]: LightmapView.Converging,
};

// The timeOfDay param: the sun direction (the sunAngleX/Y params of SunShadows, see timeOfDaySunAngles), which the sky
// and the sun light follow (MapSky), and the exposure and the sky params it sets.
export enum TimeOfDay {
  Sunrise,
  Morning,
  Noon,
  Afternoon,
  Sunset,
}

export const TIMES_OF_DAY = ['sunrise', 'morning', 'noon', 'afternoon', 'sunset'];

export type TimeOfDaySettings = {
  // the elevation of the sun the time of day aims for, radians above the horizon; noon takes the highest the sun gets
  sunElevation: number;
  // -1 before noon (sun in the east), 1 after (west), 0 at noon (on the meridian)
  sunSide: number;
  // the exposure param: a low sun is far dimmer, the image less so
  exposure: number;
  // the haze param of MapSky: whiter sky, redder low sun
  haze: number;
  // the skyBrightness param of MapSky: the light of the sky (in the sky, the water and on the surfaces), not the sun's
  skyBrightness: number;
  // the skyLight param: the light of the sky on the surfaces only, lighter or darker shadows
  skyLight: number;
};

export const timeOfDaySettings: Record<TimeOfDay, TimeOfDaySettings> = {
  [TimeOfDay.Sunrise]: { sunElevation: .12, sunSide: -1, exposure: 2.9, haze: .5, skyBrightness: 8.3, skyLight: 1 },
  [TimeOfDay.Morning]: { sunElevation: .55, sunSide: -1, exposure: 1.13, haze: 2.6, skyBrightness: 9.4, skyLight: 2.7 },
  [TimeOfDay.Noon]: { sunElevation: 1., sunSide: 0, exposure: 1, haze: 2.2, skyBrightness: 15, skyLight: 1.8 },
  [TimeOfDay.Afternoon]: { sunElevation: .3, sunSide: 1, exposure: 1.5, haze: 3.3, skyBrightness: 18.5, skyLight: 1 },
  [TimeOfDay.Sunset]: { sunElevation: .1, sunSide: 1, exposure: 3, haze: 6, skyBrightness: 15, skyLight: 1 },
};

// the relative odds of each time of day being picked at init: sunset twice as likely as the others
const TIME_OF_DAY_WEIGHTS: Record<TimeOfDay, number> = {
  [TimeOfDay.Sunrise]: 1,
  [TimeOfDay.Morning]: 1,
  [TimeOfDay.Noon]: 1,
  [TimeOfDay.Afternoon]: 1,
  [TimeOfDay.Sunset]: 2,
};

export function randomTimeOfDay(): TimeOfDay {
  const weights = TIMES_OF_DAY.map((_, i) => TIME_OF_DAY_WEIGHTS[i as TimeOfDay]);
  let r = Math.random() * weights.reduce((a, b) => a + b, 0);
  for (let i = 0; i < weights.length; i++) {
    r -= weights[i];
    if (r < 0) return i;
  }
  return weights.length - 1;
}

// the declination of the sun on the 21st of March (the March equinox), radians: about 0, the sun over the equator. It
// rises due east and sets due west everywhere, and is 90 degrees minus the latitude high at noon
const SUN_DECLINATION = 0;

/**
 * The sunAngleX/Y params of SunShadows (elevation, and heading: 0 = +z = south, positive toward +x = east, see
 * MapProjection) for a time of day at a latitude (degrees), on the 21st of March (SUN_DECLINATION). The hour angle is
 * the one at which the sun reaches settings.sunElevation on settings.sunSide; where the sun never gets that high (high
 * latitudes: the morning, noon) it takes noon, where it never gets that low midnight (only with a declination toward
 * the pole, the midnight sun). So the sun is south at noon north of the equator and north south of it, and rises a
 * little north of east (it is already higher than the horizon there), etc.
 */
export function timeOfDaySunAngles(settings: TimeOfDaySettings, latitude: number): { angleX: number; angleY: number } {
  const lat = latitude * Math.PI / 180;
  const dec = SUN_DECLINATION;
  const sinLat = Math.sin(lat), cosLat = Math.cos(lat);
  const sinDec = Math.sin(dec), cosDec = Math.cos(dec);
  // sin(elevation) = sinLat sinDec + cosLat cosDec cos(hourAngle)
  let hourAngle = 0;
  if (settings.sunSide !== 0) {
    const cosH = (Math.sin(settings.sunElevation) - sinLat * sinDec) / (cosLat * cosDec);
    hourAngle = settings.sunSide * Math.acos(Math.min(1, Math.max(-1, cosH)));
  }
  const cosH = Math.cos(hourAngle);
  // the direction to the sun in east/north/up, hour angle positive toward the west
  const east = -cosDec * Math.sin(hourAngle);
  const north = cosLat * sinDec - sinLat * cosDec * cosH;
  const up = sinLat * sinDec + cosLat * cosDec * cosH;
  // world: x = east, z = -north; SunShadows: x = cos(angleX) sin(angleY), z = cos(angleX) cos(angleY)
  return {
    angleX: Math.asin(Math.min(1, Math.max(-1, up))),
    angleY: Math.atan2(east, -north),
  };
}
