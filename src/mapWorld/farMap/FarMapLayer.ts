import type Renderer from 'webGPU-framework/renderer/render/Renderer';
import type MapManager from '../map/MapManager';
import type MapRenderer from '../rendering/MapRenderer';
import type MapCameraRig from '../camera/MapCameraRig';
import type { City } from '../map/worldCities';
import type { FarMapStats } from '../debug/TileStreamerOverlay';
import FarMap from './FarMap';
import FarMapLabels from './FarMapLabels';
import { farAtmosphere, farBandFade, farFogStrength, RECENTER_DISTANCE } from './farMapCoords';

// 1 / seconds: how fast the far map fades out over the 3D map once its tiles are there, see updateBand
const HOLD_RATE = 3;

/** What FarMapLayer needs of MapWorld. */
export type FarMapLayerHost = {
  renderer: Renderer;
  mapManager: MapManager;
  mapRenderer: MapRenderer;
  cameraRig: MapCameraRig;
  // where the names of the cities go (FarMapLabels), null for none: in a video or a bench, whose frames are the canvas
  labelsParent: HTMLElement | null;
  // a click on the name of a city
  onPickCity: (city: City) => void;
  // the camera came back from the far map far from the center of the map (RECENTER_DISTANCE): the map centers there
  onRecenter: (lat: number, lng: number) => void;
};

/**
 * The far map in the frame (FarMap, FarMapLabels) and its handover with the 3D map in the band (see farMapCoords.ts):
 * the fade of the far map over the 3D map, whether the 3D map draws and its tiles stream, and the far map held over
 * the 3D map while the tiles of the view load after the camera comes back. The FarMap is made the first time it is
 * wanted (the camera reaches the band, or a flight leaves the 3D map): its atlases and workers cost nothing on a page
 * that is never zoomed out.
 */
export default class FarMapLayer {
  private farMap: FarMap | null = null;
  private labels: FarMapLabels | null = null;
  // the fade by the camera distance (farBandFade) in the last frame (-1: before the first)
  private bandFade = -1;
  // the camera went into the crossfade of the band zooming out (and hasn't zoomed back in): no 3D tiles load
  private leaving = false;
  // the far map is held over the 3D map while its tiles load: 1 when the camera comes back from the far map, down to 0
  // once the 3D tiles of the view are there
  private hold = 0;
  // the fade the far map last drew with (-1: it didn't)
  private drawnFade = -1;
  private showTiles = false;
  /** For comparing the 2 maps in the band (from the console): the fade of the far map over the 3D map, which then always draws. */
  public fadeOverride: number | null = null;

  constructor(private readonly host: FarMapLayerHost) {}

  /** The edges of the tiles drawn (the farMapTiles param), see FarMap.debugTiles. */
  public set debugTiles(on: boolean) {
    this.showTiles = on;
    if (this.farMap) this.farMap.debugTiles = on;
    this.drawnFade = -1;
  }

  /** For the streamer's overlay, null before the far map is made. */
  public stats(): FarMapStats | null {
    return this.farMap?.getOverlayStats() ?? null;
  }

  /**
   * Every frame before the 3D map: where the camera is in the band. The 3D tiles stream below its end (a camera past it
   * would see more of them than can be loaded), and when the camera comes back from past it, far from the center of
   * the map, the map centers on the pivot (as a picked place: its tiles load there). Then the far map stays over the
   * 3D map until the tiles of the view are there, and fades out. Zooming out the 3D tiles stop at the start of the
   * crossfade already: their fetches and builds held back the far map's, it faded in without its detail (a flight from
   * a random city). Zooming back in they stream again. Returns the fade of the far map over the 3D map, and whether the
   * 3D map draws (the far map doesn't cover it all).
   */
  public updateBand(): { fade: number; draw3D: boolean } {
    const { mapManager: map, cameraRig: rig } = this.host;
    const bandFade = farBandFade(rig.band);
    const back = this.bandFade >= 1 && bandFade < 1;
    // which way the camera goes through the crossfade (not on the first frame: a camera that starts in it, from the URL,
    // loads its 3D tiles); standing still it keeps the way it went
    if (bandFade <= 0) this.leaving = false;
    else if (this.bandFade >= 0 && bandFade !== this.bandFade) this.leaving = bandFade > this.bandFade;
    this.bandFade = bandFade;
    // before the recentering: it starts the streaming again only when the streaming is on
    map.setStreaming3D(bandFade < 1 && !this.leaving);
    if (back) {
      const pivot = rig.camera.pivot.position;
      if (Math.hypot(pivot.x, pivot.z) > RECENTER_DISTANCE) this.host.onRecenter(rig.globe.lat, rig.globe.lng);
      this.hold = 1;
    }
    if (bandFade >= 1) {
      this.hold = 0;
    } else if (this.hold > 0 && map.tileStreamer.isViewIdle()) {
      this.hold = Math.max(this.hold - this.host.renderer.time.dt * HOLD_RATE, 0);
    }
    if (this.fadeOverride !== null) return { fade: this.fadeOverride, draw3D: true };
    return { fade: Math.max(bandFade, this.hold), draw3D: bandFade < 1 };
  }

  /**
   * The far map: its tiles from the band on (they load while the camera turns down, before it fades in), prepared for
   * the screen (FarMap.prepareComposite), over the 3D map with the fade. Past the band (no 3D map) only when the view or its tiles
   * changed: the canvas keeps the last. MapRenderer.present puts it on the screen after.
   * drew3D: the 3D map drew this frame; blurred: the zoom blur went over the last frame (the canvas holds it blurred).
   * Returns whether the far map goes on the screen in this frame.
   */
  public draw(fade: number, drew3D: boolean, blurred: boolean): boolean {
    const { renderer, mapManager: map, mapRenderer, cameraRig: rig } = this.host;
    const camera = rig.camera;
    const destination = rig.destination, origin = rig.leaving;
    // a flight on its way up out of the 3D map: the tiles of the place it leaves load before it reaches the band
    const before = rig.band <= 0 && fade <= 0;
    if (before) {
      this.drawnFade = -1;
      this.labels?.update(() => null, 0, false);
      if (!origin) return false;
    }
    const flight = destination ? { destination, origin, viewFirst: origin !== null && rig.band < 1, relightAtTop: rig.relightPending } : null;
    const farMap = this.farMap ??= this.create();
    farMap.setShading(mapRenderer.updateFarShading());
    const canvas = renderer.canvas;
    const changed = farMap.update(camera, rig.globe, canvas.width, canvas.height, { flight, viewTiles: !before, held: this.hold > 0 });
    if (before) return false;
    // also on the frame after a zoom blurred one, without a change: the canvas would keep the blurred image
    const drawn = fade > 0 && (drew3D || changed || camera.changed || blurred || fade !== this.drawnFade);
    if (drawn) {
      // where the 3D map has no tiles yet the far map is drawn whole (see FarMap.prepareComposite)
      farMap.prepareComposite(fade, farFogStrength(camera.distance), farAtmosphere(camera.distance, map.projection), drew3D ? mapRenderer.farHoles : null);
      this.drawnFade = fade;
    } else if (fade <= 0) {
      this.drawnFade = -1;
    }
    // the names fade in over the second half of the map style
    camera.projection.resetJitter();
    const labels = fade * Math.min(Math.max(farMap.mapStyle * 2 - 1, 0), 1);
    this.labels?.update((lat, lng) => farMap.project(lat, lng), labels, camera.changed);
    return drawn;
  }

  private create(): FarMap {
    const { renderer, mapManager: map, mapRenderer, labelsParent } = this.host;
    const farMap = new FarMap(renderer, map.projection, map.tileService, mapRenderer.sky, mapRenderer.geometry.farPalette, mapRenderer.screen.material);
    farMap.debugTiles = this.showTiles;
    if (labelsParent) this.labels = new FarMapLabels(labelsParent, renderer.canvas, this.host.onPickCity);
    return farMap;
  }

  public destruct(): void {
    this.farMap?.destruct();
    this.labels?.destruct();
  }
}
