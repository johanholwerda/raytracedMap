import { loadCities, type City } from '../map/worldCities';

/** Where a lat / lng is on the screen (NDC, y up), null where it isn't in view: FarMap.project. */
export type LatLngProjector = (lat: number, lng: number) => { x: number; y: number } | null;

// the labels on the screen at most
const LABELS_MAX = 60;
// the font size (CSS px) and weight by population
const SIZES: { population: number; size: number; weight: number }[] = [
  { population: 5e6, size: 16, weight: 700 },
  { population: 1e6, size: 14, weight: 650 },
  { population: 0, size: 12, weight: 550 },
];
// the room (CSS px) kept free around a label
const PADDING = 4;
// the dot before the name, and the gap after it
const DOT = 5;
const GAP = 4;

type Label = { element: HTMLDivElement; text: HTMLSpanElement; city: City | null };
type Box = { x0: number; y0: number; x1: number; y1: number; city?: City };
// a click: the pointer moved at most this many CSS px and was down at most this many ms
const CLICK_MOVE_PX = 6;
const CLICK_MS = 500;
// the labels take clicks from this opacity on
const CLICKABLE_OPACITY = .3;

/**
 * The names of the cities on the far map in its map style (see mapStyleWeight of FarMap): DOM labels over the canvas,
 * the cities of worldCitiesData.ts (all over 100k inhabitants) at their place in the plane of the far map. The largest
 * first, a city whose label would overlap one already placed is left out: with the same view the same labels, panning
 * doesn't make them flicker. Placed again only when the camera or the opacity changed. They never take a pointer event:
 * a drag that starts on a label pans the map. A click on the canvas in the box of a label (a press that doesn't move)
 * picks its city (onPick), the cursor is a pointer over them.
 */
export default class FarMapLabels {
  private readonly container: HTMLDivElement;
  private readonly labels: Label[] = [];
  private cities: City[] | null = null;
  // what the labels were placed for, see update
  private placedVersion = -1;
  private placedOpacity = -1;
  // the boxes of the labels on the screen (CSS px, relative to the container), with their cities
  private boxes: Box[] = [];
  private readonly abort = new AbortController();
  private cameraVersion = 0;

  /** canvas: the clicks and the hovers; onPick: a label was clicked. */
  constructor(parent: HTMLElement, private canvas: HTMLCanvasElement, private onPick: (city: City) => void) {
    const signal = this.abort.signal;
    let downX = 0, downY = 0, downTime = 0;
    canvas.addEventListener('pointerdown', (e) => {
      downX = e.clientX; downY = e.clientY; downTime = performance.now();
    }, { signal });
    canvas.addEventListener('pointerup', (e) => {
      if (Math.hypot(e.clientX - downX, e.clientY - downY) > CLICK_MOVE_PX || performance.now() - downTime > CLICK_MS) return;
      const city = this.cityAt(e.clientX, e.clientY);
      if (city) this.onPick(city);
    }, { signal });
    canvas.addEventListener('pointermove', (e) => {
      if (e.buttons) return;
      const over = this.cityAt(e.clientX, e.clientY) !== null;
      if (over !== (canvas.style.cursor === 'pointer')) canvas.style.cursor = over ? 'pointer' : '';
    }, { signal });
    const container = this.container = document.createElement('div');
    Object.assign(container.style, {
      position: 'absolute', inset: '0', overflow: 'hidden', pointerEvents: 'none', zIndex: '2', display: 'none',
      font: '500 12px system-ui, -apple-system, "Segoe UI", Roboto, sans-serif', color: '#1f1b23',
    } as CSSStyleDeclaration);
    parent.appendChild(container);
    void loadCities().then((cities) => {
      this.cities = cities;
      this.placedVersion = -1;
    });
  }

  /**
   * Every frame. opacity: of the labels, 0 hides them (the map style isn't there, or the far map isn't drawn).
   * changed: whether the camera moved since the last frame.
   */
  public update(project: LatLngProjector, opacity: number, changed: boolean): void {
    if (changed) this.cameraVersion++;
    if (opacity <= 0 || !this.cities) {
      this.container.style.display = 'none';
      this.placedOpacity = -1;
      this.boxes = [];
      if (this.canvas.style.cursor === 'pointer') this.canvas.style.cursor = '';
      return;
    }
    this.container.style.display = '';
    if (opacity !== this.placedOpacity) {
      this.container.style.opacity = String(opacity);
      this.placedOpacity = opacity;
    }
    if (this.placedVersion === this.cameraVersion) return;
    this.placedVersion = this.cameraVersion;
    this.place(project);
  }

  private place(project: LatLngProjector): void {
    const width = this.container.clientWidth, height = this.container.clientHeight;
    const placed: Box[] = [];
    let used = 0;
    for (const city of this.cities!) {
      if (used === LABELS_MAX) break;
      // behind the horizon of the globe: none
      const p = project(city.lat, city.lng);
      if (!p) continue;
      const sx = (p.x * .5 + .5) * width, sy = (.5 - p.y * .5) * height;
      if (sx < 0 || sy < 0 || sx > width || sy > height) continue;
      const style = SIZES.find((s) => city.population >= s.population)!;
      const textWidth = city.name.length * style.size * .56;
      const box = { x0: sx - DOT / 2 - PADDING, y0: sy - style.size * .7 - PADDING, x1: sx + DOT / 2 + GAP + textWidth + PADDING, y1: sy + style.size * .7 + PADDING };
      if (box.x1 > width) continue;
      if (placed.some((b) => b.x0 < box.x1 && box.x0 < b.x1 && b.y0 < box.y1 && box.y0 < b.y1)) continue;
      placed.push({ ...box, city });
      const label = this.label(used++);
      if (label.city !== city) {
        label.city = city;
        label.text.textContent = city.name;
        label.text.style.fontSize = `${style.size}px`;
        label.text.style.fontWeight = String(style.weight);
      }
      label.element.style.display = 'flex';
      label.element.style.transform = `translate(${(sx - DOT / 2).toFixed(1)}px, ${sy.toFixed(1)}px)`;
    }
    this.boxes = placed;
    for (let i = used; i < this.labels.length; i++) {
      this.labels[i].element.style.display = 'none';
      this.labels[i].city = null;
    }
  }

  /** Label i of the pool, made when it isn't there yet. */
  private label(i: number): Label {
    let label = this.labels[i];
    if (label) return label;
    const element = document.createElement('div');
    Object.assign(element.style, {
      position: 'absolute', left: '0', top: '0', display: 'flex', alignItems: 'center', gap: `${GAP}px`,
      whiteSpace: 'nowrap', pointerEvents: 'none', translate: '0 -50%',
    } as CSSStyleDeclaration);
    const dot = document.createElement('span');
    Object.assign(dot.style, {
      width: `${DOT}px`, height: `${DOT}px`, borderRadius: '50%', background: '#1f1b23', boxShadow: '0 0 0 1.5px #fff', flex: 'none',
    } as CSSStyleDeclaration);
    const text = document.createElement('span');
    Object.assign(text.style, {
      textShadow: '0 0 2px #fff, 0 0 3px #fff, 0 0 4px #fff',
    } as CSSStyleDeclaration);
    element.append(dot, text);
    this.container.appendChild(element);
    label = { element, text, city: null };
    this.labels.push(label);
    return label;
  }

  /** The city of the label at the client position, null for none (or the labels too faint to click). */
  private cityAt(clientX: number, clientY: number): City | null {
    if (this.placedOpacity < CLICKABLE_OPACITY) return null;
    const rect = this.container.getBoundingClientRect();
    const x = clientX - rect.left, y = clientY - rect.top;
    // the boxes have the padding around them: the label itself
    const box = this.boxes.find((b) => x >= b.x0 + PADDING && x <= b.x1 - PADDING && y >= b.y0 + PADDING && y <= b.y1 - PADDING);
    return box?.city ?? null;
  }

  public destruct(): void {
    this.abort.abort();
    this.container.remove();
  }
}
