/*
The ground of a map tile as a height field (see ElevationService.getTileGrid): a grid of cells over the tile in map
coordinates (x, north), uniform in both, and a mesh on it (simplify): a right triangulated irregular network, its
triangles split where they are too far off the heights, its edges the same as its neighbours'. The ground is planar on
each triangle, so a flat polygon lies on it exactly when it is cut along the lines the triangles split along and its
vertices are lifted to the ground: drapeTriangles, and drapePolygons, which cuts a polygon before it is triangulated.
The ground mesh (buildMesh) has the same triangles.

The normals are smooth: at the grid points from the heights around them (central differences; the grid comes with a
ring of the neighbour tiles' heights, so 2 tiles get the same normals on their shared edge), inside a triangle of the
ground interpolated between its 3 corners. A vertex of the ground mesh or of a draped layer has the normal there in its
.w, see encodeTerrainNormal: the interpolation over a piece of a layer is the one over the ground under it.

Pure (no renderer imports): runs in the map worker.
 */
import { hypot3 } from 'webGPU-framework/renderer/utils/MathUtils';
import { triangulate, Triangles } from './triangulate';

/**
 * The coarsest level of detail of the ground of a far tile (WorldTileStreamer.terrainLevel), see TERRAIN_TOLERANCE_M.
 */
export const TERRAIN_LOD_MAX = 2;

/**
 * How far the ground mesh of a tile may be off its heights (m, at any grid point), per level of detail: the tolerance
 * of TerrainGrid.simplify. The buildings and the trees stand on the mesh of level 0 at every level.
 */
export const TERRAIN_TOLERANCE_M = [1, 4, 16];

/**
 * The tolerance (m) of the vertices of the edges of a tile, at every level, see simplify: the neighbours of an edge get
 * the same vertices from it whatever their levels.
 */
export const TERRAIN_EDGE_TOLERANCE_M = 1;

/** Floats per vertex of a GridMesh and of buildMesh. */
export const GRID_VERTEX_FLOATS = 4;

/**
 * The grid points in the mesh (TerrainGrid.flags): VERTEX_OUT not, VERTEX_IN a vertex at its height, VERTEX_SNAPPED a
 * vertex on an edge of the tile that its neighbour may not have, put on the edge's line between the vertices of the edge.
 */
export const VERTEX_OUT = 0;
export const VERTEX_IN = 1;
export const VERTEX_SNAPPED = 2;

/**
 * A mesh in engine space that drapeTriangles appends to: x, height, -north and the normal (encodeTerrainNormal, or
 * NO_NORMAL) per vertex, 3 indices per triangle. In typed arrays that grow by doubling: as number[] the pushes and the
 * copy into a Float32Array at the end were a tenth of the time of a tile, and garbage of 8 bytes per float. Made once
 * and used for mesh after mesh (reset): a new large array is memory the OS has to hand out and clear, which takes
 * much longer than writing to it, and longer still with all the map workers asking at once.
 */
export class GridMesh {
  // public for TerrainGrid, which writes the vertices in place (see allocVertex)
  public vertexData = new Float32Array(16384 * GRID_VERTEX_FLOATS);
  private indexData = new Uint32Array(16384 * 6);
  public vertexCount = 0;
  public indexCount = 0;

  /** Empty again, the arrays stay. */
  public reset(): void {
    this.vertexCount = 0;
    this.indexCount = 0;
  }

  /**
   * A new vertex: returns where its GRID_VERTEX_FLOATS go in vertexData (read vertexData after the call, it may have
   * grown), its index is that / GRID_VERTEX_FLOATS. Not a push of its 4 floats: numbers passed to a function that isn't
   * inlined each become an object on the heap.
   */
  public allocVertex(): number {
    const o = this.vertexCount * GRID_VERTEX_FLOATS;
    if (o + GRID_VERTEX_FLOATS > this.vertexData.length) {
      const grown = new Float32Array(this.vertexData.length * 2);
      grown.set(this.vertexData);
      this.vertexData = grown;
    }
    this.vertexCount++;
    return o;
  }

  public pushTriangle(a: number, b: number, c: number): void {
    const o = this.indexCount;
    if (o + 3 > this.indexData.length) {
      const grown = new Uint32Array(this.indexData.length * 2);
      grown.set(this.indexData);
      this.indexData = grown;
    }
    const d = this.indexData;
    d[o] = a; d[o + 1] = b; d[o + 2] = c;
    this.indexCount = o + 3;
  }

  /** The vertices and the indices in arrays of their own, of their size. */
  public finish(): { vertices: Float32Array; indices: Uint32Array } {
    return {
      vertices: this.vertexData.slice(0, this.vertexCount * GRID_VERTEX_FLOATS),
      indices: this.indexData.slice(0, this.indexCount),
    };
  }
}

// the steps of each of the 2 encoded components of a normal: 11 bits
const NORMAL_STEPS = 2047;
/** The .w of a vertex without a normal of its own (the flat ground, the water): up, see terrainNormal.wgsl. */
export const NO_NORMAL = -1;

/**
 * A unit normal with y > 0 in the .w of a vertex: x and z in 11 bits each, qx * 2048 + qz, an integer under 2^24, so a
 * float holds it exactly (a bitcast u32 could be a NaN, which a copy may change). y follows from x and z. Decoded by
 * decodeTerrainNormal of terrainNormal.wgsl.
 */
export function encodeTerrainNormal(nx: number, nz: number): number {
  const q = (n: number) => Math.round((Math.min(Math.max(n, -1), 1) * .5 + .5) * NORMAL_STEPS);
  return q(nx) * 2048 + q(nz);
}

/**
 * A roof the ground has to stay under, see TerrainGrid.lowerUnderRoofs: its rings (x, north per point; ring r ends
 * before point ringEnds[r], the outline first, then the holes in it) and the height (world units) the ground may have
 * under it. raise: set by lowerUnderRoofs when the roof has to go up by this much instead (world units).
 */
export type GroundRoof = { coords: ArrayLike<number>; ringEnds: number[]; cap: number; raise?: number };

/**
 * Where the ground has to stay under a roof (TerrainGrid.lowerUnderRoofs): per limit a half cell of the grid (cell * 2 +
 * half, see cellDiagonals), the height the ground may have there (world units) and the corners of the part of the roof's
 * outline in the half cell (u, v in grid coordinates): a plane is under the roof there when it is at its corners.
 */
export class RoofLimits {
  public count = 0;
  public halfCells = new Int32Array(256);
  public caps = new Float64Array(256);
  // limit c has the points pointStarts[c] to pointStarts[c + 1]
  public pointStarts = new Int32Array(257);
  public points = new Float32Array(4096);
  /** Whether lowerUnderRoofs lowered a grid point. */
  public lowered = false;
  /** How far over its height a plane is still under a roof (world units): the heights are rounded to floats. */
  public slack = 0;

  /** A limit: the first m points (s, t) of clip, along the legs of the half cell from its right angle (ai, aj). */
  public push(halfCell: number, cap: number, clip: Float64Array, m: number, ai: number, aj: number, su: number, sv: number): void {
    if (this.count === this.halfCells.length) {
      const size = this.count * 2;
      const halfCells = new Int32Array(size), caps = new Float64Array(size), pointStarts = new Int32Array(size + 1);
      halfCells.set(this.halfCells); caps.set(this.caps); pointStarts.set(this.pointStarts);
      this.halfCells = halfCells; this.caps = caps; this.pointStarts = pointStarts;
    }
    const start = this.pointStarts[this.count];
    if ((start + m) * 2 > this.points.length) {
      const points = new Float32Array(Math.max(this.points.length * 2, (start + m) * 2));
      points.set(this.points);
      this.points = points;
    }
    for (let p = 0; p < m; p++) {
      this.points[(start + p) * 2] = ai + su * clip[p * 2];
      this.points[(start + p) * 2 + 1] = aj + sv * clip[p * 2 + 1];
    }
    this.halfCells[this.count] = halfCell;
    this.caps[this.count] = cap;
    this.pointStarts[++this.count] = start + m;
  }
}

// lowerUnderRoofs: the least weight at a point of a roof the grid points that can be lowered must have together (the
// root of the sum of their squares). With less (the point is next to a grid point on the edge of the tile, which stays)
// they would go down many times what the ground is over the roof there
const ROOF_WEIGHT_MIN = 1 / 3;

export default class TerrainGrid {
  public readonly cells: number;
  /** The heights of the grid points (world units): (cells + 1)^2, row j (from the south) after row, i from the west. */
  public readonly heights: Float32Array;
  // the unit normal of each grid point, xyz in engine space (y up, z south)
  private readonly normals: Float32Array;
  // the heights with the ring of the neighbour tiles' around them, see the constructor and minHeight
  private readonly bordered: Float32Array;
  private readonly dx: number;
  private readonly dy: number;
  /** The grid points in the mesh: VERTEX_OUT, VERTEX_IN or VERTEX_SNAPPED each. All in (the full grid) until simplify or setFlags. */
  public flags: Uint8Array;
  /** How far the mesh may be off the heights (world units): 0 on the full grid, see simplify. */
  public error = 0;
  // the heights and the normals of the vertices of the mesh: of the grid, but the snapped points on the lines of the edges
  private meshHeights: Float32Array;
  private meshNormals: Float32Array;
  // leafAt: the corners a, b and c of the leaf, (i, j) each
  private readonly leaf = new Int32Array(6);
  // heightAt: per half cell (2 per cell, on either side of its diagonal, see cellDiagonals) the leaf over it, and per
  // leaf its plane (h = p0 + p1 * u + p2 * v in grid coordinates). Made on the first heightAt after setFlags
  private halfLeaf: Int32Array | null = null;
  private leafPlanes: Float64Array | null = null;

  /**
   * x0, y0: the south west corner of the tile, x1, y1 the north east one (map coordinates). bordered: the heights in
   * world units, (cells + 3)^2 from row and column -1 to cells + 1 (ElevationService.getTileGrid): the outer ring is in
   * the neighbour tiles, for the normals on the edges. cells: a power of 2 (the mesh is an RTIN, see simplify).
   */
  constructor(
    public readonly x0: number, public readonly y0: number, public readonly x1: number, public readonly y1: number,
    bordered: Float32Array,
  ) {
    this.bordered = bordered;
    const outer = Math.round(Math.sqrt(bordered.length));
    const n = this.cells = outer - 3;
    this.dx = (x1 - x0) / n;
    this.dy = (y1 - y0) / n;
    const side = n + 1;
    this.heights = new Float32Array(side * side);
    this.normals = new Float32Array(side * side * 3);
    const b = (i: number, j: number) => bordered[(j + 1) * outer + i + 1];
    for (let j = 0; j < side; j++) {
      for (let i = 0; i < side; i++) {
        this.heights[j * side + i] = b(i, j);
        // the surface y = h(x, north) at z = -north: the normal is (-dh/dx, 1, dh/dnorth), normalized
        const gx = (b(i + 1, j) - b(i - 1, j)) / (2 * this.dx);
        const gn = (b(i, j + 1) - b(i, j - 1)) / (2 * this.dy);
        const l = hypot3(gx, 1, gn);
        const o = (j * side + i) * 3;
        this.normals[o] = -gx / l;
        this.normals[o + 1] = 1 / l;
        this.normals[o + 2] = gn / l;
      }
    }
    this.flags = new Uint8Array(side * side).fill(VERTEX_IN);
    this.meshHeights = this.heights;
    this.meshNormals = this.normals;
  }

  /** The x of grid column i: the last one exactly at x1, where the neighbour tile has its first. */
  public gridX(i: number): number {
    return i >= this.cells ? this.x1 : this.x0 + (this.x1 - this.x0) * i / this.cells;
  }

  public gridY(j: number): number {
    return j >= this.cells ? this.y1 : this.y0 + (this.y1 - this.y0) * j / this.cells;
  }

  /**
   * The mesh of the ground from the heights: a right triangulated irregular network (RTIN, as Martini of Mapbox: the 2
   * triangles of the tile split from their right angle to the middle of their long side, again and again down to half
   * cells), split where a triangle is more than tolerance (world units) off the heights. The error of a triangle is its
   * grid point farthest from its plane (Martini takes only its middle point, which can add up to more than the
   * tolerance over the levels); the error of a point the most of the triangles it splits and of the points under them,
   * so a point in the mesh brings the points the triangles around it need: no T-junctions in the tile.
   *
   * The edges: their vertices come from their heights alone, the middle of a segment where a point of it is more than
   * edgeTolerance off its line (the triangles in 1D), so both tiles of an edge get the same, whatever their levels. They
   * are forced into the mesh. A point on an edge the mesh has besides (one the triangles inside need, or one the forcing
   * of another edge brings: the forcing reaches round the corners) is VERTEX_SNAPPED: its height and normal are put on
   * the line of the edge between the vertices around it, which the neighbour has too. So both tiles have the same edge,
   * with T-junctions where one has a point the other hasn't (see buildMesh for their pixels). The mesh is within
   * tolerance + edgeTolerance of the heights (error).
   *
   * roofs: the limits of lowerUnderRoofs, on the grid it lowered. The full grid is under the roofs, a mesh within the
   * tolerance of it need not be: where a leaf is over a roof, the half cell under the roof is forced into the mesh (the
   * point at its right angle, which splits the triangle over it), and the mesh is made again, until no leaf is.
   */
  public simplify(tolerance: number, edgeTolerance: number, roofs: RoofLimits | null = null): void {
    const n = this.cells, side = n + 1, h = this.heights;
    const base = new Float32Array(side * side);
    forEachNode(n, (ax, ay, bx, by, cx, cy, parent) => {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1, m = my * side + mx;
      // the finest triangles that split: their points are a, b, c and the middle
      let e = parent ? this.triangleError(ax, ay, bx, by, cx, cy) : Math.abs(h[m] - (h[ay * side + ax] + h[by * side + bx]) * .5);
      if (parent) e = Math.max(e, base[((ay + cy) >> 1) * side + ((ax + cx) >> 1)], base[((by + cy) >> 1) * side + ((bx + cx) >> 1)]);
      if (e > base[m]) base[m] = e;
    });
    // the vertices of the edges, and the points above them
    const locked = this.lockEdges(edgeTolerance);
    // the points the roofs force into the mesh
    const forced = roofs && roofs.count > 0 ? new Uint8Array(side * side) : null;
    this.error = tolerance + edgeTolerance;
    for (;;) {
      const errors = forced ? base.slice() : base;
      for (let k = 0; k < side * side; k++) if (locked[k] || (forced && forced[k])) errors[k] = Infinity;
      forEachNode(n, (ax, ay, bx, by, cx, cy, parent) => {
        if (!parent) return;
        const m = ((ay + by) >> 1) * side + ((ax + bx) >> 1);
        const e = Math.max(errors[((ay + cy) >> 1) * side + ((ax + cx) >> 1)], errors[((by + cy) >> 1) * side + ((bx + cx) >> 1)]);
        if (e > errors[m]) errors[m] = e;
      });
      const flags = new Uint8Array(side * side);
      for (let k = 0; k < side * side; k++) flags[k] = errors[k] > tolerance ? VERTEX_IN : VERTEX_OUT;
      flags[0] = flags[n] = flags[n * side] = flags[n * side + n] = VERTEX_IN;
      for (let a = 1; a < n; a++) {
        for (const k of [a, n * side + a, a * side, a * side + n]) if (flags[k] && !locked[k]) flags[k] = VERTEX_SNAPPED;
      }
      this.setFlags(flags);
      if (!forced || !this.forceUnderRoofs(roofs!, forced)) break;
    }
  }

  /**
   * simplify: the right angles of the half cells of roofs whose leaf of the mesh is over the roof there into forced.
   * Returns whether it added one. A half cell that is forced already stays over its roof: its own corners are (on the
   * edge of the tile, see lowerUnderRoofs).
   */
  private forceUnderRoofs(roofs: RoofLimits, forced: Uint8Array): boolean {
    if (!this.halfLeaf) this.leafTable();
    const n = this.cells, side = n + 1, diagonals = cellDiagonals(n);
    const halfLeaf = this.halfLeaf!, planes = this.leafPlanes!, points = roofs.points, starts = roofs.pointStarts;
    let added = false;
    for (let c = 0; c < roofs.count; c++) {
      const halfCell = roofs.halfCells[c], l = halfLeaf[halfCell] * 3, cap = roofs.caps[c] + roofs.slack;
      const p0 = planes[l], pu = planes[l + 1], pv = planes[l + 2];
      let over = false;
      for (let p = starts[c]; p < starts[c + 1] && !over; p++) over = p0 + pu * points[p * 2] + pv * points[p * 2 + 1] > cap;
      if (!over) continue;
      const cell = halfCell >> 1, half = halfCell & 1, d = diagonals[cell];
      // its right angle, see the halves in lowerUnderRoofs: in the east of the cell for the south east and the north east
      // half, in the north for the second half of both diagonals
      const east = d === 0 ? half === 0 : half === 1;
      const k = (((cell / n) | 0) + half) * side + cell % n + (east ? 1 : 0);
      if (forced[k]) continue;
      forced[k] = 1;
      added = true;
    }
    return added;
  }

  /**
   * Lowers the ground under roofs: called on the grid of the heights as they come (the buildings stand on it, see
   * partGrounds of worldGeometryCore.ts), it lowers heightsM (the heights this grid was made of, m: world units /
   * metersToNorm), for the grid the ground mesh is then made of (simplify with the limits this returns).
   *
   * The ground must be under roof.cap over each roof (its outline without its holes: a courtyard is no roof). On the full
   * grid it is planar per half cell, so per half cell and roof: the roof is cut to the half cell, and where the plane is
   * over the cap at a corner of the cut (it is highest at one of them), the 3 grid points of the half cell go down, each
   * by its weight at that corner: the grid points next to the roof move, the ones far from it hardly. A grid point
   * lowered for one roof is lower for all the others, so one pass over the roofs is enough.
   * downMax (world units): the ground isn't lowered for a roof it is further over than this anywhere: a long building
   * across a hill (it stands on the lowest ground under it), or a stadium whose stands are a hill in the heights while
   * its height in the map is that of 1 floor over the pitch. Its ground is right and its place isn't, and the ground
   * would get a pit with its outline. The roof goes up instead, by what the ground is over it (roof.raise, its limits
   * are for the raised roof), so the ground under it stays as it is. Up to raiseMax (world units): further over it (a
   * building under the ground, a viaduct across a valley) the roof is left under the ground, without limits. No grid
   * point goes down further than downMax either, over all the roofs around it.
   * The grid points on the edges of the tile stay: the neighbour tile has them too, and knows other roofs (its own, and
   * of a building near the edge only the part in its buffer). The others of their half cells go down further instead
   * (see ROOF_WEIGHT_MIN), but the ground can stay over a roof in the cells along the edges.
   *
   * reach (world units): the limits returned are those of the half cells whose ground is less than this under the roof,
   * what a mesh can be over its heights (the error of simplify at the level it is made at). null: no roof is that close.
   */
  public lowerUnderRoofs(
    heightsM: Float32Array, metersToNorm: number, roofs: GroundRoof[], reach: number, downMax: number, raiseMax: number,
  ): RoofLimits | null {
    const n = this.cells, side = n + 1, outer = n + 3, diagonals = cellDiagonals(n);
    // the heights as they are lowered
    const h = Float64Array.from(this.heights);
    const changed = new Uint8Array(side * side);
    const limits = new RoofLimits();
    // the rings of a roof in grid coordinates, and their cuts: a cut by a line adds at most a point per edge, 3 cuts
    let ring = new Float64Array(64), clipA = new Float64Array(32 * 32), clipB = new Float64Array(32 * 32);
    let holeA = clipA, holeB = clipB;
    // Limit c: its grid points into corner (the right angle, then the ones along u and v) and whether each can go down
    // into free (not on an edge of the tile). lower false: returns the most the plane of its half cell is over its cap,
    // on the heights as they came. True: lowers its grid points until it isn't, on the heights as they are now
    const corner = new Int32Array(3), free = new Uint8Array(3), raw = this.heights;
    const fit = (c: number, lower: boolean): number => {
      const halfCell = limits.halfCells[c], cell = halfCell >> 1, half = halfCell & 1, d = diagonals[cell];
      const su = d === 0 ? (half === 0 ? -1 : 1) : (half === 0 ? 1 : -1), sv = half === 0 ? 1 : -1;
      const ai = cell % n + (su < 0 ? 1 : 0), aj = ((cell / n) | 0) + (sv < 0 ? 1 : 0);
      const ka = corner[0] = aj * side + ai, kb = corner[1] = ka + su, kc = corner[2] = ka + sv * side;
      const rowFree = aj > 0 && aj < n, columnFree = ai > 0 && ai < n;
      free[0] = rowFree && columnFree ? 1 : 0;
      free[1] = rowFree && ai + su > 0 && ai + su < n ? 1 : 0;
      free[2] = columnFree && aj + sv > 0 && aj + sv < n ? 1 : 0;
      const cap = limits.caps[c], points = limits.points;
      let most = 0;
      for (let p = limits.pointStarts[c]; p < limits.pointStarts[c + 1]; p++) {
        const s = su * (points[p * 2] - ai), t = sv * (points[p * 2 + 1] - aj);
        if (!lower) {
          most = Math.max(most, raw[ka] + (raw[kb] - raw[ka]) * s + (raw[kc] - raw[ka]) * t - cap);
          continue;
        }
        const over = h[ka] + (h[kb] - h[ka]) * s + (h[kc] - h[ka]) * t - cap;
        if (over <= 0) continue;
        // each grid point by its weight at the point: the least they can move together (the sum of the squares) to
        // take the plane down by `over` there. A point of the roof next to a grid point moves that one, not all 3
        const wa = (1 - s - t) * free[0], wb = s * free[1], wc = t * free[2], sum = wa * wa + wb * wb + wc * wc;
        if (sum < ROOF_WEIGHT_MIN * ROOF_WEIGHT_MIN) continue;
        const scale = over / sum;
        for (let q = 0; q < 3; q++) {
          const w = q === 0 ? wa : q === 1 ? wb : wc;
          if (w <= 0) continue;
          const k = corner[q];
          // no further than downMax under what it was
          h[k] = Math.max(h[k] - scale * w, raw[k] - downMax);
          changed[k] = 1;
        }
      }
      return most;
    };
    for (const roof of roofs) {
      const total = roof.coords.length >> 1, ringEnds = roof.ringEnds, count = ringEnds[0], cap = roof.cap;
      if (count < 3) continue;
      if (ring.length < total * 2) {
        ring = new Float64Array(total * 4);
        clipA = new Float64Array(total * 64);
        clipB = new Float64Array(total * 64);
        holeA = new Float64Array(total * 64);
        holeB = new Float64Array(total * 64);
      } else if (ringEnds.length > 1 && holeA === clipA) {
        holeA = new Float64Array(clipA.length);
        holeB = new Float64Array(clipA.length);
      }
      // the cells of the box of its outline
      let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
      for (let p = 0; p < total; p++) {
        const u = ring[p * 2] = (roof.coords[p * 2] - this.x0) / this.dx, v = ring[p * 2 + 1] = (roof.coords[p * 2 + 1] - this.y0) / this.dy;
        if (p >= count) continue;
        if (u < u0) u0 = u; if (u > u1) u1 = u;
        if (v < v0) v0 = v; if (v > v1) v1 = v;
      }
      if (u1 <= 0 || u0 >= n || v1 <= 0 || v0 >= n) continue;
      const i0 = Math.max(Math.floor(u0), 0), i1 = Math.min(Math.floor(u1), n - 1);
      const j0 = Math.max(Math.floor(v0), 0), j1 = Math.min(Math.floor(v1), n - 1);
      // its limits, and the furthest the ground is over it: of the heights as they came, so a roof is left under the ground
      // or not whatever the roofs before it lowered
      const first = limits.count;
      let roofOver = 0;
      for (let j = j0; j <= j1; j++) {
        for (let i = i0; i <= i1; i++) {
          const k = j * side + i;
          if (Math.max(raw[k], raw[k + 1], raw[k + side], raw[k + side + 1]) <= cap - reach) continue;
          const d = diagonals[j * n + i];
          for (let half = 0; half < 2; half++) {
            // the half cell from its right angle (ai, aj): s along its leg in u, t along its leg in v, both 0 to 1 and
            // s + t <= 1 in it. Diagonal 0: the south east half, then the north west one. 1: south west, north east
            const su = d === 0 ? (half === 0 ? -1 : 1) : (half === 0 ? 1 : -1), sv = half === 0 ? 1 : -1;
            const ai = i + (su < 0 ? 1 : 0), aj = j + (sv < 0 ? 1 : 0);
            const ka = aj * side + ai;
            if (Math.max(raw[ka], raw[ka + su], raw[ka + sv * side]) <= cap - reach) continue;
            let m = clipHalfCell(ring, 0, count, ai, aj, su, sv, clipA, clipB);
            if (m < 3) continue;
            if (ringEnds.length > 1) {
              // without the corners in a hole (those of the half cell), with the corners of the holes in the half cell
              let kept = 0;
              for (let p = 0; p < m; p++) {
                const s = clipB[p * 2], t = clipB[p * 2 + 1], u = ai + su * s, v = aj + sv * t;
                let inHole = false;
                for (let r = 1; r < ringEnds.length && !inHole; r++) inHole = insideRing(ring, ringEnds[r - 1], ringEnds[r], u, v);
                if (inHole) continue;
                clipB[kept * 2] = s; clipB[kept * 2 + 1] = t;
                kept++;
              }
              m = kept;
              for (let r = 1; r < ringEnds.length; r++) {
                const cut = clipHalfCell(ring, ringEnds[r - 1], ringEnds[r], ai, aj, su, sv, holeA, holeB);
                for (let p = 0; p < cut; p++) {
                  const s = holeB[p * 2], t = holeB[p * 2 + 1];
                  // a corner of the half cell is in the hole, not on its edge
                  if ((Math.abs(s) < 1e-9 || Math.abs(s - 1) < 1e-9 ? 1 : 0) + (Math.abs(t) < 1e-9 || Math.abs(t - 1) < 1e-9 ? 1 : 0) +
                    (Math.abs(s + t - 1) < 1e-9 ? 1 : 0) >= 2) continue;
                  clipB[m * 2] = s; clipB[m * 2 + 1] = t;
                  m++;
                }
              }
              if (m === 0) continue;
            }
            limits.push((j * n + i) * 2 + half, cap, clipB, m, ai, aj, su, sv);
            roofOver = Math.max(roofOver, fit(limits.count - 1, false));
          }
        }
      }
      if (roofOver > downMax) {
        if (roofOver > raiseMax) {
          limits.count = first;
          continue;
        }
        roof.raise = roofOver;
        for (let c = first; c < limits.count; c++) limits.caps[c] += roofOver;
        continue;
      }
      if (roofOver > 0) for (let c = first; c < limits.count; c++) fit(c, true);
    }
    if (limits.count === 0) return null;
    for (let k = 0; k < side * side; k++) {
      if (!changed[k] || h[k] >= this.heights[k]) continue;
      heightsM[(((k / side) | 0) + 1) * outer + k % side + 1] = h[k] / metersToNorm;
      limits.lowered = true;
    }
    return limits;
  }

  /**
   * The normals of the grid points on the edges of the tile from raw, the grid of the heights before lowerUnderRoofs
   * lowered them: the neighbour tiles make the normals of the edges from the heights as they come (their ring), and the
   * 2 tiles of an edge have the same normals on it.
   */
  public edgeNormalsFrom(raw: TerrainGrid): void {
    const n = this.cells, side = n + 1;
    for (const [first, step] of [[0, 1], [n * side, 1], [0, side], [n, side]]) {
      for (let a = 0; a <= n; a++) {
        const o = (first + a * step) * 3;
        this.normals[o] = raw.normals[o]; this.normals[o + 1] = raw.normals[o + 1]; this.normals[o + 2] = raw.normals[o + 2];
      }
    }
  }

  /** The mesh of flags (simplify's, from the worker to TerrainHeightField). */
  public setFlags(flags: Uint8Array): void {
    this.flags = flags;
    this.halfLeaf = null;
    this.leafPlanes = null;
    this.meshHeights = this.heights;
    this.meshNormals = this.normals;
    const n = this.cells, side = n + 1;
    // the snapped points: on the line between the vertices of their edge around them
    for (const [first, step] of [[0, 1], [n * side, 1], [0, side], [n, side]]) {
      let prev = 0;
      for (let a = 1; a <= n; a++) {
        if (flags[first + a * step] !== VERTEX_IN) continue;
        for (let t = prev + 1; t < a; t++) {
          const k = first + t * step;
          if (flags[k] !== VERTEX_SNAPPED) continue;
          if (this.meshHeights === this.heights) {
            this.meshHeights = this.heights.slice();
            this.meshNormals = this.normals.slice();
          }
          const p = first + prev * step, q = first + a * step, w = (t - prev) / (a - prev);
          const mh = this.meshHeights, mn = this.meshNormals;
          mh[k] = mh[p] + (mh[q] - mh[p]) * w;
          const nx = mn[p * 3] + (mn[q * 3] - mn[p * 3]) * w;
          const ny = mn[p * 3 + 1] + (mn[q * 3 + 1] - mn[p * 3 + 1]) * w;
          const nz = mn[p * 3 + 2] + (mn[q * 3 + 2] - mn[p * 3 + 2]) * w;
          const l = hypot3(nx, ny, nz) || 1;
          mn[k * 3] = nx / l; mn[k * 3 + 1] = ny / l; mn[k * 3 + 2] = nz / l;
        }
        prev = a;
      }
    }
  }

  /** The farthest grid point of the triangle (a, b, c) (grid coordinates, its edges in it) from its plane. */
  private triangleError(ax: number, ay: number, bx: number, by: number, cx: number, cy: number): number {
    const side = this.cells + 1, h = this.heights;
    const ha = h[ay * side + ax], dhb = h[by * side + bx] - ha, dhc = h[cy * side + cx] - ha;
    const e1x = bx - ax, e1y = by - ay, e2x = cx - ax, e2y = cy - ay;
    const det = e1x * e2y - e2x * e1y, inv = 1 / det;
    const x0 = Math.min(ax, bx, cx), x1 = Math.max(ax, bx, cx), y0 = Math.min(ay, by, cy), y1 = Math.max(ay, by, cy);
    let err = 0;
    for (let y = y0; y <= y1; y++) {
      for (let x = x0; x <= x1; x++) {
        // the barycentric weights of b and c times det, integers: in the triangle when both and det - their sum have
        // the sign of det (or are 0)
        const wb = (x - ax) * e2y - e2x * (y - ay), wc = e1x * (y - ay) - (x - ax) * e1y;
        if (det > 0 ? wb < 0 || wc < 0 || wb + wc > det : wb > 0 || wc > 0 || wb + wc < det) continue;
        const e = Math.abs(h[y * side + x] - ha - (wb * dhb + wc * dhc) * inv);
        if (e > err) err = e;
      }
    }
    return err;
  }

  /**
   * The vertices of the 4 edges (1 per grid point, the corners in): each edge split in the middle of a segment where a
   * point of it is more than tolerance off the line of the segment, and so on in its halves.
   */
  private lockEdges(tolerance: number): Uint8Array {
    const n = this.cells, side = n + 1, h = this.heights;
    const locked = new Uint8Array(side * side);
    locked[0] = locked[n] = locked[n * side] = locked[n * side + n] = 1;
    const split = (first: number, step: number, s: number, e: number): void => {
      if (e - s < 2) return;
      const hs = h[first + s * step], he = h[first + e * step];
      let err = 0;
      for (let t = s + 1; t < e; t++) err = Math.max(err, Math.abs(h[first + t * step] - hs - (he - hs) * (t - s) / (e - s)));
      if (err <= tolerance) return;
      const m = (s + e) >> 1;
      locked[first + m * step] = 1;
      split(first, step, s, m);
      split(first, step, m, e);
    };
    for (const [first, step] of [[0, 1], [n * side, 1], [0, side], [n, side]]) split(first, step, 0, n);
    return locked;
  }

  /** The leaf of the mesh at (u, v) (grid coordinates) into leaf. */
  private leafAt(u: number, v: number): void {
    const n = this.cells, side = n + 1, f = this.flags;
    let ax: number, ay: number, bx: number, by: number, cx: number, cy: number;
    if (u >= v) { ax = 0; ay = 0; bx = n; by = n; cx = n; cy = 0; } else { ax = n; ay = n; bx = 0; by = 0; cx = 0; cy = n; }
    for (;;) {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (Math.abs(ax - cx) + Math.abs(ay - cy) <= 1 || f[my * side + mx] === VERTEX_OUT) break;
      // the child (c, a, m) when (u, v) is on a's side of the line from c to m, else (b, c, m)
      const s = (mx - cx) * (v - cy) - (my - cy) * (u - cx), sa = (mx - cx) * (ay - cy) - (my - cy) * (ax - cx);
      if ((s >= 0) === (sa >= 0)) { bx = ax; by = ay; ax = cx; ay = cy; } else { ax = bx; ay = by; bx = cx; by = cy; }
      cx = mx; cy = my;
    }
    const l = this.leaf;
    l[0] = ax; l[1] = ay; l[2] = bx; l[3] = by; l[4] = cx; l[5] = cy;
  }

  /**
   * The height of the ground at (x, north), on the triangle of the mesh there. Outside the tile the nearest point on
   * its edge. By the leaf of the half cell there (leafTable): it runs a few times per car per frame on the main thread,
   * and down the tree to the leaf (leafAt) it took 3 times as long as on the full grid before the mesh.
   */
  public heightAt(x: number, y: number): number {
    const n = this.cells;
    if (!this.halfLeaf) this.leafTable();
    const u = Math.min(Math.max((x - this.x0) / this.dx, 0), n), v = Math.min(Math.max((y - this.y0) / this.dy, 0), n);
    const i = Math.min(u | 0, n - 1), j = Math.min(v | 0, n - 1), fu = u - i, fv = v - j, cell = j * n + i;
    const half = cellDiagonals(n)[cell] === 0 ? (fu >= fv ? 0 : 1) : (fu + fv <= 1 ? 0 : 1);
    const p = this.leafPlanes!, l = this.halfLeaf![cell * 2 + half] * 3;
    return p[l] + p[l + 1] * u + p[l + 2] * v;
  }

  /**
   * halfLeaf and leafPlanes: each leaf of the mesh over the half cells it covers. A cell is in 1 leaf or split along its
   * diagonal into 2: the leaves have their corners on grid points and their sides on grid lines or on the diagonals of
   * the cells they cross, which are the diagonals of the finest triangles (cellDiagonals).
   */
  private leafTable(): void {
    const n = this.cells, side = n + 1, f = this.flags, h = this.meshHeights, diagonals = cellDiagonals(n);
    const halfLeaf = new Int32Array(2 * n * n);
    let planes = new Float64Array(3 * 1024), count = 0;
    const walk = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number): void => {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (Math.abs(ax - cx) + Math.abs(ay - cy) > 1 && f[my * side + mx] !== VERTEX_OUT) {
        walk(cx, cy, ax, ay, mx, my);
        walk(bx, by, cx, cy, mx, my);
        return;
      }
      // its plane
      const ha = h[ay * side + ax], dhb = h[by * side + bx] - ha, dhc = h[cy * side + cx] - ha;
      const e1x = bx - ax, e1y = by - ay, e2x = cx - ax, e2y = cy - ay, det = e1x * e2y - e2x * e1y;
      const pu = (dhb * e2y - dhc * e1y) / det, pv = (dhc * e1x - dhb * e2x) / det;
      if (count * 3 + 3 > planes.length) {
        const grown = new Float64Array(planes.length * 2);
        grown.set(planes);
        planes = grown;
      }
      planes[count * 3] = ha - pu * ax - pv * ay; planes[count * 3 + 1] = pu; planes[count * 3 + 2] = pv;
      // its half cells: those whose middle (a third of the way in, times 3 to stay in integers) is in it
      for (let j = Math.min(ay, by, cy); j < Math.max(ay, by, cy); j++) {
        for (let i = Math.min(ax, bx, cx); i < Math.max(ax, bx, cx); i++) {
          const cell = j * n + i, d = diagonals[cell];
          for (let half = 0; half < 2; half++) {
            // diagonal 0 (south west to north east): the south east half, then the north west one. 1: south west, north east
            const px = 3 * i + (d === 0 ? (half === 0 ? 2 : 1) : (half === 0 ? 1 : 2));
            const py = 3 * j + (d === 0 ? (half === 0 ? 1 : 2) : (half === 0 ? 1 : 2));
            const wb = (px - 3 * ax) * e2y - e2x * (py - 3 * ay), wc = e1x * (py - 3 * ay) - (px - 3 * ax) * e1y;
            const inside = det > 0 ? wb > 0 && wc > 0 && wb + wc < 3 * det : wb < 0 && wc < 0 && wb + wc > 3 * det;
            if (inside) halfLeaf[cell * 2 + half] = count;
          }
        }
      }
      count++;
    };
    walk(0, 0, n, n, n, 0);
    walk(n, n, 0, 0, 0, n);
    this.halfLeaf = halfLeaf;
    this.leafPlanes = planes;
  }

  /**
   * The normal of the ground at (x, north), encoded (encodeTerrainNormal): interpolated between the corners of the
   * triangle of the mesh there, as the rasterizer interpolates the ground mesh.
   */
  public normalAt(x: number, y: number): number {
    const n = this.cells, side = n + 1;
    const u = Math.min(Math.max((x - this.x0) / this.dx, 0), n), v = Math.min(Math.max((y - this.y0) / this.dy, 0), n);
    this.leafAt(u, v);
    const l = this.leaf, ax = l[0], ay = l[1];
    const e1x = l[2] - ax, e1y = l[3] - ay, e2x = l[4] - ax, e2y = l[5] - ay, inv = 1 / (e1x * e2y - e2x * e1y);
    const wb = ((u - ax) * e2y - e2x * (v - ay)) * inv, wc = (e1x * (v - ay) - (u - ax) * e1y) * inv, wa = 1 - wb - wc;
    const a = (ay * side + ax) * 3, b = (l[3] * side + l[2]) * 3, c = (l[5] * side + l[4]) * 3, m = this.meshNormals;
    const nx = m[a] * wa + m[b] * wb + m[c] * wc, ny = m[a + 1] * wa + m[b + 1] * wb + m[c + 1] * wc;
    const nz = m[a + 2] * wa + m[b + 2] * wb + m[c + 2] * wc;
    const len = hypot3(nx, ny, nz) || 1;
    return encodeTerrainNormal(nx / len, nz / len);
  }

  /**
   * The lowest ground under a footprint (ring [start, end) of coords): at its points and at the grid points inside it
   * (the ground under a large building can dip below all its corners), on the full grid, less error: the mesh is at most
   * that far below it. The footprint may reach a cell past the tile: there the ring of the neighbour tiles' heights is
   * read, so a building the edge of 2 tiles cuts, whose whole footprint each tile has (the buffer of the vector tile,
   * 1/64 of it: one cell at z14), stands on the same ground in both (at the same level of detail). Farther out the cell
   * of the ring goes on.
   */
  public minHeight(coords: ArrayLike<number>, start: number, end: number): number {
    const n = this.cells, outer = n + 3, b = this.bordered;
    let min = Infinity;
    let bx0 = Infinity, by0 = Infinity, bx1 = -Infinity, by1 = -Infinity;
    for (let k = start; k < end; k++) {
      const x = coords[k * 2], y = coords[k * 2 + 1];
      bx0 = Math.min(bx0, x); bx1 = Math.max(bx1, x);
      by0 = Math.min(by0, y); by1 = Math.max(by1, y);
      // on the cells from -1 to cells (the ring), each split along its diagonal from the south west
      const i = Math.min(Math.max(Math.floor((x - this.x0) / this.dx), -1), n);
      const j = Math.min(Math.max(Math.floor((y - this.y0) / this.dy), -1), n);
      const u = (x - this.ringX(i)) / this.dx, v = (y - this.ringY(j)) / this.dy;
      const o = (j + 1) * outer + i + 1;
      const sw = b[o], ne = b[o + outer + 1];
      const h = u >= v ? sw + u * (b[o + 1] - sw) + v * (ne - b[o + 1]) : sw + v * (b[o + outer] - sw) + u * (ne - b[o + outer]);
      if (h < min) min = h;
    }
    const i0 = Math.max(Math.ceil((bx0 - this.x0) / this.dx), -1), i1 = Math.min(Math.floor((bx1 - this.x0) / this.dx), n + 1);
    const j0 = Math.max(Math.ceil((by0 - this.y0) / this.dy), -1), j1 = Math.min(Math.floor((by1 - this.y0) / this.dy), n + 1);
    for (let j = j0; j <= j1; j++) {
      const y = this.ringY(j);
      for (let i = i0; i <= i1; i++) {
        const h = b[(j + 1) * outer + i + 1];
        if (h < min && insideRing(coords, start, end, this.ringX(i), y)) min = h;
      }
    }
    return min - this.error;
  }

  // gridX and gridY on the ring too: column and row -1 and cells + 1, a cell out
  private ringX(i: number): number {
    return i < 0 ? this.x0 - this.dx : i > this.cells ? this.x1 + this.dx : this.gridX(i);
  }

  private ringY(j: number): number {
    return j < 0 ? this.y0 - this.dy : j > this.cells ? this.y1 + this.dy : this.gridY(j);
  }

  /**
   * The ground mesh of the tile: a vertex per grid point in the mesh (GRID_VERTEX_FLOATS, with its normal), its leaves
   * as triangles (counter-clockwise in map space). skirt > 0: a strip hangs down from each edge by that much (world
   * units): the neighbours have the same edge (see simplify), but where one has a vertex on it the other hasn't (a
   * T-junction) the rasterizer can leave pixels open between them, which the strip fills.
   */
  public buildMesh(skirt = 0): { vertices: Float32Array; indices: Uint32Array } {
    const n = this.cells, side = n + 1, f = this.flags;
    const index = new Int32Array(side * side).fill(-1);
    let count = 0;
    for (let k = 0; k < side * side; k++) if (f[k] !== VERTEX_OUT) index[k] = count++;
    // the skirt: a vertex under each vertex of the edges
    let edgeCount = 0;
    if (skirt > 0) {
      for (const [first, step] of [[0, 1], [n * side, 1], [0, side], [n, side]]) {
        for (let a = 0; a <= n; a++) if (f[first + a * step] !== VERTEX_OUT) edgeCount++;
      }
    }
    const vertices = new Float32Array((count + edgeCount) * GRID_VERTEX_FLOATS);
    const mh = this.meshHeights, mn = this.meshNormals;
    for (let k = 0; k < side * side; k++) {
      if (index[k] < 0) continue;
      const o = index[k] * GRID_VERTEX_FLOATS;
      vertices[o] = this.gridX(k % side);
      vertices[o + 1] = mh[k];
      vertices[o + 2] = -this.gridY((k / side) | 0);
      vertices[o + 3] = encodeTerrainNormal(mn[k * 3], mn[k * 3 + 2]);
    }
    let indices = new Uint32Array(2048);
    let o = 0;
    const push = (a: number, b: number, c: number): void => {
      if (o + 3 > indices.length) {
        const grown = new Uint32Array(indices.length * 2);
        grown.set(indices);
        indices = grown;
      }
      indices[o++] = a; indices[o++] = b; indices[o++] = c;
    };
    // the leaves are clockwise (the 2 roots are, and a child turns as its parent): a, c, b
    const walk = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number): void => {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (Math.abs(ax - cx) + Math.abs(ay - cy) > 1 && f[my * side + mx] !== VERTEX_OUT) {
        walk(cx, cy, ax, ay, mx, my);
        walk(bx, by, cx, cy, mx, my);
      } else {
        push(index[ay * side + ax], index[cy * side + cx], index[by * side + bx]);
      }
    };
    walk(0, 0, n, n, n, 0);
    walk(n, n, 0, 0, 0, n);
    if (skirt > 0) {
      // the 4 edges as (first grid point, step). The ground draws without culling
      let v = count;
      for (const [first, step] of [[0, 1], [n * side, 1], [0, side], [n, side]]) {
        let prevTop = -1, prevBottom = -1;
        for (let a = 0; a <= n; a++) {
          const k = first + a * step;
          if (f[k] === VERTEX_OUT) continue;
          // the corners are on 2 edges: a vertex under them for each
          const top = index[k], bottom = v++;
          const src = top * GRID_VERTEX_FLOATS, dst = bottom * GRID_VERTEX_FLOATS;
          vertices[dst] = vertices[src];
          vertices[dst + 1] = vertices[src + 1] - skirt;
          vertices[dst + 2] = vertices[src + 2];
          vertices[dst + 3] = vertices[src + 3];
          if (prevTop >= 0) {
            push(prevTop, prevBottom, bottom);
            push(prevTop, bottom, top);
          }
          prevTop = top; prevBottom = bottom;
        }
      }
    }
    return { vertices, indices: indices.slice(0, o) };
  }

  /**
   * Drapes flat triangles (coords: x, north per point; tris: 3 point indices each) on the ground, lift (world units)
   * over it, appended to out (engine space). A triangle in 1 leaf of the mesh stays whole on the vertices of its points
   * (shared with the triangles around it); else it is split along the lines the leaves split along, down to the leaves,
   * so every piece lies on 1 triangle of the ground. The pieces keep the winding of their triangle and share their
   * vertices where the cuts give the same points. normals: the vertices get the smooth normal of the ground, else
   * NO_NORMAL (up: the water, which is flat however the ground under it slopes).
   */
  public drapeTriangles(coords: ArrayLike<number>, tris: ArrayLike<number>, lift: number, normals: boolean, out: GridMesh): void {
    const scratch = drapeScratch ??= new DrapeScratch();
    scratch.cut.clear();
    const drape: Drape = { out, lift, normals, points: scratch.pointsFor(coords.length / 2), cut: scratch.cut, scratch, leaf: scratch.leaf, source: scratch.source };
    const triangle = scratch.pieceAt(0), n = this.cells;
    drape.sourceCoords = coords;
    for (let t = 0; t + 2 < tris.length; t += 3) {
      const ia = tris[t], ib = tris[t + 1], ic = tris[t + 2];
      const ax = coords[ia * 2], ay = coords[ia * 2 + 1], bx = coords[ib * 2], by = coords[ib * 2 + 1];
      const cx = coords[ic * 2], cy = coords[ic * 2 + 1];
      if ((bx - ax) * (cy - ay) - (cx - ax) * (by - ay) === 0) continue;
      triangle[0] = ax; triangle[1] = ay; triangle[2] = bx; triangle[3] = by; triangle[4] = cx; triangle[5] = cy;
      drape.source[0] = ia; drape.source[1] = ib; drape.source[2] = ic;
      // the 2 roots: the south east one (0, 0), (n, n), (n, 0) on the side of (n, 0) of the diagonal
      this.splitPlane(0, 0, n, n, n, 0);
      const half = scratch.pieceAt(1);
      let m = clipHalf(triangle, 3, half);
      if (m === CLIP_ALL || m === CLIP_NONE) {
        if (m === CLIP_ALL) this.drapeConvex(drape, triangle, 3, true, 0, 0, n, n, n, 0, 2);
        else this.drapeConvex(drape, triangle, 3, true, n, n, 0, 0, 0, n, 2);
        continue;
      }
      this.drapeConvex(drape, half, m, false, 0, 0, n, n, n, 0, 2);
      this.splitPlane(0, 0, n, n, 0, n);
      m = clipHalf(triangle, 3, half);
      if (m === CLIP_ALL) this.drapeConvex(drape, triangle, 3, true, n, n, 0, 0, 0, n, 2);
      else if (m > 0) this.drapeConvex(drape, half, m, false, n, n, 0, 0, 0, n, 2);
    }
  }

  /**
   * A convex piece (n points in poly, x, y each) in the node (a, b, c) of the mesh (grid coordinates): emitted in a leaf,
   * else split along the line from c to the middle of a and b into the children (c, a, m) and (b, c, m). whole: poly is
   * the source triangle (drape.source), emitted on the vertices of its points. Its halves are cut into pieceAt(depth)
   * one after the other (the first is done when the second is cut), so no piece is allocated: as arrays of their own
   * the pieces were a fifth of the time of a tile.
   */
  private drapeConvex(
    drape: Drape, poly: Float64Array, n: number, whole: boolean,
    ax: number, ay: number, bx: number, by: number, cx: number, cy: number, depth: number,
  ): void {
    if (n < 3) return;
    const side = this.cells + 1, mx = (ax + bx) >> 1, my = (ay + by) >> 1;
    if (Math.abs(ax - cx) + Math.abs(ay - cy) <= 1 || this.flags[my * side + mx] === VERTEX_OUT) {
      this.setLeaf(drape, ax, ay, bx, by, cx, cy);
      if (whole) {
        // in this order: the vertices are made on first use
        const s = drape.source, coords = drape.sourceCoords!;
        const va = this.pointVertex(drape, coords, s[0]), vb = this.pointVertex(drape, coords, s[1]);
        drape.out.pushTriangle(va, vb, this.pointVertex(drape, coords, s[2]));
      } else {
        this.emitPolygon(drape, poly, n);
      }
      return;
    }
    const half = drape.scratch.pieceAt(depth);
    this.splitPlane(cx, cy, mx, my, ax, ay);
    let m = clipHalf(poly, n, half);
    if (m === CLIP_ALL) return this.drapeConvex(drape, poly, n, whole, cx, cy, ax, ay, mx, my, depth + 1);
    if (m === CLIP_NONE) return this.drapeConvex(drape, poly, n, whole, bx, by, cx, cy, mx, my, depth + 1);
    this.drapeConvex(drape, half, m, false, cx, cy, ax, ay, mx, my, depth + 1);
    // set again: the pieces of the first half cut too. The negated function: the same new points (clipHalf)
    this.splitPlane(cx, cy, mx, my, bx, by);
    m = clipHalf(poly, n, half);
    if (m === CLIP_ALL) this.drapeConvex(drape, poly, n, whole, bx, by, cx, cy, mx, my, depth + 1);
    else if (m > 0) this.drapeConvex(drape, half, m, false, bx, by, cx, cy, mx, my, depth + 1);
  }

  /**
   * clipPlane: the line through the grid points p and q (map coordinates), positive on the side of the grid point s.
   * The same numbers but the sign for the other side, so both halves get the same new points (clipHalf). On a grid line
   * (vertical or horizontal) a or b is 0 and the other +-1: the new points are on it exactly.
   */
  private splitPlane(px: number, py: number, qx: number, qy: number, sx: number, sy: number): void {
    let a: number, b: number, c: number;
    if (px === qx) {
      a = 1; b = 0; c = -this.gridX(px);
    } else if (py === qy) {
      a = 0; b = 1; c = -this.gridY(py);
    } else {
      const x0 = this.gridX(px), y0 = this.gridY(py);
      a = y0 - this.gridY(qy); b = this.gridX(qx) - x0; c = -(a * x0 + b * y0);
    }
    if (a * this.gridX(sx) + b * this.gridY(sy) + c < 0) { a = -a; b = -b; c = -c; }
    clipPlane[0] = a; clipPlane[1] = b; clipPlane[2] = c;
  }

  /** The leaf (a, b, c) (grid coordinates) the vertices pushVertex makes are on: its corners and their weights. */
  private setLeaf(drape: Drape, ax: number, ay: number, bx: number, by: number, cx: number, cy: number): void {
    const side = this.cells + 1, l = drape.leaf;
    const e1x = bx - ax, e1y = by - ay, e2x = cx - ax, e2y = cy - ay;
    l[0] = ay * side + ax; l[1] = by * side + bx; l[2] = cy * side + cx;
    l[3] = ax; l[4] = ay; l[5] = e1x; l[6] = e1y; l[7] = e2x; l[8] = e2y; l[9] = 1 / (e1x * e2y - e2x * e1y);
  }

  /**
   * Drapes flat polygons on the ground, as drapeTriangles its triangles, but cut before they are triangulated: a
   * polygon is split along the lines the leaves of the mesh split along, down to the leaves, and only then is each piece
   * triangulated (earcut). Triangulated first, a polygon became long thin triangles across many leaves, which the cuts
   * then split into thinner ones. coords: x, north per point; polygon p has rings polyStart[p] to polyStart[p + 1] (its
   * outer ring first, then its holes), ring r the points ringStart[r] to ringStart[r + 1]. The pieces of a polygon share
   * their vertices where the cuts give the same points.
   */
  public drapePolygons(
    coords: ArrayLike<number>, ringStart: ArrayLike<number>, polyStart: ArrayLike<number>, polyCount: number,
    lift: number, normals: boolean, out: GridMesh,
  ): void {
    const scratch = drapeScratch ??= new DrapeScratch();
    scratch.cut.clear();
    const drape: Drape = { out, lift, normals, points: scratch.pointsFor(0), cut: scratch.cut, scratch, leaf: scratch.leaf, source: scratch.source };
    const piece = scratch.ringPieceAt(0), half = scratch.ringPieceAt(1), n = this.cells;
    for (let p = 0; p < polyCount; p++) {
      const r0 = polyStart[p], r1 = polyStart[p + 1];
      if (r1 <= r0 || ringStart[r0 + 1] - ringStart[r0] < 3) continue;
      piece.clear();
      for (let r = r0; r < r1; r++) {
        const s = ringStart[r], e = ringStart[r + 1];
        if (e - s < 3) continue;
        // the outer ring counter-clockwise (x east, y north), the holes clockwise: see splitPolygon
        let area = 0;
        for (let i = s, j = e - 1; i < e; j = i++) area += coords[j * 2] * coords[i * 2 + 1] - coords[i * 2] * coords[j * 2 + 1];
        const reverse = r === r0 ? area < 0 : area > 0;
        piece.reserve(piece.points + e - s);
        const d = piece.coords;
        let o = piece.points * 2;
        for (let i = 0; i < e - s; i++) {
          const k = reverse ? e - 1 - i : s + i;
          d[o++] = coords[k * 2];
          d[o++] = coords[k * 2 + 1];
        }
        piece.points += e - s;
        piece.endRing();
      }
      piece.endPolygon();
      // the 2 roots, see drapeTriangles
      this.splitPlane(0, 0, n, n, n, 0);
      let m = splitPolygon(piece, 0, half);
      if (m === CLIP_ALL || m === CLIP_NONE) {
        if (m === CLIP_ALL) this.drapeRings(drape, piece, 0, 0, 0, n, n, n, 0, 2);
        else this.drapeRings(drape, piece, 0, n, n, 0, 0, 0, n, 2);
        continue;
      }
      for (let q = 0; q < m; q++) this.drapeRings(drape, half, q, 0, 0, n, n, n, 0, 2);
      this.splitPlane(0, 0, n, n, 0, n);
      m = splitPolygon(piece, 0, half);
      if (m === CLIP_ALL) this.drapeRings(drape, piece, 0, n, n, 0, 0, 0, n, 2);
      else for (let q = 0; q < m; q++) this.drapeRings(drape, half, q, n, n, 0, 0, 0, n, 2);
    }
  }

  /**
   * drapeConvex for polygon poly of piece (see RingPiece): emitted (triangulated) in a leaf, else split into the
   * children (splitPolygon: a half can be several polygons) into ringPieceAt(depth).
   */
  private drapeRings(
    drape: Drape, piece: RingPiece, poly: number,
    ax: number, ay: number, bx: number, by: number, cx: number, cy: number, depth: number,
  ): void {
    const side = this.cells + 1, mx = (ax + bx) >> 1, my = (ay + by) >> 1;
    if (Math.abs(ax - cx) + Math.abs(ay - cy) <= 1 || this.flags[my * side + mx] === VERTEX_OUT) {
      this.setLeaf(drape, ax, ay, bx, by, cx, cy);
      this.emitRings(drape, piece, poly);
      return;
    }
    const half = drape.scratch.ringPieceAt(depth);
    this.splitPlane(cx, cy, mx, my, ax, ay);
    let m = splitPolygon(piece, poly, half);
    if (m === CLIP_ALL) return this.drapeRings(drape, piece, poly, cx, cy, ax, ay, mx, my, depth + 1);
    if (m === CLIP_NONE) return this.drapeRings(drape, piece, poly, bx, by, cx, cy, mx, my, depth + 1);
    for (let q = 0; q < m; q++) this.drapeRings(drape, half, q, cx, cy, ax, ay, mx, my, depth + 1);
    this.splitPlane(cx, cy, mx, my, bx, by);
    m = splitPolygon(piece, poly, half);
    if (m === CLIP_ALL) this.drapeRings(drape, piece, poly, bx, by, cx, cy, mx, my, depth + 1);
    else for (let q = 0; q < m; q++) this.drapeRings(drape, half, q, bx, by, cx, cy, mx, my, depth + 1);
  }

  /**
   * Polygon poly of piece triangulated (earcut, its rings after the first its holes), its points lifted to the ground
   * plus lift. Triangles without area are dropped (points on a cut line in a row).
   */
  private emitRings(drape: Drape, piece: RingPiece, poly: number): void {
    const r0 = piece.firstRing(poly), r1 = piece.polyEnd[poly];
    const p0 = piece.firstPoint(r0), p1 = piece.ringEnd[r1 - 1];
    const scratch = drape.scratch, holes = scratch.holes;
    holes.length = 0;
    for (let r = r0 + 1; r < r1; r++) holes.push(piece.firstPoint(r) - p0);
    const tris = scratch.triangles;
    triangulate(piece.coords.subarray(p0 * 2, p1 * 2), (p1 - p0) * 2, holes, tris);
    if (tris.length === 0) return;
    const index = scratch.indexFor(p1 - p0);
    const c = piece.coords, t3 = tris.data, cut = drape.cut, out = drape.out;
    for (let t = 0; t < tris.length; t += 3) {
      const ia = t3[t], ib = t3[t + 1], ic = t3[t + 2];
      const a = (p0 + ia) * 2, b = (p0 + ib) * 2, cc = (p0 + ic) * 2;
      if (Math.abs((c[b] - c[a]) * (c[cc + 1] - c[a + 1]) - (c[cc] - c[a]) * (c[b + 1] - c[a + 1])) < 2e-18) continue;
      for (let k = 0; k < 3; k++) {
        const q = t3[t + k];
        if (index[q] >= 0) continue;
        let v = cut.get(c, p0 + q);
        if (v < 0) {
          v = this.pushVertex(drape, c, p0 + q);
          cut.set(c, p0 + q, v);
        }
        index[q] = v;
      }
      out.pushTriangle(index[ia], index[ib], index[ic]);
    }
  }

  /** The vertex of source point k of coords, made on first use. */
  private pointVertex(drape: Drape, coords: ArrayLike<number>, k: number): number {
    if (drape.points[k] < 0) drape.points[k] = this.pushVertex(drape, coords, k);
    return drape.points[k];
  }

  /**
   * A vertex of out on the ground at point k of coords (x, north per point) plus the lift, with the normal there: on
   * the leaf of setLeaf, interpolated between its corners (as the rasterizer interpolates the ground mesh). Returns its
   * index. The point is read here and nothing is passed on, see GridMesh.allocVertex. This runs per vertex of every
   * ground layer.
   */
  private pushVertex(drape: Drape, coords: ArrayLike<number>, k: number): number {
    const x = coords[k * 2], y = coords[k * 2 + 1];
    const l = drape.leaf;
    const du = (x - this.x0) / this.dx - l[3], dv = (y - this.y0) / this.dy - l[4];
    const wb = (du * l[8] - l[7] * dv) * l[9], wc = (l[5] * dv - du * l[6]) * l[9], wa = 1 - wb - wc;
    const ka = l[0], kb = l[1], kc = l[2], h = this.meshHeights;
    const height = h[ka] * wa + h[kb] * wb + h[kc] * wc;
    let normal = NO_NORMAL;
    if (drape.normals) {
      const m = this.meshNormals;
      const nx = m[ka * 3] * wa + m[kb * 3] * wb + m[kc * 3] * wc;
      const ny = m[ka * 3 + 1] * wa + m[kb * 3 + 1] * wb + m[kc * 3 + 1] * wc;
      const nz = m[ka * 3 + 2] * wa + m[kb * 3 + 2] * wb + m[kc * 3 + 2] * wc;
      const len = hypot3(nx, ny, nz) || 1;
      // see encodeTerrainNormal
      const qx = Math.round((Math.min(Math.max(nx / len, -1), 1) * .5 + .5) * NORMAL_STEPS);
      const qz = Math.round((Math.min(Math.max(nz / len, -1), 1) * .5 + .5) * NORMAL_STEPS);
      normal = qx * 2048 + qz;
    }
    const out = drape.out;
    const o = out.allocVertex();
    const d = out.vertexData;
    d[o] = x;
    d[o + 1] = height + drape.lift;
    d[o + 2] = -y;
    d[o + 3] = normal;
    return o / GRID_VERTEX_FLOATS;
  }

  /** A convex piece (n points) as a fan, its points lifted to the ground plus lift. Slivers without area are dropped. */
  private emitPolygon(drape: Drape, poly: Float64Array, n: number): void {
    if (n < 3) return;
    let area = 0;
    for (let k = 0; k < n; k++) {
      const q = k + 1 === n ? 0 : k + 1;
      area += poly[k * 2] * poly[q * 2 + 1] - poly[q * 2] * poly[k * 2 + 1];
    }
    if (Math.abs(area) < 1e-18) return;
    const { out, cut } = drape;
    const index = drape.scratch.fan;
    for (let k = 0; k < n; k++) {
      let v = cut.get(poly, k);
      if (v < 0) {
        v = this.pushVertex(drape, poly, k);
        cut.set(poly, k, v);
      }
      index[k] = v;
    }
    for (let k = 1; k + 1 < n; k++) out.pushTriangle(index[0], index[k], index[k + 1]);
  }
}

// cellDiagonals: per n
const diagonalsByCells = new Map<number, Uint8Array>();

/**
 * Per cell of a grid of n cells (row j after row, i from the west) the diagonal the finest triangles of the RTIN split
 * it along: 0 from its south west corner to its north east one, 1 from its south east corner to its north west one. The
 * same for every mesh of the grid: their leaves only take away splits.
 */
function cellDiagonals(n: number): Uint8Array {
  let diagonals = diagonalsByCells.get(n);
  if (diagonals) return diagonals;
  const d = diagonals = new Uint8Array(n * n);
  // the finest triangles: their long side is the diagonal of their cell
  const walk = (ax: number, ay: number, bx: number, by: number, cx: number, cy: number): void => {
    if (Math.abs(ax - cx) + Math.abs(ay - cy) > 1) {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      walk(cx, cy, ax, ay, mx, my);
      walk(bx, by, cx, cy, mx, my);
      return;
    }
    d[Math.min(ay, by) * n + Math.min(ax, bx)] = (bx - ax) * (by - ay) > 0 ? 0 : 1;
  };
  walk(0, 0, n, n, n, 0);
  walk(n, n, 0, 0, 0, n);
  diagonalsByCells.set(n, diagonals);
  return diagonals;
}

/**
 * The nodes of the RTIN of a grid of n cells (a power of 2) that can split, from the finest to the 2 roots (Martini's
 * order: by their ids, a level after the other): f(a, b, c (grid coordinates: the long side from a to b, c the right
 * angle), parent: whether its children can split too).
 */
function forEachNode(n: number, f: (ax: number, ay: number, bx: number, by: number, cx: number, cy: number, parent: boolean) => void): void {
  const numSmallest = n * n, numTriangles = numSmallest * 2 - 2, lastLevel = numTriangles - numSmallest;
  for (let i = numTriangles - 1; i >= 0; i--) {
    let id = i + 2, ax = 0, ay = 0, bx = 0, by = 0, cx = 0, cy = 0;
    if (id & 1) { bx = by = cx = n; } else { ax = ay = cy = n; }
    while ((id >>= 1) > 1) {
      const mx = (ax + bx) >> 1, my = (ay + by) >> 1;
      if (id & 1) { bx = ax; by = ay; ax = cx; ay = cy; } else { ax = bx; ay = by; bx = cx; by = cy; }
      cx = mx; cy = my;
    }
    f(ax, ay, bx, by, cx, cy, i < lastLevel);
  }
}

/**
 * Sutherland-Hodgman: the part of the polygon src (n points, x and y each) where a * x + b * y + c >= 0, into dst.
 * Returns its points. An outline that isn't convex gives a polygon with edges along the line that double back: its
 * corners are still those of the part (lowerUnderRoofs only reads the corners).
 */
function clipLine(src: Float64Array, n: number, dst: Float64Array, a: number, b: number, c: number): number {
  let m = 0;
  let px = src[(n - 1) * 2], py = src[(n - 1) * 2 + 1], pf = a * px + b * py + c;
  for (let i = 0; i < n; i++) {
    const x = src[i * 2], y = src[i * 2 + 1], f = a * x + b * y + c;
    if ((pf >= 0) !== (f >= 0)) {
      const w = pf / (pf - f);
      dst[m * 2] = px + (x - px) * w;
      dst[m * 2 + 1] = py + (y - py) * w;
      m++;
    }
    if (f >= 0) {
      dst[m * 2] = x;
      dst[m * 2 + 1] = y;
      m++;
    }
    px = x; py = y; pf = f;
  }
  return m;
}

/**
 * The part of a ring (the points start to end of ring: u, v in grid coordinates) in a half cell, see
 * TerrainGrid.lowerUnderRoofs: (ai, aj) its right angle, su and sv the directions of its legs. Into out as (s, t) along
 * the legs, work is scratch. Returns its points, 0 when the ring isn't in the half cell.
 */
function clipHalfCell(
  ring: Float64Array, start: number, end: number, ai: number, aj: number, su: number, sv: number, work: Float64Array, out: Float64Array,
): number {
  const count = end - start;
  for (let p = 0; p < count; p++) {
    work[p * 2] = su * (ring[(start + p) * 2] - ai);
    work[p * 2 + 1] = sv * (ring[(start + p) * 2 + 1] - aj);
  }
  let m = clipLine(work, count, out, 1, 0, 0);
  if (m >= 3) m = clipLine(out, m, work, 0, 1, 0);
  if (m >= 3) m = clipLine(work, m, out, -1, -1, 1);
  return m >= 3 ? m : 0;
}

/** Whether (x, y) is inside ring [s, e) of a flat xy array (even-odd). */
export function insideRing(c: ArrayLike<number>, s: number, e: number, x: number, y: number): boolean {
  let inside = false;
  for (let i = s, j = e - 1; i < e; j = i++) {
    const xi = c[i * 2], yi = c[i * 2 + 1], xj = c[j * 2], yj = c[j * 2 + 1];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/**
 * One drapeTriangles or drapePolygons call: the output, the lift and whether the vertices get normals, the vertices of
 * the source points (-1: none yet) and of the pieces by position, the leaf the vertices are made on (setLeaf) and the
 * source triangle being draped (its point indices in sourceCoords).
 */
type Drape = {
  out: GridMesh; lift: number; normals: boolean; points: Int32Array; cut: PointMap; scratch: DrapeScratch; leaf: Float64Array;
  source: Int32Array; sourceCoords?: ArrayLike<number>;
};

/**
 * What drapeTriangles works in, made on its first call and kept for all the tiles after (a TerrainGrid is made per
 * tile, on the main thread too, where nothing is draped): the vertices of the cuts by position, the pieces of the
 * halving (1 per depth of drapePolygon), the vertices of the piece that is emitted and the vertices of the source points.
 */
class DrapeScratch {
  public readonly cut = new PointMap();
  public readonly fan = new Int32Array(PIECE_POINTS_MAX);
  // emitRings: the holes of a piece and its triangles
  public readonly holes: number[] = [];
  public readonly triangles = new Triangles();
  // Drape.leaf and Drape.source
  public readonly leaf = new Float64Array(10);
  public readonly source = new Int32Array(3);
  private readonly pieces: Float64Array[] = [];
  private readonly ringPieces: RingPiece[] = [];
  private points = new Int32Array(8192);
  private index = new Int32Array(1024);

  /** The buffer of the pieces that drapeConvex cuts at depth (the triangle itself at 0): x, y per point. */
  public pieceAt(depth: number): Float64Array {
    return this.pieces[depth] ??= new Float64Array(PIECE_POINTS_MAX * 2);
  }

  /** The pieces that drapeRings cuts at depth (the polygon itself at 0). */
  public ringPieceAt(depth: number): RingPiece {
    return this.ringPieces[depth] ??= new RingPiece();
  }

  /** emitRings: the vertex of each point of a piece, an array of at least count, its first count -1. */
  public indexFor(count: number): Int32Array {
    if (this.index.length < count) this.index = new Int32Array(Math.max(count, this.index.length * 2));
    return this.index.fill(-1, 0, count);
  }

  /** An array of at least count, its first count -1. */
  public pointsFor(count: number): Int32Array {
    if (this.points.length < count) this.points = new Int32Array(Math.max(count, this.points.length * 2));
    return this.points.fill(-1, 0, count);
  }
}

let drapeScratch: DrapeScratch | null = null;

/**
 * A map from a point (x, y, exactly) to a number, for the vertices of the cuts: by a hash of the bits of the 2 floats,
 * in a table with open addressing (the next slot when one is taken), all in typed arrays that are kept between the
 * layers of a tile. A string key (x + ',' + y) made the floats strings, a Map from the hash to chains in number[] was a
 * sixth of the time of a tile: most of the time of the draping went to them.
 */
class PointMap {
  private static readonly bits = new Float64Array(2);
  private static readonly words = new Uint32Array(PointMap.bits.buffer);
  // per slot the entry in it, -1 for none: a power of 2 slots, at most half of them taken
  private slots = new Int32Array(1 << 13).fill(-1);
  // per entry its point (x, y) and its value
  private keys = new Float64Array(2 << 12);
  private values = new Int32Array(1 << 12);
  private count = 0;

  /** The hash of point k of points (x, y each). The point by its index: see GridMesh.allocVertex. */
  private static hash(points: Float64Array, k: number): number {
    // + 0: -0 is 0, as x === y has it
    PointMap.bits[0] = points[k * 2] + 0;
    PointMap.bits[1] = points[k * 2 + 1] + 0;
    const w = PointMap.words;
    let h = Math.imul(w[0] ^ Math.imul(w[1], 0x9e3779b1), 0x85ebca6b);
    h = Math.imul(h ^ w[2] ^ Math.imul(w[3], 0xc2b2ae35), 0x27d4eb2f);
    return (h ^ (h >>> 15)) >>> 0;
  }

  /** Empty again, the arrays stay. */
  public clear(): void {
    if (this.count > 0) this.slots.fill(-1);
    this.count = 0;
  }

  /** The value of point k of points (x, y each), -1 when it has none. */
  public get(points: Float64Array, k: number): number {
    const x = points[k * 2], y = points[k * 2 + 1];
    const slots = this.slots, mask = slots.length - 1, keys = this.keys;
    for (let s = PointMap.hash(points, k) & mask; ; s = (s + 1) & mask) {
      const e = slots[s];
      if (e < 0) return -1;
      if (keys[e * 2] === x && keys[e * 2 + 1] === y) return this.values[e];
    }
  }

  /** For a point (k of points) that has no value yet. */
  public set(points: Float64Array, k: number, value: number): void {
    if (this.count === this.values.length) this.grow();
    const e = this.count++;
    this.keys[e * 2] = points[k * 2];
    this.keys[e * 2 + 1] = points[k * 2 + 1];
    this.values[e] = value;
    this.insert(e);
  }

  private insert(e: number): void {
    const slots = this.slots, mask = slots.length - 1;
    let s = PointMap.hash(this.keys, e) & mask;
    while (slots[s] >= 0) s = (s + 1) & mask;
    slots[s] = e;
  }

  /** Twice the entries, in twice the slots. */
  private grow(): void {
    const size = this.values.length * 2;
    const keys = new Float64Array(size * 2), values = new Int32Array(size);
    keys.set(this.keys); values.set(this.values);
    this.keys = keys; this.values = values;
    this.slots = new Int32Array(size * 2).fill(-1);
    for (let e = 0; e < this.count; e++) this.insert(e);
  }
}

// The most points of a piece of drapeConvex: a triangle, and 1 more per cut. The cuts are the levels of the mesh: 2 per
// halving of the cells (16 for the 256 cells of an elevation tile, see terrainGridCells) and the diagonal of the roots
const PIECE_POINTS_MAX = 32;
// clipHalf, splitPolygon: all of the polygon is in the half, nothing was written
const CLIP_ALL = -1;
// clipHalf, splitPolygon: none of it is (all of it is in the other half), nothing was written
const CLIP_NONE = -2;
// The half plane clipHalf cuts by: a, b and c of a * x + b * y + c >= 0. Set before each call instead of passed: see
// GridMesh.allocVertex, as arguments they were 4.5 MB of garbage per tile
const clipPlane = new Float64Array(3);

/**
 * The part of the convex polygon poly (n points, x, y each) where a * x + b * y + c >= 0 (Sutherland-Hodgman, a, b and c
 * from clipPlane), into out: returns its number of points, CLIP_ALL when that is all of poly or CLIP_NONE when none of it
 * is (all of it is on the other side: out is not written then). A cut edge gets the same new vertex in the part of the
 * negated function: the factor t is the same (negating a float is exact), so the 2 sides
 * of a cut meet without a crack. A cut along a grid line (a or b 0, the other +-1) puts the new vertex on the line
 * exactly.
 */
function clipHalf(poly: Float64Array, n: number, out: Float64Array): number {
  const a = clipPlane[0], b = clipPlane[1], c = clipPlane[2];
  let inside = 0;
  for (let k = 0; k < n; k++) if (a * poly[k * 2] + b * poly[k * 2 + 1] + c >= 0) inside++;
  if (inside === n) return CLIP_ALL;
  if (inside === 0) return CLIP_NONE;
  let m = 0;
  for (let k = 0; k < n; k++) {
    const px = poly[k * 2], py = poly[k * 2 + 1];
    const q = k + 1 === n ? 0 : k + 1;
    const qx = poly[q * 2], qy = poly[q * 2 + 1];
    const fp = a * px + b * py + c, fq = a * qx + b * qy + c;
    if (fp >= 0) {
      out[m] = px; out[m + 1] = py;
      m += 2;
    }
    if ((fp >= 0) !== (fq >= 0)) {
      const t = fp / (fp - fq);
      out[m] = b === 0 ? -c / a : px + t * (qx - px);
      out[m + 1] = a === 0 ? -c / b : py + t * (qy - py);
      m += 2;
    }
  }
  return m / 2;
}

/**
 * Polygons, for drapePolygons: their rings one after the other, x, y per point in coords. Ring r has the points from
 * firstPoint(r) to ringEnd[r], polygon p the rings from firstRing(p) to polyEnd[p], its outer ring first (counter-
 * clockwise), then its holes (clockwise). Grows.
 */
class RingPiece {
  public coords = new Float64Array(512);
  public ringEnd = new Int32Array(16);
  public polyEnd = new Int32Array(4);
  public points = 0;
  public rings = 0;
  public polys = 0;

  public clear(): void {
    this.points = 0;
    this.rings = 0;
    this.polys = 0;
  }

  public firstPoint(ring: number): number {
    return ring > 0 ? this.ringEnd[ring - 1] : 0;
  }

  public firstRing(poly: number): number {
    return poly > 0 ? this.polyEnd[poly - 1] : 0;
  }

  /** Room for at least count points, keeping the ones there. */
  public reserve(count: number): void {
    if (count * 2 <= this.coords.length) return;
    const grown = new Float64Array(Math.max(count * 2, this.coords.length * 2));
    grown.set(this.coords.subarray(0, this.points * 2));
    this.coords = grown;
  }

  /** Ends a ring at the points there are. */
  public endRing(): void {
    if (this.rings === this.ringEnd.length) {
      const grown = new Int32Array(this.rings * 2);
      grown.set(this.ringEnd);
      this.ringEnd = grown;
    }
    this.ringEnd[this.rings++] = this.points;
  }

  /** Ends a polygon at the rings there are. */
  public endPolygon(): void {
    if (this.polys === this.polyEnd.length) {
      const grown = new Int32Array(this.polys * 2);
      grown.set(this.polyEnd);
      this.polyEnd = grown;
    }
    this.polyEnd[this.polys++] = this.rings;
  }

  /** Points start to end of coords (x, y each) as a ring of their own. */
  public copyRing(coords: Float64Array, start: number, end: number): void {
    this.reserve(this.points + end - start);
    const d = this.coords;
    let o = this.points * 2;
    for (let k = start * 2; k < end * 2; k++) d[o++] = coords[k];
    this.points += end - start;
    this.endRing();
  }

  /** A point at the end of the ring being written, unless it is the point before it. */
  public pushPoint(x: number, y: number, ringStart: number): void {
    const o = this.points * 2;
    if (this.points > ringStart && this.coords[o - 2] === x && this.coords[o - 1] === y) return;
    if (o + 2 > this.coords.length) this.reserve(this.points + 1);
    this.coords[o] = x;
    this.coords[o + 1] = y;
    this.points++;
  }
}

// crossingAt: the point
let cutX = 0, cutY = 0;

/**
 * The point where the edge from point p to point q of coords crosses the line of clipPlane, into cutX, cutY. fp and
 * fq: a * x + b * y + c at p and q, one < 0, the other >= 0. The same point on both sides of a cut (the same edge, the
 * function negated): t is the same, a point on the line is itself, and on a grid line the coordinate across it is the
 * line's exactly.
 */
function crossingAt(s: Float64Array, p: number, q: number, fp: number, fq: number): void {
  const a = clipPlane[0], b = clipPlane[1], c = clipPlane[2];
  if (fp === 0) { cutX = s[p * 2]; cutY = s[p * 2 + 1]; return; }
  if (fq === 0) { cutX = s[q * 2]; cutY = s[q * 2 + 1]; return; }
  const px = s[p * 2], py = s[p * 2 + 1];
  const t = fp / (fp - fq);
  cutX = b === 0 ? -c / a : px + t * (s[q * 2] - px);
  cutY = a === 0 ? -c / b : py + t * (s[q * 2 + 1] - py);
}

/**
 * What splitPolygon works in, kept: a * x + b * y + c per point of the polygon; per crossing of a ring with the line its
 * point, its position along the line, whether the ring enters the half there and its chain, and the crossings in their
 * order along the line; per chain (a run of a ring in the half, from where it enters to where it leaves) the chain
 * after it along the line and whether it is in an outer ring yet; the outer rings of several chains; the rings that stay
 * whole and the outer ring each is in. In typed arrays sized for the polygon (it has at most a crossing per point): number[] that were emptied by
 * setting their length were most of the time of splitPolygon.
 */
class SplitScratch {
  public f = new Float64Array(0);
  public crossX = new Float64Array(0);
  public crossY = new Float64Array(0);
  public crossS = new Float64Array(0);
  public crossEnter = new Uint8Array(0);
  public crossChain = new Int32Array(0);
  public order = new Int32Array(0);
  public chainNext = new Int32Array(0);
  public visited = new Uint8Array(0);
  public whole = new Int32Array(0);
  public owner = new Int32Array(0);
  public readonly outers = new RingPiece();

  /** Room for a polygon of points points and rings rings. */
  public reserve(points: number, rings: number): void {
    if (this.f.length < points) {
      const n = Math.max(points, this.f.length * 2, 256);
      this.f = new Float64Array(n);
      this.crossX = new Float64Array(n);
      this.crossY = new Float64Array(n);
      this.crossS = new Float64Array(n);
      this.crossEnter = new Uint8Array(n);
      this.crossChain = new Int32Array(n);
      this.order = new Int32Array(n);
      this.chainNext = new Int32Array(n);
      this.visited = new Uint8Array(n);
    }
    if (this.whole.length < rings) {
      const n = Math.max(rings, this.whole.length * 2, 16);
      this.whole = new Int32Array(n);
      this.owner = new Int32Array(n);
    }
  }
}

const split = new SplitScratch();

/**
 * The part of polygon poly of src where a * x + b * y + c >= 0 (clipPlane), into dst as polygons of their own: returns
 * how many, CLIP_ALL when it is all of poly or CLIP_NONE when none of it is (dst is not written then). Not Sutherland-Hodgman: a concave polygon the
 * line crosses more than twice falls apart into several polygons, and a hole the line crosses becomes part of the outer
 * ring, so each polygon is simple (earcut made overlapping triangles of the edges there and back along the line that
 * Sutherland-Hodgman leaves). The runs of the rings in the half (chains) are joined along the line: with the outer ring
 * counter-clockwise and the holes clockwise, the half is on the left going along the line in the direction (b, -a), and
 * where a chain leaves the half the next crossing in that direction is where the chain after it enters. Where that
 * doesn't hold (a ring that crosses itself) the half is clipRingsBridged's. The points on the line are in both halves,
 * the new points are the same on both sides (crossingAt).
 */
function splitPolygon(src: RingPiece, poly: number, dst: RingPiece): number {
  const a = clipPlane[0], b = clipPlane[1], c = clipPlane[2];
  const r0 = src.firstRing(poly), r1 = src.polyEnd[poly];
  const p0 = src.firstPoint(r0), p1 = src.ringEnd[r1 - 1];
  const s = src.coords, sp = split;
  sp.reserve(p1 - p0, r1 - r0);
  const f = sp.f;
  let inside = 0;
  for (let k = p0; k < p1; k++) {
    const v = f[k - p0] = a * s[k * 2] + b * s[k * 2 + 1] + c;
    if (v >= 0) inside++;
  }
  if (inside === p1 - p0) return CLIP_ALL;
  if (inside === 0) return CLIP_NONE;
  dst.clear();

  // the chains as rings of dst: 1 chain (the line crosses the polygon twice, mostly) is its outer ring as it is
  const chains = dst;
  const crossX = sp.crossX, crossY = sp.crossY, crossS = sp.crossS, crossEnter = sp.crossEnter, crossChain = sp.crossChain;
  let count = 0, wholeCount = 0;
  for (let r = r0; r < r1; r++) {
    const start = src.firstPoint(r), end = src.ringEnd[r];
    // an edge where the ring enters the half: the chains start there
    let k0 = -1, anyIn = false;
    for (let k = start; k < end; k++) {
      if (f[k - p0] >= 0) anyIn = true;
      else if (f[(k + 1 === end ? start : k + 1) - p0] >= 0) { k0 = k; break; }
    }
    if (k0 < 0) {
      // all of the ring on one side. The outer ring can't be all in (then the holes would be too) nor all out
      if (r === r0) return clipRingsBridged(src, poly, dst);
      if (anyIn) sp.whole[wholeCount++] = r;
      continue;
    }
    // around the ring from that edge
    let k = k0;
    do {
      const q = k + 1 === end ? start : k + 1;
      const fk = f[k - p0], fq = f[q - p0];
      if (fk >= 0) chains.pushPoint(s[k * 2], s[k * 2 + 1], chains.firstPoint(chains.rings));
      const enters = fk < 0 && fq >= 0;
      if (enters || (fk >= 0 && fq < 0)) {
        crossingAt(s, k, q, fk, fq);
        chains.pushPoint(cutX, cutY, chains.firstPoint(chains.rings));
        crossX[count] = cutX;
        crossY[count] = cutY;
        crossS[count] = b * cutX - a * cutY;
        crossEnter[count] = enters ? 1 : 0;
        crossChain[count] = chains.rings;
        count++;
        // leaves: the chain ends
        if (!enters) chains.endRing();
      }
      k = q;
    } while (k !== k0);
  }

  // the crossings along the line, in the direction (b, -a). Where 2 are at the same point (a ring that touches the line
  // from outside) the one that leaves goes first: the chain of 1 point between them joins itself and is dropped
  const order = sp.order;
  for (let i = 0; i < count; i++) {
    let j = i;
    while (j > 0) {
      const o = order[j - 1], ds = crossS[o] - crossS[i];
      if (ds < 0 || (ds === 0 && (crossEnter[o] === 0 || crossEnter[i] === 1))) break;
      order[j] = o;
      j--;
    }
    order[j] = i;
  }
  const chainCount = chains.rings, chainNext = sp.chainNext;
  for (let i = 0; i < count; i++) {
    const o = order[i];
    if (crossEnter[o]) continue;
    if (i + 1 === count || !crossEnter[order[i + 1]]) return clipRingsBridged(src, poly, dst);
    chainNext[crossChain[o]] = crossChain[order[i + 1]];
  }

  // 1 chain: its points the outer ring, the last the first again when the polygon touches the line there
  if (chainCount === 1) {
    const d = dst.coords, n = dst.points;
    if (n > 1 && d[0] === d[n * 2 - 2] && d[1] === d[n * 2 - 1]) dst.points = dst.ringEnd[0] = n - 1;
    if (dst.points < 3) return 0;
    for (let w = 0; w < wholeCount; w++) dst.copyRing(s, src.firstPoint(sp.whole[w]), src.ringEnd[sp.whole[w]]);
    dst.endPolygon();
    return 1;
  }

  // several: joined into outer rings
  const outers = sp.outers, visited = sp.visited, cs = chains.coords;
  outers.clear();
  for (let ch = 0; ch < chainCount; ch++) visited[ch] = 0;
  for (let first = 0; first < chainCount; first++) {
    if (visited[first]) continue;
    const ringStart = outers.points;
    let ch = first;
    do {
      if (visited[ch]) return clipRingsBridged(src, poly, dst);
      visited[ch] = 1;
      for (let k = chains.firstPoint(ch); k < chains.ringEnd[ch]; k++) outers.pushPoint(cs[k * 2], cs[k * 2 + 1], ringStart);
      ch = chainNext[ch];
    } while (ch !== first);
    // the last point the first again
    const oc = outers.coords, n = outers.points;
    if (n - ringStart > 1 && oc[ringStart * 2] === oc[n * 2 - 2] && oc[ringStart * 2 + 1] === oc[n * 2 - 1]) outers.points--;
    if (outers.points - ringStart >= 3) outers.endRing();
    else outers.points = ringStart;
  }

  // each outer ring a polygon, with the whole holes in it: a hole in no outer ring (rounding) goes with the first
  const owner = sp.owner;
  for (let w = 0; w < wholeCount; w++) {
    owner[w] = 0;
    if (outers.rings < 2) continue;
    const hs = src.firstPoint(sp.whole[w]);
    for (let o = 0; o < outers.rings; o++) {
      if (insideRing(outers.coords, outers.firstPoint(o), outers.ringEnd[o], s[hs * 2], s[hs * 2 + 1])) { owner[w] = o; break; }
    }
  }
  dst.clear();
  for (let o = 0; o < outers.rings; o++) {
    dst.copyRing(outers.coords, outers.firstPoint(o), outers.ringEnd[o]);
    for (let w = 0; w < wholeCount; w++) {
      if (owner[w] === o) dst.copyRing(s, src.firstPoint(sp.whole[w]), src.ringEnd[sp.whole[w]]);
    }
    dst.endPolygon();
  }
  return dst.polys;
}

/**
 * splitPolygon by Sutherland-Hodgman, for the polygons it can't split (a ring that crosses itself): each ring clipped on
 * its own into 1 polygon of dst, a ring left with under 3 points goes, and with the outer ring all of it. Returns 1 or 0.
 * A concave ring the line crosses more than twice stays 1 ring, its parts joined by edges there and back along the line.
 */
function clipRingsBridged(src: RingPiece, poly: number, dst: RingPiece): number {
  const a = clipPlane[0], b = clipPlane[1], c = clipPlane[2];
  const s = src.coords;
  dst.clear();
  for (let r = src.firstRing(poly); r < src.polyEnd[poly]; r++) {
    const start = src.firstPoint(r), end = src.ringEnd[r];
    const ringStart = dst.points;
    for (let k = start; k < end; k++) {
      const q = k + 1 === end ? start : k + 1;
      const fp = a * s[k * 2] + b * s[k * 2 + 1] + c, fq = a * s[q * 2] + b * s[q * 2 + 1] + c;
      if (fp >= 0) dst.pushPoint(s[k * 2], s[k * 2 + 1], ringStart);
      if ((fp >= 0) !== (fq >= 0)) {
        crossingAt(s, k, q, fp, fq);
        dst.pushPoint(cutX, cutY, ringStart);
      }
    }
    if (dst.points - ringStart >= 3) {
      dst.endRing();
    } else {
      dst.points = ringStart;
      if (dst.rings === 0) return 0;
    }
  }
  dst.endPolygon();
  return 1;
}
