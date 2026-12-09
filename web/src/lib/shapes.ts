/**
 * 3D target point-cloud loaders: built-in Bunny, Teapot, 3D Starfish, Torus,
 * plus zero-dependency .glb / .obj / .ply file parsers.
 */

export const TARGET_PTS = 256;

export interface TargetShape3D {
  readonly label: string;
  readonly pts: Float32Array; // TARGET_PTS * 3, normalized inside [-0.85, 0.85]^3
}

function normalizePoints(raw: Float32Array): Float32Array {
  const n = Math.floor(raw.length / 3);
  const out = new Float32Array(n * 3);
  let cx = 0;
  let cy = 0;
  let cz = 0;
  for (let i = 0; i < n; i++) {
    cx += raw[i * 3];
    cy += raw[i * 3 + 1];
    cz += raw[i * 3 + 2];
  }
  cx /= Math.max(1, n);
  cy /= Math.max(1, n);
  cz /= Math.max(1, n);

  let maxR = 1e-6;
  for (let i = 0; i < n; i++) {
    const x = raw[i * 3] - cx;
    const y = raw[i * 3 + 1] - cy;
    const z = raw[i * 3 + 2] - cz;
    const r = Math.hypot(x, y, z);
    if (r > maxR) maxR = r;
    out[i * 3] = x;
    out[i * 3 + 1] = y;
    out[i * 3 + 2] = z;
  }
  const scale = 0.85 / maxR;
  for (let i = 0; i < out.length; i++) out[i] *= scale;
  return out;
}

function farthestPointSample(pts: Float32Array, target: number): Float32Array {
  const n = Math.floor(pts.length / 3);
  if (n <= target) {
    // Pad by cycling if raw model has fewer than target points
    const padded = new Float32Array(target * 3);
    for (let i = 0; i < target; i++) {
      const s = (i % n) * 3;
      padded[i * 3] = pts[s];
      padded[i * 3 + 1] = pts[s + 1];
      padded[i * 3 + 2] = pts[s + 2];
    }
    return padded;
  }
  let pool = pts;
  let poolN = n;
  if (n > 10000) {
    const stride = Math.ceil(n / 10000);
    const thin: number[] = [];
    for (let i = 0; i < n; i += stride) thin.push(pts[i * 3], pts[i * 3 + 1], pts[i * 3 + 2]);
    pool = new Float32Array(thin);
    poolN = Math.floor(pool.length / 3);
  }

  const chosen = new Int32Array(target);
  const minD2 = new Float32Array(poolN).fill(Infinity);
  chosen[0] = 0;
  for (let k = 1; k < target; k++) {
    const prev = chosen[k - 1];
    const px = pool[prev * 3];
    const py = pool[prev * 3 + 1];
    const pz = pool[prev * 3 + 2];
    let best = 0;
    let bestD = -1;
    for (let i = 0; i < poolN; i++) {
      const dx = pool[i * 3] - px;
      const dy = pool[i * 3 + 1] - py;
      const dz = pool[i * 3 + 2] - pz;
      const d = dx * dx + dy * dy + dz * dz;
      if (d < minD2[i]) minD2[i] = d;
      if (minD2[i] > bestD) {
        bestD = minD2[i];
        best = i;
      }
    }
    chosen[k] = best;
  }
  const out = new Float32Array(target * 3);
  for (let k = 0; k < target; k++) {
    const idx = chosen[k];
    out[k * 3] = pool[idx * 3];
    out[k * 3 + 1] = pool[idx * 3 + 1];
    out[k * 3 + 2] = pool[idx * 3 + 2];
  }
  return out;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleProcedural(
  inside: (x: number, y: number, z: number) => boolean,
  label: string,
  seed: number,
): TargetShape3D {
  const rand = mulberry32(seed);
  const raw: number[] = [];
  let tries = 0;
  while (raw.length < TARGET_PTS * 3 && tries < 40000) {
    tries++;
    const x = (rand() * 2 - 1) * 0.95;
    const y = (rand() * 2 - 1) * 0.95;
    const z = (rand() * 2 - 1) * 0.95;
    if (inside(x, y, z)) raw.push(x, y, z);
  }
  return { label, pts: normalizePoints(farthestPointSample(new Float32Array(raw), TARGET_PTS)) };
}

export function makeStarfish3D(): TargetShape3D {
  return sampleProcedural(
    (x, y, z) => {
      const r = Math.hypot(x, y);
      const a = Math.atan2(y, x);
      const lim = 0.42 + 0.38 * Math.cos(5 * a - Math.PI / 2);
      return r < lim && Math.abs(z) < 0.22 * Math.max(0.35, 1 - 0.45 * r);
    },
    '3D Starfish',
    11,
  );
}

export function makeTorus3D(): TargetShape3D {
  return sampleProcedural(
    (x, y, z) => Math.hypot(Math.hypot(x, y) - 0.56, z) < 0.22,
    '3D Torus',
    22,
  );
}

export function makeCreature3D(): TargetShape3D {
  // 4-legged 3D salamander / tripod creature
  return sampleProcedural(
    (x, y, z) => {
      const body = Math.abs(x) < 0.55 && Math.hypot(y, z) < 0.19;
      const head = Math.hypot(x - 0.58, y - 0.08, z) < 0.22;
      const legs1 = Math.abs(x - 0.22) < 0.13 && Math.abs(y + 0.16) < 0.13 && Math.abs(z) < 0.56;
      const legs2 = Math.abs(x + 0.26) < 0.13 && Math.abs(y + 0.16) < 0.13 && Math.abs(z) < 0.52;
      const fin = x < -0.35 && x > -0.82 && y > 0 && y < 0.42 && Math.abs(z) < 0.11;
      return body || head || legs1 || legs2 || fin;
    },
    '3D Creature',
    33,
  );
}

/** Coiled spring: a topology none of the procedural training families produce (held-out demo). */
export function makeHelix3D(): TargetShape3D {
  const curve: number[] = [];
  const turns = 2.5;
  for (let i = 0; i <= 300; i++) {
    const t = (i / 300) * turns * 2 * Math.PI;
    curve.push(0.5 * Math.cos(t), -0.7 + (1.4 * i) / 300, 0.5 * Math.sin(t));
  }
  return sampleProcedural(
    (x, y, z) => {
      for (let i = 0; i < curve.length; i += 3) {
        const dx = x - curve[i];
        const dy = y - curve[i + 1];
        const dz = z - curve[i + 2];
        if (dx * dx + dy * dy + dz * dz < 0.12 * 0.12) return true;
      }
      return false;
    },
    '3D Helix (unseen)',
    41,
  );
}

export async function loadBuiltin3D(name: 'bunny' | 'teapot'): Promise<TargetShape3D> {
  const res = await fetch(`/shapes/${name}.bin`);
  if (!res.ok) throw new Error(`Failed to load /shapes/${name}.bin`);
  const raw = new Float32Array(await res.arrayBuffer());
  const label = name === 'bunny' ? 'Stanford Bunny' : 'Utah Teapot';
  return { label, pts: normalizePoints(farthestPointSample(raw, TARGET_PTS)) };
}

// --- Zero-dependency .obj / .ply / .glb parsers ---

function parseOBJ(text: string): Float32Array {
  const out: number[] = [];
  for (const line of text.split(/\r?\n/)) {
    if (!line.startsWith('v ')) continue;
    const p = line.trim().split(/\s+/);
    if (p.length < 4) continue;
    const x = Number(p[1]);
    const y = Number(p[2]);
    const z = Number(p[3]);
    if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) out.push(x, y, z);
  }
  return new Float32Array(out);
}

const PLY_SIZES: Record<string, number> = {
  char: 1, int8: 1, uchar: 1, uint8: 1,
  short: 2, int16: 2, ushort: 2, uint16: 2,
  int: 4, int32: 4, uint: 4, uint32: 4,
  float: 4, float32: 4, double: 8, float64: 8,
};

function parsePLY(buf: ArrayBuffer): Float32Array {
  const bytes = new Uint8Array(buf);
  const head = new TextDecoder().decode(bytes.subarray(0, Math.min(bytes.length, 8192)));
  const endMarker = head.indexOf('end_header');
  if (endMarker < 0) throw new Error('Invalid PLY header.');
  const nl = head.indexOf('\n', endMarker);
  const dataOff = nl >= 0 ? nl + 1 : endMarker + 10;

  let isAscii = true;
  let vertCount = 0;
  let inVert = false;
  let stride = 0;
  let xOff = -1;
  let yOff = -1;
  let zOff = -1;
  let xType = 'float';
  let xCol = 0;
  let yCol = 1;
  let zCol = 2;
  let col = 0;

  for (const line of head.slice(0, endMarker).split(/\r?\n/)) {
    const p = line.trim().split(/\s+/);
    if (p[0] === 'format') isAscii = p[1] === 'ascii';
    else if (p[0] === 'element') {
      inVert = p[1] === 'vertex';
      if (inVert) vertCount = Number(p[2]);
    } else if (p[0] === 'property' && inVert && p[1] !== 'list') {
      if (p[2] === 'x') { xOff = stride; xCol = col; xType = p[1]; }
      else if (p[2] === 'y') { yOff = stride; yCol = col; }
      else if (p[2] === 'z') { zOff = stride; zCol = col; }
      stride += PLY_SIZES[p[1]] ?? 4;
      col++;
    }
  }
  if (vertCount <= 0) throw new Error('PLY has no vertices.');
  const out = new Float32Array(vertCount * 3);
  if (isAscii) {
    const lines = new TextDecoder().decode(bytes.subarray(dataOff)).split(/\r?\n/);
    let k = 0;
    for (let i = 0; i < lines.length && k < vertCount; i++) {
      const t = lines[i].trim();
      if (!t) continue;
      const p = t.split(/\s+/);
      out[k * 3] = Number(p[xCol]);
      out[k * 3 + 1] = Number(p[yCol]);
      out[k * 3 + 2] = Number(p[zCol]);
      k++;
    }
    return out.subarray(0, k * 3);
  }
  const view = new DataView(buf, dataOff);
  const dbl = xType === 'double' || xType === 'float64';
  for (let i = 0; i < vertCount; i++) {
    const base = i * stride;
    if (base + stride > view.byteLength) break;
    out[i * 3] = dbl ? view.getFloat64(base + xOff, true) : view.getFloat32(base + xOff, true);
    out[i * 3 + 1] = dbl ? view.getFloat64(base + yOff, true) : view.getFloat32(base + yOff, true);
    out[i * 3 + 2] = dbl ? view.getFloat64(base + zOff, true) : view.getFloat32(base + zOff, true);
  }
  return out;
}

function parseGLB(buf: ArrayBuffer): Float32Array {
  const view = new DataView(buf);
  if (view.byteLength < 20 || view.getUint32(0, true) !== 0x46546c67) {
    throw new Error('Invalid GLB file.');
  }
  const jsonLen = view.getUint32(12, true);
  const gltf = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 20, jsonLen))) as {
    meshes?: { primitives?: { attributes?: { POSITION?: number } }[] }[];
    accessors?: { bufferView?: number; byteOffset?: number; count: number; componentType: number }[];
    bufferViews?: { byteOffset?: number; byteStride?: number }[];
  };
  const binStart = 20 + jsonLen + 8;
  const out: number[] = [];
  const seen = new Set<number>();
  for (const mesh of gltf.meshes ?? []) {
    for (const prim of mesh.primitives ?? []) {
      const accIdx = prim.attributes?.POSITION;
      if (accIdx === undefined || seen.has(accIdx)) continue;
      seen.add(accIdx);
      const acc = gltf.accessors?.[accIdx];
      if (!acc || acc.bufferView === undefined || acc.componentType !== 5126) continue;
      const bv = gltf.bufferViews?.[acc.bufferView];
      if (!bv) continue;
      const base = binStart + (bv.byteOffset ?? 0) + (acc.byteOffset ?? 0);
      const stride = bv.byteStride ?? 12;
      for (let i = 0; i < acc.count; i++) {
        const off = base + i * stride;
        if (off + 12 > view.byteLength) break;
        out.push(view.getFloat32(off, true), view.getFloat32(off + 4, true), view.getFloat32(off + 8, true));
      }
    }
  }
  if (out.length < 36) throw new Error('GLB contains no float32 POSITION vertices.');
  return new Float32Array(out);
}

export async function parseUploaded3D(file: File): Promise<TargetShape3D> {
  const lower = file.name.toLowerCase();
  let raw: Float32Array;
  if (lower.endsWith('.obj')) raw = parseOBJ(await file.text());
  else if (lower.endsWith('.ply')) raw = parsePLY(await file.arrayBuffer());
  else if (lower.endsWith('.glb')) raw = parseGLB(await file.arrayBuffer());
  else throw new Error('Drop a .glb, .obj, or .ply 3D model.');
  if (raw.length < 36) throw new Error('Model needs at least 12 valid 3D points.');
  const label = file.name.replace(/\.[^.]+$/, '');
  return { label, pts: normalizePoints(farthestPointSample(raw, TARGET_PTS)) };
}
