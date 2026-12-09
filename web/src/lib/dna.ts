export const DNA_DIM = 48;
export const DNA_H = 64;

export interface WeightsManifest {
  dim: number;
  max_cells: number;
  dna_dim: number;
  channels: number;
  hidden: number;
  dna_hidden: number;
  sigma_near: number;
  sigma_far: number;
  repel_r: number;
  chemotaxis?: number;
  /** Opt-in fill_attract physics term (absent or 0 = off). See MitosisNCA.fill_attract. */
  fill_attract?: number;
  fill_k?: number;
  fill_rho?: number;
  fill_sigma?: number;
  fill_gate?: number;
  /** 'points' = point-cloud field over the 256 input points (no genome fit); absent/'fit' = fitted DNAField. */
  field_mode?: 'fit' | 'points';
  pc_radius?: number;
  pc_width?: number;
  total_floats: number;
  offsets: Record<string, number>;
}

/** Instant CPU PointNet ShapeEncoder inference (<2ms) producing initial 48-float DNA guess. */
export function runShapeEncoder(
  pts: Float32Array,
  weights: Float32Array,
  offsets: Record<string, number>,
): Float32Array {
  const n = Math.floor(pts.length / 3);
  const H = 64;
  const siluCpu = (x: number) => x / (1 + Math.exp(-x));

  const w0 = offsets['encoder.point_mlp.0.weight'];
  const b0 = offsets['encoder.point_mlp.0.bias'];
  const w1 = offsets['encoder.point_mlp.2.weight'];
  const b1 = offsets['encoder.point_mlp.2.bias'];
  const w2 = offsets['encoder.point_mlp.4.weight'];
  const b2 = offsets['encoder.point_mlp.4.bias'];
  const hw0 = offsets['encoder.head.0.weight'];
  const hb0 = offsets['encoder.head.0.bias'];
  const hw1 = offsets['encoder.head.2.weight'];
  const hb1 = offsets['encoder.head.2.bias'];

  const maxPool = new Float32Array(H).fill(-Infinity);
  const sumPool = new Float32Array(H);
  const tmp1 = new Float32Array(H);
  const tmp2 = new Float32Array(H);

  for (let i = 0; i < n; i++) {
    const x = pts[i * 3];
    const y = pts[i * 3 + 1];
    const z = pts[i * 3 + 2];
    for (let k = 0; k < H; k++) {
      const r = w0 + k * 3;
      tmp1[k] = siluCpu(weights[b0 + k] + weights[r] * x + weights[r + 1] * y + weights[r + 2] * z);
    }
    for (let k = 0; k < H; k++) {
      const r = w1 + k * H;
      let acc = weights[b1 + k];
      for (let j = 0; j < H; j++) acc += weights[r + j] * tmp1[j];
      tmp2[k] = siluCpu(acc);
    }
    for (let k = 0; k < H; k++) {
      const r = w2 + k * H;
      let acc = weights[b2 + k];
      for (let j = 0; j < H; j++) acc += weights[r + j] * tmp2[j];
      const v = siluCpu(acc);
      if (v > maxPool[k]) maxPool[k] = v;
      sumPool[k] += v;
    }
  }

  const pooled = new Float32Array(H * 2);
  for (let k = 0; k < H; k++) {
    pooled[k] = maxPool[k];
    pooled[H + k] = sumPool[k] / Math.max(1, n);
  }

  const hHead = new Float32Array(H);
  for (let k = 0; k < H; k++) {
    const r = hw0 + k * (H * 2);
    let acc = weights[hb0 + k];
    for (let j = 0; j < H * 2; j++) acc += weights[r + j] * pooled[j];
    hHead[k] = siluCpu(acc);
  }

  const dna = new Float32Array(DNA_DIM);
  for (let k = 0; k < DNA_DIM; k++) {
    const r = hw1 + k * H;
    let acc = weights[hb1 + k];
    for (let j = 0; j < H; j++) acc += weights[r + j] * hHead[j];
    dna[k] = Math.tanh(acc);
  }
  return dna;
}
