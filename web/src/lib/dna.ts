import tgpu, { d, std, type TgpuRoot } from 'typegpu';
import { TARGET_PTS } from './shapes';

export const DNA_DIM = 48;
export const DNA_H = 64;
export const ES_POP = 64;
export const Q_PTS = TARGET_PTS + 384; // 256 positive + 128 chord midpoints + 128 near-surface + 128 global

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
  total_floats: number;
  offsets: Record<string, number>;
}

const EsParams = d.struct({
  oW0: d.u32,
  oB0: d.u32,
  oW1: d.u32,
  oB1: d.u32,
  oW2: d.u32,
  oB2: d.u32,
  nQueries: d.u32,
  _pad: d.u32,
});

const esLayout = tgpu.bindGroupLayout({
  candDna: { storage: d.arrayOf(d.f32, ES_POP * DNA_DIM), access: 'readonly' },
  qPts: { storage: d.arrayOf(d.vec4f, Q_PTS), access: 'readonly' }, // xyz + label (0 or 1)
  weights: { storage: d.arrayOf(d.f32), access: 'readonly' },
  losses: { storage: d.arrayOf(d.f32, ES_POP), access: 'mutable' },
  params: { uniform: EsParams },
});

const silu = tgpu.fn([d.f32], d.f32)((x) => {
  'use gpu';
  return x / (1.0 + std.exp(-x));
});

/** TypeGPU forward-only Evolution Strategies evaluator: 1 GPU thread per candidate DNA (64 in parallel). */
export const esEvalDnaFn = tgpu.computeFn({
  workgroupSize: [64],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const cid = gid.x;
  if (cid >= ES_POP) {
    return;
  }
  const p = esLayout.$.params;
  const dnaBase = cid * DNA_DIM;
  const inDim = d.u32(3 + DNA_DIM);

  let totalBce = d.f32(0.0);
  const h1 = d.arrayOf(d.f32, DNA_H)();
  const h2 = d.arrayOf(d.f32, DNA_H)();

  for (let qi = d.u32(0); qi < p.nQueries; qi++) {
    const q = esLayout.$.qPts[qi];
    for (let k = d.u32(0); k < DNA_H; k++) {
      const row = p.oW0 + k * inDim;
      let acc =
        esLayout.$.weights[p.oB0 + k] +
        esLayout.$.weights[row] * q.x +
        esLayout.$.weights[row + 1] * q.y +
        esLayout.$.weights[row + 2] * q.z;
      for (let j = d.u32(0); j < DNA_DIM; j++) {
        acc += esLayout.$.weights[row + 3 + j] * esLayout.$.candDna[dnaBase + j];
      }
      h1[k] = silu(acc);
    }

    for (let k = d.u32(0); k < DNA_H; k++) {
      const row = p.oW1 + k * DNA_H;
      let acc = esLayout.$.weights[p.oB1 + k];
      for (let j = d.u32(0); j < DNA_H; j++) {
        acc += esLayout.$.weights[row + j] * h1[j];
      }
      h2[k] = silu(acc);
    }

    let logit = esLayout.$.weights[p.oB2];
    for (let j = d.u32(0); j < DNA_H; j++) {
      logit += esLayout.$.weights[p.oW2 + j] * h2[j];
    }

    // Numerically stable binary cross-entropy with logits
    const maxL = std.max(logit, 0.0);
    const bce = maxL - logit * q.w + std.log(1.0 + std.exp(-std.abs(logit)));
    totalBce += bce;
  }

  esLayout.$.losses[cid] = totalBce / d.f32(p.nQueries);
});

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

function buildOccupancyQueries(pts: Float32Array): Float32Array<ArrayBuffer> {
  const out = new Float32Array(Q_PTS * 4);
  const nPos = Math.min(TARGET_PTS, Math.floor(pts.length / 3));
  for (let i = 0; i < nPos; i++) {
    out[i * 4] = pts[i * 3];
    out[i * 4 + 1] = pts[i * 3 + 1];
    out[i * 4 + 2] = pts[i * 3 + 2];
    out[i * 4 + 3] = 1.0;
  }
  // Hard negatives: 1/3 chord midpoints (carves torus holes & arm clefts),
  // 1/3 near-surface jitter (sharpens ears, spouts, thin limbs), 1/3 global uniform.
  const nNeg = Q_PTS - nPos;
  const nMid = Math.floor(nNeg / 3);
  const nNear = Math.floor(nNeg / 3);
  for (let k = 0; k < nNeg; k++) {
    const i = nPos + k;
    let x: number;
    let y: number;
    let z: number;
    if (k < nMid && nPos > 1) {
      const a = Math.floor(Math.random() * nPos);
      const b = Math.floor(Math.random() * nPos);
      x = 0.5 * (pts[a * 3] + pts[b * 3]) + randn() * 0.035;
      y = 0.5 * (pts[a * 3 + 1] + pts[b * 3 + 1]) + randn() * 0.035;
      z = 0.5 * (pts[a * 3 + 2] + pts[b * 3 + 2]) + randn() * 0.035;
    } else if (k < nMid + nNear && nPos > 0) {
      const a = Math.floor(Math.random() * nPos);
      x = pts[a * 3] + randn() * 0.16;
      y = pts[a * 3 + 1] + randn() * 0.16;
      z = pts[a * 3 + 2] + randn() * 0.16;
    } else {
      x = (Math.random() * 2 - 1) * 1.05;
      y = (Math.random() * 2 - 1) * 1.05;
      z = (Math.random() * 2 - 1) * 1.05;
    }
    let minD2 = Infinity;
    for (let j = 0; j < nPos; j++) {
      const dx = x - pts[j * 3];
      const dy = y - pts[j * 3 + 1];
      const dz = z - pts[j * 3 + 2];
      const d2 = dx * dx + dy * dy + dz * dz;
      if (d2 < minD2) minD2 = d2;
    }
    out[i * 4] = x;
    out[i * 4 + 1] = y;
    out[i * 4 + 2] = z;
    out[i * 4 + 3] = minD2 < 0.095 * 0.095 ? 1.0 : 0.0;
  }
  return out;
}

function randn(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

export interface GpuDnaTuner {
  /** Evolve 48-float DNA live on GPU for `gens` generations, calling `onGen` each step. */
  evolve(
    targetPts: Float32Array,
    dnaInit: Float32Array,
    gens: number,
    onGen: (dna: Float32Array, gen: number, totalGens: number, loss: number) => void,
    isCancelled: () => boolean,
  ): Promise<Float32Array>;
  destroy(): void;
}

export function createGpuDnaTuner(
  root: TgpuRoot,
  weightsBuf: ReturnType<TgpuRoot['createBuffer']>,
  manifest: WeightsManifest,
): GpuDnaTuner {
  const candBuf = root.createBuffer(d.arrayOf(d.f32, ES_POP * DNA_DIM)).$usage('storage');
  const qBuf = root.createBuffer(d.arrayOf(d.vec4f, Q_PTS)).$usage('storage');
  const lossesBuf = root.createBuffer(d.arrayOf(d.f32, ES_POP)).$usage('storage');
  const paramsUni = root.createUniform(EsParams);

  const off = manifest.offsets;
  paramsUni.write({
    oW0: off['dna_field.net.0.weight'],
    oB0: off['dna_field.net.0.bias'],
    oW1: off['dna_field.net.2.weight'],
    oB1: off['dna_field.net.2.bias'],
    oW2: off['dna_field.net.4.weight'],
    oB2: off['dna_field.net.4.bias'],
    nQueries: Q_PTS,
    _pad: 0,
  });

  const pipeline = root.createComputePipeline({ compute: esEvalDnaFn });
  const group = root.createBindGroup(esLayout, {
    candDna: candBuf,
    qPts: qBuf,
    weights: weightsBuf as never,
    losses: lossesBuf,
    params: paramsUni,
  });

  const candCpu = new Float32Array(ES_POP * DNA_DIM);
  const epsCpu = new Float32Array(ES_POP * DNA_DIM);

  return {
    async evolve(targetPts, dnaInit, gens, onGen, isCancelled) {
      const queries = buildOccupancyQueries(targetPts);
      root.device.queue.writeBuffer(root.unwrap(qBuf), 0, queries);

      const dna = new Float32Array(dnaInit);
      const bestDna = new Float32Array(dnaInit);
      let bestLoss = Infinity;
      const sigma0 = 0.28;
      const lr = 0.36;

      for (let g = 1; g <= gens; g++) {
        if (isCancelled()) break;
        const sigma = sigma0 * (0.35 + 0.65 * (1 - g / Math.max(1, gens)));
        const half = ES_POP / 2;

        // Antithetic +/- perturbations for crisp, low-variance ES gradients
        for (let k = 0; k < half; k++) {
          for (let j = 0; j < DNA_DIM; j++) {
            const e = randn();
            epsCpu[k * DNA_DIM + j] = e;
            epsCpu[(k + half) * DNA_DIM + j] = -e;
            candCpu[k * DNA_DIM + j] = Math.max(-1, Math.min(1, dna[j] + sigma * e));
            candCpu[(k + half) * DNA_DIM + j] = Math.max(-1, Math.min(1, dna[j] - sigma * e));
          }
        }
        root.device.queue.writeBuffer(root.unwrap(candBuf), 0, candCpu);

        const enc = root.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(group);
        pass.dispatchWorkgroups(1);
        pass.end();
        enc.submit();

        const losses = await lossesBuf.read();
        let mean = 0;
        let minIdx = 0;
        let minVal = Infinity;
        for (let k = 0; k < ES_POP; k++) {
          const lv = losses[k];
          mean += lv;
          if (lv < minVal) {
            minVal = lv;
            minIdx = k;
          }
        }
        mean /= ES_POP;
        if (minVal < bestLoss) {
          bestLoss = minVal;
          for (let j = 0; j < DNA_DIM; j++) bestDna[j] = candCpu[minIdx * DNA_DIM + j];
        }

        let varSum = 0;
        for (let k = 0; k < ES_POP; k++) varSum += (losses[k] - mean) * (losses[k] - mean);
        const stdVal = Math.max(1e-5, Math.sqrt(varSum / ES_POP));

        for (let j = 0; j < DNA_DIM; j++) {
          let acc = 0;
          for (let k = 0; k < ES_POP; k++) {
            const adv = -(losses[k] - mean) / stdVal;
            acc += adv * epsCpu[k * DNA_DIM + j];
          }
          dna[j] = Math.max(-1, Math.min(1, dna[j] + lr * (acc / ES_POP)));
        }

        onGen(new Float32Array(bestDna), g, gens, bestLoss);
        // Yield 1 micro-frame every 2 generations so UI & 3D embryo stay buttery smooth
        if (g % 2 === 0) await new Promise((r) => requestAnimationFrame(r));
      }

      return bestDna;
    },
    destroy() {
      candBuf.destroy();
      qBuf.destroy();
      lossesBuf.destroy();
    },
  };
}
