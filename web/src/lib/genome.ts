import tgpu, {
  d,
  std,
  type StorageFlag,
  type TgpuBuffer,
  type TgpuCommandEncoder,
  type TgpuRoot,
} from 'typegpu';
import { DNA_DIM, DNA_H, type WeightsManifest } from './dna';
import { TARGET_PTS } from './shapes';

/**
 * Per-mesh "genome fine-tune": Adam on the DNAField MLP weights + the 48-float DNA, entirely on the
 * GPU. Each step is 2 dispatches (per-query fwd/bwd, then reduce + Adam in place). The simulation
 * reads the same weights/dna buffers, so cells react live while the genome trains.
 */

const IN_DIM = 3 + DNA_DIM; // 51
const N_QUERY = 4 * TARGET_PTS; // 256 pos + 256 chord mid + 256 near + 256 global
const INV_Q = 1.0 / N_QUERY;

// Flat parameter layout (Adam state index space)
const F_W0 = 0;
const F_B0 = F_W0 + DNA_H * IN_DIM; // 3264
const F_W1 = F_B0 + DNA_H; // 3328
const F_B1 = F_W1 + DNA_H * DNA_H; // 7424
const F_W2 = F_B1 + DNA_H; // 7488
const F_B2 = F_W2 + DNA_H; // 7552
const F_DNA = F_B2 + 1; // 7553
export const N_GENOME_PARAMS = F_DNA + DNA_DIM; // 7601

// Per-query record (floats): input, dL/dlogit, a1, dz0, a2, dz1, bce, dL/ddna
const R_IN = 0;
const R_DL = R_IN + IN_DIM; // 51
const R_A1 = R_DL + 1; // 52
const R_DZ0 = R_A1 + DNA_H; // 116
const R_A2 = R_DZ0 + DNA_H; // 180
const R_DZ1 = R_A2 + DNA_H; // 244
const R_LOSS = R_DZ1 + DNA_H; // 308
const R_DNAG = R_LOSS + 1; // 309
const R_STRIDE = 360;

const LR_FIELD = 3e-3;
const LR_DNA = 0.02;

const GenomeParams = d.struct({
  oW0: d.u32,
  oB0: d.u32,
  oW1: d.u32,
  oB1: d.u32,
  oW2: d.u32,
  oB2: d.u32,
  _p0: d.u32,
  _p1: d.u32,
});

const queryLayout = tgpu.bindGroupLayout({
  weights: { storage: d.arrayOf(d.f32), access: 'readonly' },
  dna: { storage: d.arrayOf(d.f32, DNA_DIM), access: 'readonly' },
  target: { storage: d.arrayOf(d.vec4f, TARGET_PTS), access: 'readonly' },
  rec: { storage: d.arrayOf(d.f32, N_QUERY * R_STRIDE), access: 'mutable' },
  stepBuf: { storage: d.arrayOf(d.u32, 2), access: 'mutable' },
  params: { uniform: GenomeParams },
});

const adamLayout = tgpu.bindGroupLayout({
  weights: { storage: d.arrayOf(d.f32), access: 'mutable' },
  dna: { storage: d.arrayOf(d.f32, DNA_DIM), access: 'mutable' },
  rec: { storage: d.arrayOf(d.f32, N_QUERY * R_STRIDE), access: 'readonly' },
  m: { storage: d.arrayOf(d.f32, N_GENOME_PARAMS), access: 'mutable' },
  v: { storage: d.arrayOf(d.f32, N_GENOME_PARAMS), access: 'mutable' },
  stepBuf: { storage: d.arrayOf(d.u32, 2), access: 'mutable' },
  loss: { storage: d.arrayOf(d.f32, 1), access: 'mutable' },
  params: { uniform: GenomeParams },
});

const silu = tgpu.fn([d.f32], d.f32)((x) => {
  'use gpu';
  return x / (1.0 + std.exp(-x));
});

const sigmoid = tgpu.fn([d.f32], d.f32)((x) => {
  'use gpu';
  return 1.0 / (1.0 + std.exp(-x));
});

/** d silu(z) / dz = s * (1 + z * (1 - s)), s = sigmoid(z) */
const siluGrad = tgpu.fn([d.f32], d.f32)((z) => {
  'use gpu';
  const s = 1.0 / (1.0 + std.exp(-z));
  return s * (1.0 + z * (1.0 - s));
});

export const pcg = tgpu.fn([d.u32], d.u32)((v) => {
  'use gpu';
  const state = v * d.u32(747796405) + d.u32(2891336453);
  const word = ((state >>> ((state >>> d.u32(28)) + d.u32(4))) ^ state) * d.u32(277803737);
  return (word >>> d.u32(22)) ^ word;
});

/** Uniform float in [0, 1) from a key. */
export const u01 = tgpu.fn([d.u32], d.f32)((key) => {
  'use gpu';
  return d.f32(pcg(key) >>> d.u32(8)) * 5.9604645e-8; // 24 bits / 2^24
});

/** Box-Muller (cos branch) from two keys. */
const gauss = tgpu.fn([d.u32, d.u32], d.f32)((k1, k2) => {
  'use gpu';
  const u1 = std.max(u01(k1), 1e-7);
  const u2 = u01(k2);
  return std.sqrt(-2.0 * std.log(u1)) * std.cos(6.2831853 * u2);
});

/** One thread per query: generate it, label it, forward + backward through DNAField. */
export const genomeQueryFn = tgpu.computeFn({
  workgroupSize: [64],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const q = gid.x;
  if (q >= N_QUERY) {
    return;
  }
  const p = queryLayout.$.params;
  const n = queryLayout.$.stepBuf[0];
  if (q === d.u32(0)) {
    queryLayout.$.stepBuf[1] = n + d.u32(1);
  }

  // ---- query generation (replicates dna_field_loss, n_neg = 768) ----
  const key = pcg(n * d.u32(2654435761) + q * d.u32(40503) + d.u32(1013904223));
  const cat = q >>> d.u32(8); // q / TARGET_PTS (256)
  const idx = q % d.u32(TARGET_PTS);
  const ia = std.min(d.u32(u01(key + d.u32(1)) * d.f32(TARGET_PTS)), d.u32(TARGET_PTS - 1));
  const ib = std.min(d.u32(u01(key + d.u32(2)) * d.f32(TARGET_PTS)), d.u32(TARGET_PTS - 1));
  const ta = queryLayout.$.target[ia].xyz;
  const tb = queryLayout.$.target[ib].xyz;
  const ti = queryLayout.$.target[idx].xyz;
  const g = d.vec3f(
    gauss(key + d.u32(3), key + d.u32(4)),
    gauss(key + d.u32(5), key + d.u32(6)),
    gauss(key + d.u32(7), key + d.u32(8)),
  );

  let pt = d.vec3f(0.0, 0.0, 0.0);
  if (cat === d.u32(0)) {
    pt = std.add(ti, std.mul(g, 0.02));
  } else if (cat === d.u32(1)) {
    pt = std.add(std.mul(std.add(ta, tb), 0.5), std.mul(g, 0.04));
  } else if (cat === d.u32(2)) {
    pt = std.add(ta, std.mul(g, 0.16));
  } else {
    pt = d.vec3f(
      (u01(key + d.u32(3)) * 2.0 - 1.0) * 1.05,
      (u01(key + d.u32(4)) * 2.0 - 1.0) * 1.05,
      (u01(key + d.u32(5)) * 2.0 - 1.0) * 1.05,
    );
  }

  let label = d.f32(1.0);
  if (cat !== d.u32(0)) {
    let minD2 = d.f32(1e9);
    for (let j = d.u32(0); j < TARGET_PTS; j++) {
      const diff = std.sub(pt, queryLayout.$.target[j].xyz);
      minD2 = std.min(minD2, std.dot(diff, diff));
    }
    label = d.f32(0.0);
    if (std.sqrt(minD2 + 1e-6) < 0.095) {
      label = d.f32(1.0);
    }
  }

  // ---- forward ----
  const base = q * d.u32(R_STRIDE);
  queryLayout.$.rec[base + R_IN] = pt.x;
  queryLayout.$.rec[base + R_IN + 1] = pt.y;
  queryLayout.$.rec[base + R_IN + 2] = pt.z;
  for (let j = d.u32(0); j < DNA_DIM; j++) {
    queryLayout.$.rec[base + R_IN + 3 + j] = queryLayout.$.dna[j];
  }

  const z0 = d.arrayOf(d.f32, DNA_H)();
  const z1 = d.arrayOf(d.f32, DNA_H)();
  for (let k = d.u32(0); k < DNA_H; k++) {
    const row = p.oW0 + k * d.u32(IN_DIM);
    let acc =
      queryLayout.$.weights[p.oB0 + k] + queryLayout.$.weights[row] * pt.x + queryLayout.$.weights[row + 1] * pt.y + queryLayout.$.weights[row + 2] * pt.z;
    for (let j = d.u32(0); j < DNA_DIM; j++) {
      acc += queryLayout.$.weights[row + 3 + j] * queryLayout.$.dna[j];
    }
    z0[k] = acc;
    queryLayout.$.rec[base + R_A1 + k] = silu(acc);
  }
  for (let k = d.u32(0); k < DNA_H; k++) {
    const row = p.oW1 + k * d.u32(DNA_H);
    let acc = queryLayout.$.weights[p.oB1 + k];
    for (let j = d.u32(0); j < DNA_H; j++) {
      acc += queryLayout.$.weights[row + j] * queryLayout.$.rec[base + R_A1 + j];
    }
    z1[k] = acc;
    queryLayout.$.rec[base + R_A2 + k] = silu(acc);
  }
  let logit = queryLayout.$.weights[p.oB2];
  for (let j = d.u32(0); j < DNA_H; j++) {
    logit += queryLayout.$.weights[p.oW2 + j] * queryLayout.$.rec[base + R_A2 + j];
  }

  // ---- loss + backward ----
  queryLayout.$.rec[base + R_LOSS] =
    std.max(logit, 0.0) - logit * label + std.log(1.0 + std.exp(-std.abs(logit)));
  const dl = (sigmoid(logit) - label) * INV_Q; // d(mean BCE)/dlogit
  queryLayout.$.rec[base + R_DL] = dl;

  for (let k = d.u32(0); k < DNA_H; k++) {
    queryLayout.$.rec[base + R_DZ1 + k] = dl * queryLayout.$.weights[p.oW2 + k] * siluGrad(z1[k]);
  }
  for (let j = d.u32(0); j < DNA_H; j++) {
    let da1 = d.f32(0.0);
    for (let k = d.u32(0); k < DNA_H; k++) {
      da1 += queryLayout.$.weights[p.oW1 + k * d.u32(DNA_H) + j] * queryLayout.$.rec[base + R_DZ1 + k];
    }
    queryLayout.$.rec[base + R_DZ0 + j] = da1 * siluGrad(z0[j]);
  }
  for (let m = d.u32(0); m < DNA_DIM; m++) {
    let acc = d.f32(0.0);
    for (let k = d.u32(0); k < DNA_H; k++) {
      acc += queryLayout.$.weights[p.oW0 + k * d.u32(IN_DIM) + 3 + m] * queryLayout.$.rec[base + R_DZ0 + k];
    }
    queryLayout.$.rec[base + R_DNAG + m] = acc;
  }
});

/** One thread per parameter: sum per-query grads, Adam update in place. */
export const genomeAdamFn = tgpu.computeFn({
  workgroupSize: [64],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const i = gid.x;
  if (i >= N_GENOME_PARAMS) {
    return;
  }
  const p = adamLayout.$.params;
  const t = adamLayout.$.stepBuf[1]; // step being applied (1-based)

  let grad = d.f32(0.0);
  let loc = d.u32(0); // index into weights (or dna when i >= F_DNA)
  if (i < F_B0) {
    const k = d.u32(std.floor(d.f32(i) / d.f32(IN_DIM)));
    const c = i % d.u32(IN_DIM);
    loc = p.oW0 + i;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      const b = q * d.u32(R_STRIDE);
      grad += adamLayout.$.rec[b + R_DZ0 + k] * adamLayout.$.rec[b + R_IN + c];
    }
  } else if (i < F_W1) {
    const k = i - F_B0;
    loc = p.oB0 + k;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      grad += adamLayout.$.rec[q * d.u32(R_STRIDE) + R_DZ0 + k];
    }
  } else if (i < F_B1) {
    const r = i - F_W1;
    const k = r >>> d.u32(6); // r / 64
    const j = r % d.u32(DNA_H);
    loc = p.oW1 + r;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      const b = q * d.u32(R_STRIDE);
      grad += adamLayout.$.rec[b + R_DZ1 + k] * adamLayout.$.rec[b + R_A1 + j];
    }
  } else if (i < F_W2) {
    const k = i - F_B1;
    loc = p.oB1 + k;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      grad += adamLayout.$.rec[q * d.u32(R_STRIDE) + R_DZ1 + k];
    }
  } else if (i < F_B2) {
    const j = i - F_W2;
    loc = p.oW2 + j;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      const b = q * d.u32(R_STRIDE);
      grad += adamLayout.$.rec[b + R_DL] * adamLayout.$.rec[b + R_A2 + j];
    }
  } else if (i < F_DNA) {
    loc = p.oB2;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      grad += adamLayout.$.rec[q * d.u32(R_STRIDE) + R_DL];
    }
  } else {
    const m = i - F_DNA;
    loc = m;
    for (let q = d.u32(0); q < N_QUERY; q++) {
      grad += adamLayout.$.rec[q * d.u32(R_STRIDE) + R_DNAG + m];
    }
  }

  // Adam (grads already carry the 1/Q of the mean)
  const tf = d.f32(t);
  const mNew = 0.9 * adamLayout.$.m[i] + 0.1 * grad;
  const vNew = 0.999 * adamLayout.$.v[i] + 0.001 * grad * grad;
  adamLayout.$.m[i] = mNew;
  adamLayout.$.v[i] = vNew;
  const mHat = mNew / (1.0 - std.pow(0.9, tf));
  const vHat = vNew / (1.0 - std.pow(0.999, tf));
  const dir = mHat / (std.sqrt(vHat) + 1e-8);

  if (i >= F_DNA) {
    adamLayout.$.dna[loc] = std.clamp(adamLayout.$.dna[loc] - LR_DNA * dir, -1.0, 1.0);
  } else {
    adamLayout.$.weights[loc] = adamLayout.$.weights[loc] - LR_FIELD * dir;
  }

  if (i === d.u32(0)) {
    adamLayout.$.stepBuf[0] = t;
    let sum = d.f32(0.0);
    for (let q = d.u32(0); q < N_QUERY; q++) {
      sum += adamLayout.$.rec[q * d.u32(R_STRIDE) + R_LOSS];
    }
    adamLayout.$.loss[0] = sum * INV_Q;
  }
});

export interface GpuGenomeTrainer {
  /** Restore pristine DNAField weights and zero Adam state / step counter. */
  reset(): void;
  /** Encode `nSteps` Adam steps (2 dispatches each) into the encoder. No readback. */
  step(encoder: TgpuCommandEncoder, nSteps: number): void;
  /** 1-float buffer with the mean BCE of the latest step; feed it to a readback probe. */
  lossBuf: TgpuBuffer<d.WgslArray<d.F32>> & StorageFlag;
  destroy(): void;
}

export function createGpuGenomeTrainer(
  root: TgpuRoot,
  weightsBuf: ReturnType<TgpuRoot['createBuffer']>,
  dnaBuf: ReturnType<TgpuRoot['createBuffer']>,
  manifest: WeightsManifest,
  targetBuf: ReturnType<TgpuRoot['createBuffer']>,
): GpuGenomeTrainer {
  const off = manifest.offsets;
  const oW0 = off['dna_field.net.0.weight'];
  const oB0 = off['dna_field.net.0.bias'];
  const oW1 = off['dna_field.net.2.weight'];
  const oB1 = off['dna_field.net.2.bias'];
  const oW2 = off['dna_field.net.4.weight'];
  const oB2 = off['dna_field.net.4.bias'];

  // [weights offset, flat offset, length] for each DNAField tensor
  const segs: [number, number, number][] = [
    [oW0, F_W0, DNA_H * IN_DIM],
    [oB0, F_B0, DNA_H],
    [oW1, F_W1, DNA_H * DNA_H],
    [oB1, F_B1, DNA_H],
    [oW2, F_W2, DNA_H],
    [oB2, F_B2, 1],
  ];

  const recBuf = root.createBuffer(d.arrayOf(d.f32, N_QUERY * R_STRIDE)).$usage('storage');
  const mBuf = root.createBuffer(d.arrayOf(d.f32, N_GENOME_PARAMS)).$usage('storage');
  const vBuf = root.createBuffer(d.arrayOf(d.f32, N_GENOME_PARAMS)).$usage('storage');
  const pristineBuf = root.createBuffer(d.arrayOf(d.f32, F_DNA)).$usage('storage');
  const stepBuf = root.createBuffer(d.arrayOf(d.u32, 2)).$usage('storage');
  const lossBuf = root.createBuffer(d.arrayOf(d.f32, 1)).$usage('storage');
  const paramsUni = root.createUniform(GenomeParams);
  paramsUni.write({ oW0, oB0, oW1, oB1, oW2, oB2, _p0: 0, _p1: 0 });

  // Snapshot the pristine DNAField (call happens before any training).
  const snap = root.device.createCommandEncoder();
  for (const [wo, fo, len] of segs) {
    snap.copyBufferToBuffer(root.unwrap(weightsBuf), wo * 4, root.unwrap(pristineBuf), fo * 4, len * 4);
  }
  root.device.queue.submit([snap.finish()]);

  const queryPipeline = root.createComputePipeline({ compute: genomeQueryFn });
  const adamPipeline = root.createComputePipeline({ compute: genomeAdamFn });

  const queryGroup = root.createBindGroup(queryLayout, {
    weights: weightsBuf as never,
    dna: dnaBuf as never,
    target: targetBuf as never,
    rec: recBuf,
    stepBuf,
    params: paramsUni,
  });
  const adamGroup = root.createBindGroup(adamLayout, {
    weights: weightsBuf as never,
    dna: dnaBuf as never,
    rec: recBuf,
    m: mBuf,
    v: vBuf,
    stepBuf,
    loss: lossBuf,
    params: paramsUni,
  });

  const zeros = new Float32Array(N_GENOME_PARAMS);
  const wgQuery = Math.ceil(N_QUERY / 64);
  const wgAdam = Math.ceil(N_GENOME_PARAMS / 64);

  return {
    reset() {
      const enc = root.device.createCommandEncoder();
      for (const [wo, fo, len] of segs) {
        enc.copyBufferToBuffer(root.unwrap(pristineBuf), fo * 4, root.unwrap(weightsBuf), wo * 4, len * 4);
      }
      root.device.queue.submit([enc.finish()]);
      const q = root.device.queue;
      q.writeBuffer(root.unwrap(mBuf), 0, zeros);
      q.writeBuffer(root.unwrap(vBuf), 0, zeros);
      q.writeBuffer(root.unwrap(stepBuf), 0, new Uint32Array(2));
      q.writeBuffer(root.unwrap(lossBuf), 0, new Float32Array(1));
    },
    step(encoder, nSteps) {
      const pass = encoder.beginComputePass();
      for (let s = 0; s < nSteps; s++) {
        pass.setPipeline(queryPipeline);
        pass.setBindGroup(queryGroup);
        pass.dispatchWorkgroups(wgQuery);
        pass.setPipeline(adamPipeline);
        pass.setBindGroup(adamGroup);
        pass.dispatchWorkgroups(wgAdam);
      }
      pass.end();
    },
    lossBuf,
    destroy() {
      recBuf.destroy();
      mBuf.destroy();
      vBuf.destroy();
      pristineBuf.destroy();
      stepBuf.destroy();
      lossBuf.destroy();
    },
  };
}
