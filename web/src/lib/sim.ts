import { clock, frames, readback } from '@typegpu/kit';
import * as web from '@typegpu/kit/web';
import tgpu, { d, std } from 'typegpu';
import { DNA_DIM, DNA_H, runShapeEncoder, type WeightsManifest } from './dna';
import { createGpuGenomeTrainer, pcg, u01 } from './genome';
import { makeStarfish3D, TARGET_PTS, type TargetShape3D } from './shapes';

const N_SLOTS = 256;
const ADAM_STEPS_PER_FRAME = 20;
const CHANNELS = 16;
const HIDDEN = 128;
const DIM = 3;
// [h(16), mean_near(16), mean_far(16), grad_near(48), grad_far(48), dens(2), local_coord(3), stencil(7), dna(48)] = 204
const NCA_IN = CHANNELS * (3 + 2 * DIM) + 2 + DIM + (1 + 2 * DIM) + DNA_DIM;
const NCA_OUT = CHANNELS * 2 + DIM * 2 + 1; // 39
// fill_attract probe points (xyz + weight) live after the N_SLOTS bud entries in budOut, because
// WebGPU allows only 8 storage buffers per compute stage and the step pass already binds 8.
const FILL_K_MAX = 512;
const BUD_LEN = N_SLOTS + FILL_K_MAX;
const NUM_LINK_PAIRS = (N_SLOTS * (N_SLOTS - 1)) / 2; // 32,640

const SimParams = d.struct({
  viewProj: d.mat4x4f,
  step: d.u32,
  showGhost: d.u32,
  maxBirths: d.u32,
  chemotaxis: d.f32,
  sigmaNear: d.f32,
  sigmaFar: d.f32,
  repelR: d.f32,
  time: d.f32,
  invW: d.f32,
  invH: d.f32,
  // Packed weight offsets (u32)
  oDfW0: d.u32,
  oDfB0: d.u32,
  oDfW1: d.u32,
  oDfB1: d.u32,
  oDfW2: d.u32,
  oDfB2: d.u32,
  oNcaW0: d.u32,
  oNcaB0: d.u32,
  oNcaW1: d.u32,
  oNcaB1: d.u32,
  oNcaW2: d.u32,
  oNcaB2: d.u32,
  // fill_attract (0 = off); mirrors MitosisNCA.fill_*
  fillAttract: d.f32,
  fillK: d.u32,
  fillRho: d.f32,
  fillSigma: d.f32,
  fillGate: d.f32,
  // field mode (0 = fitted DNAField MLP, 1 = point cloud over the input points); mirrors PointCloudField
  fieldMode: d.u32,
  pcRadius: d.f32,
  pcWidth: d.f32,
  oPts: d.u32, // float offset of the xyz point list inside the weights buffer
});

const stepLayout = tgpu.bindGroupLayout({
  posIn: { storage: d.arrayOf(d.vec4f, N_SLOTS), access: 'readonly' }, // xyz + alive
  hIn: { storage: d.arrayOf(d.f32, N_SLOTS * CHANNELS), access: 'readonly' },
  posOut: { storage: d.arrayOf(d.vec4f, N_SLOTS), access: 'mutable' },
  hOut: { storage: d.arrayOf(d.f32, N_SLOTS * CHANNELS), access: 'mutable' },
  budOut: { storage: d.arrayOf(d.vec4f, BUD_LEN), access: 'mutable' }, // [0,N): divDir.xyz + divProb; [N,N+K): fill points
  budHOut: { storage: d.arrayOf(d.f32, N_SLOTS * CHANNELS), access: 'mutable' },
  dna: { storage: d.arrayOf(d.f32, DNA_DIM), access: 'readonly' },
  weights: { storage: d.arrayOf(d.f32), access: 'readonly' },
  params: { uniform: SimParams },
});

const mitosisLayout = tgpu.bindGroupLayout({
  posOut: { storage: d.arrayOf(d.vec4f, N_SLOTS), access: 'mutable' },
  hOut: { storage: d.arrayOf(d.f32, N_SLOTS * CHANNELS), access: 'mutable' },
  budOut: { storage: d.arrayOf(d.vec4f, BUD_LEN), access: 'readonly' },
  budHOut: { storage: d.arrayOf(d.f32, N_SLOTS * CHANNELS), access: 'readonly' },
  flash: { storage: d.arrayOf(d.f32, N_SLOTS), access: 'mutable' },
  params: { uniform: SimParams },
});

const renderLayout = tgpu.bindGroupLayout({
  pos: { storage: d.arrayOf(d.vec4f, N_SLOTS), access: 'readonly' },
  flash: { storage: d.arrayOf(d.f32, N_SLOTS), access: 'readonly' },
  target: { storage: d.arrayOf(d.vec4f, TARGET_PTS), access: 'readonly' },
  params: { uniform: SimParams },
});

const silu = tgpu.fn([d.f32], d.f32)((x) => {
  'use gpu';
  return x / (1.0 + std.exp(-x));
});

const sigmoid = tgpu.fn([d.f32], d.f32)((x) => {
  'use gpu';
  return 1.0 / (1.0 + std.exp(-x));
});

const evalDnaProbe = tgpu.fn([d.vec3f], d.f32)((coord) => {
  'use gpu';
  const p = stepLayout.$.params;
  if (p.fieldMode === d.u32(1)) {
    // PointCloudField: sigmoid((radius - min_j ||coord - pts_j||) / width) over the TARGET_PTS input points,
    // stored as xyz triples after the weights (the step pass is already at 8 storage buffers).
    let best = d.f32(1e30);
    for (let j = d.u32(0); j < TARGET_PTS; j++) {
      const o = p.oPts + j * 3;
      const dx = coord.x - stepLayout.$.weights[o];
      const dy = coord.y - stepLayout.$.weights[o + 1];
      const dz = coord.z - stepLayout.$.weights[o + 2];
      best = std.min(best, dx * dx + dy * dy + dz * dz);
    }
    return sigmoid((p.pcRadius - std.sqrt(best)) / p.pcWidth);
  }
  const inDim = d.u32(3 + DNA_DIM);
  const a1 = d.arrayOf(d.f32, DNA_H)();
  const a2 = d.arrayOf(d.f32, DNA_H)();

  for (let k = d.u32(0); k < DNA_H; k++) {
    const row = p.oDfW0 + k * inDim;
    let acc =
      stepLayout.$.weights[p.oDfB0 + k] +
      stepLayout.$.weights[row] * coord.x +
      stepLayout.$.weights[row + 1] * coord.y +
      stepLayout.$.weights[row + 2] * coord.z;
    for (let j = d.u32(0); j < DNA_DIM; j++) {
      acc += stepLayout.$.weights[row + 3 + j] * stepLayout.$.dna[j];
    }
    a1[k] = silu(acc);
  }
  for (let k = d.u32(0); k < DNA_H; k++) {
    const row = p.oDfW1 + k * DNA_H;
    let acc = stepLayout.$.weights[p.oDfB1 + k];
    for (let j = d.u32(0); j < DNA_H; j++) {
      acc += stepLayout.$.weights[row + j] * a1[j];
    }
    a2[k] = silu(acc);
  }
  let logit = stepLayout.$.weights[p.oDfB2];
  for (let j = d.u32(0); j < DNA_H; j++) {
    logit += stepLayout.$.weights[p.oDfW2 + j] * a2[j];
  }
  return sigmoid(logit);
});

/**
 * fill_attract pass 1: one thread per probe point. Draws a uniform point in [-1, 1]^3, evaluates the
 * fitted field there, and weights it by relu(occupancy - min(1, cell density / rho)), where density
 * is a sum of Gaussians (fillSigma) over living cells (MitosisNCA._fill_pull).
 */
export const fillPointsFn = tgpu.computeFn({
  workgroupSize: [64],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const k = gid.x;
  const p = stepLayout.$.params;
  if (k >= p.fillK) {
    return;
  }
  const key = pcg(p.step * d.u32(2654435761) + k * d.u32(40503) + d.u32(2246822519));
  const pt = d.vec3f(
    u01(key + d.u32(1)) * 2.0 - 1.0,
    u01(key + d.u32(2)) * 2.0 - 1.0,
    u01(key + d.u32(3)) * 2.0 - 1.0,
  );
  const occ = evalDnaProbe(pt);
  const inv2 = 1.0 / (2.0 * p.fillSigma * p.fillSigma);
  let dens = d.f32(0.0);
  for (let j = d.u32(0); j < N_SLOTS; j++) {
    const c = stepLayout.$.posIn[j];
    if (c.w < 0.5) continue;
    const dv = d.vec3f(pt.x - c.x, pt.y - c.y, pt.z - c.z);
    dens += std.exp(-(dv.x * dv.x + dv.y * dv.y + dv.z * dv.z) * inv2);
  }
  const weight = std.max(occ - std.min(dens / p.fillRho, 1.0), 0.0);
  stepLayout.$.budOut[N_SLOTS + k] = d.vec4f(pt.x, pt.y, pt.z, weight);
});

export const stepCellsFn = tgpu.computeFn({
  workgroupSize: [64],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  const i = gid.x;
  if (i >= N_SLOTS) {
    return;
  }
  const p = stepLayout.$.params;
  const selfP = stepLayout.$.posIn[i];
  const base = i * CHANNELS;

  if (selfP.w < 0.5) {
    stepLayout.$.posOut[i] = d.vec4f(0.0);
    stepLayout.$.budOut[i] = d.vec4f(0.0, 0.0, 0.0, -1.0);
    for (let c = d.u32(0); c < CHANNELS; c++) {
      stepLayout.$.hOut[base + c] = 0.0;
    }
    return;
  }

  const inv2Near = 1.0 / (2.0 * p.sigmaNear * p.sigmaNear);
  const inv2Far = 1.0 / (2.0 * p.sigmaFar * p.sigmaFar);

  let wsNear = d.f32(0.0);
  let wsFar = d.f32(0.0);
  let fRep = d.vec3f(0.0);
  let hoxAcc = d.vec3f(0.0);

  const mNear = d.arrayOf(d.f32, CHANNELS)();
  const mFar = d.arrayOf(d.f32, CHANNELS)();
  const gNx = d.arrayOf(d.f32, CHANNELS)();
  const gNy = d.arrayOf(d.f32, CHANNELS)();
  const gNz = d.arrayOf(d.f32, CHANNELS)();
  const gFx = d.arrayOf(d.f32, CHANNELS)();
  const gFy = d.arrayOf(d.f32, CHANNELS)();
  const gFz = d.arrayOf(d.f32, CHANNELS)();

  for (let j = d.u32(0); j < N_SLOTS; j++) {
    if (j === i) continue;
    const nb = stepLayout.$.posIn[j];
    if (nb.w < 0.5) continue;

    const r = d.vec3f(nb.x - selfP.x, nb.y - selfP.y, nb.z - selfP.z);
    const d2 = r.x * r.x + r.y * r.y + r.z * r.z;
    const dist = std.sqrt(d2 + 1e-6);
    const invD = 1.0 / (dist + 1e-4);
    const dir = d.vec3f(r.x * invD, r.y * invD, r.z * invD);

    const wn = std.exp(-d2 * inv2Near);
    const wf = std.exp(-d2 * inv2Far);
    wsNear += wn;
    wsFar += wf;

    const jb = j * CHANNELS;
    hoxAcc = d.vec3f(
      hoxAcc.x + wn * (stepLayout.$.hIn[jb] - r.x),
      hoxAcc.y + wn * (stepLayout.$.hIn[jb + 1] - r.y),
      hoxAcc.z + wn * (stepLayout.$.hIn[jb + 2] - r.z),
    );

    if (dist < p.repelR) {
      const mag = p.repelR - dist;
      fRep = d.vec3f(fRep.x - dir.x * mag, fRep.y - dir.y * mag, fRep.z - dir.z * mag);
    }

    for (let c = d.u32(0); c < CHANNELS; c++) {
      const hj = stepLayout.$.hIn[jb + c];
      mNear[c] += wn * hj;
      mFar[c] += wf * hj;
      gNx[c] += wn * dir.x * hj;
      gNy[c] += wn * dir.y * hj;
      gNz[c] += wn * dir.z * hj;
      gFx[c] += wf * dir.x * hj;
      gFy[c] += wf * dir.y * hj;
      gFz[c] += wf * dir.z * hj;
    }
  }

  const invNear = 1.0 / (wsNear + 0.25);
  const invFar = 1.0 / (wsFar + 0.25);
  const selfCoord = d.vec3f(
    stepLayout.$.hIn[base],
    stepLayout.$.hIn[base + 1],
    stepLayout.$.hIn[base + 2],
  );
  const nbCoord = d.vec3f(
    hoxAcc.x / (wsNear + 1e-4),
    hoxAcc.y / (wsNear + 1e-4),
    hoxAcc.z / (wsNear + 1e-4),
  );
  let localCoord = d.vec3f(selfCoord);
  if (wsNear > 1e-3) {
    localCoord = d.vec3f(
      0.5 * (selfCoord.x + nbCoord.x),
      0.5 * (selfCoord.y + nbCoord.y),
      0.5 * (selfCoord.z + nbCoord.z),
    );
  }

  // Build 204-float perception vector matching PyTorch MitosisNCA
  const z = d.arrayOf(d.f32, NCA_IN)();
  for (let c = d.u32(0); c < CHANNELS; c++) {
    z[c] = stepLayout.$.hIn[base + c];
    z[16 + c] = mNear[c] * invNear;
    z[32 + c] = mFar[c] * invFar;
    z[48 + c] = gNx[c] * invNear;
    z[64 + c] = gNy[c] * invNear;
    z[80 + c] = gNz[c] * invNear;
    z[96 + c] = gFx[c] * invFar;
    z[112 + c] = gFy[c] * invFar;
    z[128 + c] = gFz[c] * invFar;
  }
  z[144] = std.log(1.0 + wsNear);
  z[145] = std.log(1.0 + wsFar);
  z[146] = localCoord.x;
  z[147] = localCoord.y;
  z[148] = localCoord.z;

  // 7-point local 3D DNA stencil at local Hox coordinate
  const pd = d.f32(0.14);
  z[149] = evalDnaProbe(localCoord);
  z[150] = evalDnaProbe(d.vec3f(localCoord.x + pd, localCoord.y, localCoord.z));
  z[151] = evalDnaProbe(d.vec3f(localCoord.x - pd, localCoord.y, localCoord.z));
  z[152] = evalDnaProbe(d.vec3f(localCoord.x, localCoord.y + pd, localCoord.z));
  z[153] = evalDnaProbe(d.vec3f(localCoord.x, localCoord.y - pd, localCoord.z));
  z[154] = evalDnaProbe(d.vec3f(localCoord.x, localCoord.y, localCoord.z + pd));
  z[155] = evalDnaProbe(d.vec3f(localCoord.x, localCoord.y, localCoord.z - pd));
  for (let j = d.u32(0); j < DNA_DIM; j++) {
    z[156 + j] = stepLayout.$.dna[j];
  }

  // Shared 3-layer cell MLP: 204 -> 128 -> 128 -> 39
  const h1 = d.arrayOf(d.f32, HIDDEN)();
  const h2 = d.arrayOf(d.f32, HIDDEN)();
  for (let k = d.u32(0); k < HIDDEN; k++) {
    const row = p.oNcaW0 + k * NCA_IN;
    let acc = stepLayout.$.weights[p.oNcaB0 + k];
    for (let j = d.u32(0); j < NCA_IN; j++) {
      acc += stepLayout.$.weights[row + j] * z[j];
    }
    h1[k] = silu(acc);
  }
  for (let k = d.u32(0); k < HIDDEN; k++) {
    const row = p.oNcaW1 + k * HIDDEN;
    let acc = stepLayout.$.weights[p.oNcaB1 + k];
    for (let j = d.u32(0); j < HIDDEN; j++) {
      acc += stepLayout.$.weights[row + j] * h1[j];
    }
    h2[k] = silu(acc);
  }

  const out = d.arrayOf(d.f32, NCA_OUT)();
  for (let k = d.u32(0); k < NCA_OUT; k++) {
    const row = p.oNcaW2 + k * HIDDEN;
    let acc = stepLayout.$.weights[p.oNcaB2 + k];
    for (let j = d.u32(0); j < HIDDEN; j++) {
      acc += stepLayout.$.weights[row + j] * h2[j];
    }
    out[k] = acc;
  }

  const dpos = d.vec3f(
    0.08 * std.tanh(out[16]),
    0.08 * std.tanh(out[17]),
    0.08 * std.tanh(out[18]),
  );
  const softWall = d.vec3f(
    -0.25 * std.max(std.abs(selfP.x) - 1.2, 0.0) * std.sign(selfP.x),
    -0.25 * std.max(std.abs(selfP.y) - 1.2, 0.0) * std.sign(selfP.y),
    -0.25 * std.max(std.abs(selfP.z) - 1.2, 0.0) * std.sign(selfP.z),
  );
  // Chemotaxis: drift up the DNAField occupancy gradient (matches MitosisNCA.chemotaxis)
  const chemoK = p.chemotaxis * (1.0 - z[149]);
  // fill_attract: mean over probe points of weight * unit vector to the point (opt-in)
  let pull = d.vec3f(0.0);
  if (p.fillAttract > 0.0) {
    for (let k = d.u32(0); k < p.fillK; k++) {
      const fp = stepLayout.$.budOut[N_SLOTS + k];
      if (fp.w <= 0.0) continue;
      const dv = d.vec3f(fp.x - selfP.x, fp.y - selfP.y, fp.z - selfP.z);
      const invLen = 1.0 / (std.sqrt(dv.x * dv.x + dv.y * dv.y + dv.z * dv.z) + 1e-3);
      pull = d.vec3f(
        pull.x + fp.w * dv.x * invLen,
        pull.y + fp.w * dv.y * invLen,
        pull.z + fp.w * dv.z * invLen,
      );
    }
    const pullK = (p.fillAttract * (1.0 - p.fillGate * z[149])) / d.f32(p.fillK);
    pull = d.vec3f(pull.x * pullK, pull.y * pullK, pull.z * pullK);
  }
  const disp = d.vec3f(
    dpos.x + 0.28 * fRep.x + softWall.x + chemoK * (z[150] - z[151]) + pull.x,
    dpos.y + 0.28 * fRep.y + softWall.y + chemoK * (z[152] - z[153]) + pull.y,
    dpos.z + 0.28 * fRep.z + softWall.z + chemoK * (z[154] - z[155]) + pull.z,
  );
  stepLayout.$.posOut[i] = d.vec4f(selfP.x + disp.x, selfP.y + disp.y, selfP.z + disp.z, 1.0);

  stepLayout.$.hOut[base] = localCoord.x + disp.x;
  stepLayout.$.hOut[base + 1] = localCoord.y + disp.y;
  stepLayout.$.hOut[base + 2] = localCoord.z + disp.z;
  for (let c = d.u32(3); c < CHANNELS; c++) {
    const dh = 0.4 * std.tanh(out[c]);
    stepLayout.$.hOut[base + c] = stepLayout.$.hIn[base + c] * 0.86 + dh;
  }

  const divProb = sigmoid(out[19]);
  const rawDir = d.vec3f(out[20] + 1e-4, out[21] + 1e-4, out[22] + 1e-4);
  const dLen = std.max(std.length(rawDir), 1e-4);
  stepLayout.$.budOut[i] = d.vec4f(rawDir.x / dLen, rawDir.y / dLen, rawDir.z / dLen, divProb);

  for (let c = d.u32(0); c < CHANNELS; c++) {
    stepLayout.$.budHOut[base + c] = 0.35 * std.tanh(out[23 + c]);
  }
});

/** Single-thread mitosis scheduler on GPU: spawns top dividing parents into dormant slots. */
export const mitosisPassFn = tgpu.computeFn({
  workgroupSize: [1],
  in: { gid: d.builtin.globalInvocationId },
})(({ gid }) => {
  'use gpu';
  if (gid.x !== 0) return;
  const p = mitosisLayout.$.params;

  // Decay birth-glow flash on existing cells
  for (let i = d.u32(0); i < N_SLOTS; i++) {
    mitosisLayout.$.flash[i] = mitosisLayout.$.flash[i] * 0.92;
  }

  // Up to maxBirths divisions per tick: greedily pick highest divProb > 0.5
  const used = d.arrayOf(d.u32, N_SLOTS)();
  for (let b = d.u32(0); b < p.maxBirths; b++) {
    let bestP = d.u32(999);
    let bestProb = d.f32(0.5);
    let freeC = d.u32(999);

    for (let i = d.u32(0); i < N_SLOTS; i++) {
      const alive = mitosisLayout.$.posOut[i].w;
      if (alive < 0.5) {
        if (freeC === 999) freeC = i;
      } else if (used[i] === 0) {
        const pr = mitosisLayout.$.budOut[i].w;
        if (pr > bestProb) {
          bestProb = pr;
          bestP = i;
        }
      }
    }

    if (bestP === 999 || freeC === 999) {
      break;
    }
    used[bestP] = 1;
    const parPos = mitosisLayout.$.posOut[bestP];
    const dir = mitosisLayout.$.budOut[bestP];
    const off = d.vec3f(dir.x * 0.095, dir.y * 0.095, dir.z * 0.095);
    mitosisLayout.$.posOut[freeC] = d.vec4f(
      parPos.x + off.x,
      parPos.y + off.y,
      parPos.z + off.z,
      1.0,
    );

    const pb = bestP * CHANNELS;
    const cb = freeC * CHANNELS;
    mitosisLayout.$.hOut[cb] = mitosisLayout.$.hOut[pb] + off.x;
    mitosisLayout.$.hOut[cb + 1] = mitosisLayout.$.hOut[pb + 1] + off.y;
    mitosisLayout.$.hOut[cb + 2] = mitosisLayout.$.hOut[pb + 2] + off.z;
    for (let c = d.u32(3); c < CHANNELS; c++) {
      mitosisLayout.$.hOut[cb + c] = mitosisLayout.$.hOut[pb + c] + mitosisLayout.$.budHOut[pb + c];
    }
    mitosisLayout.$.flash[freeC] = 1.0;
    mitosisLayout.$.flash[bestP] = std.max(mitosisLayout.$.flash[bestP], 0.55);
  }
});

// --- Dark-Field 3D Render Shaders ---

const QUAD_U = [0.0, 1.0, 0.0, 0.0, 1.0, 1.0];
const QUAD_V = [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0];
const DISC_X = [-1.0, 1.0, -1.0, -1.0, 1.0, 1.0];
const DISC_Y = [-1.0, -1.0, 1.0, 1.0, -1.0, 1.0];

// Organic tissue links between adjacent living cells (1 GPU instanced call over all pairs)
export const linkVertFn = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex, iid: d.builtin.instanceIndex },
  out: { pos: d.builtin.position, color: d.vec4f, vCoord: d.f32 },
})(({ vid, iid }) => {
  'use gpu';
  // Decode triangular pair index iid -> (u, v) with 0 <= u < v < 256
  const fi = d.f32(iid);
  const v = d.u32(std.floor(0.5 * (1.0 + std.sqrt(1.0 + 8.0 * fi))));
  const u = iid - (v * (v - 1)) / 2;

  const pa = renderLayout.$.pos[u];
  const pb = renderLayout.$.pos[v];
  if (pa.w < 0.5 || pb.w < 0.5) {
    return { pos: d.vec4f(2.0, 2.0, 0.0, 1.0), color: d.vec4f(0.0), vCoord: 0.0 };
  }
  const dist = std.length(d.vec3f(pb.x - pa.x, pb.y - pa.y, pb.z - pa.z));
  if (dist > 0.25) {
    return { pos: d.vec4f(2.0, 2.0, 0.0, 1.0), color: d.vec4f(0.0), vCoord: 0.0 };
  }

  const p = renderLayout.$.params;
  const clipA = std.mul(p.viewProj, d.vec4f(pa.xyz, 1.0));
  const clipB = std.mul(p.viewProj, d.vec4f(pb.xyz, 1.0));
  if (clipA.w <= 0.1 || clipB.w <= 0.1) {
    return { pos: d.vec4f(2.0, 2.0, 0.0, 1.0), color: d.vec4f(0.0), vCoord: 0.0 };
  }
  const ndcA = d.vec2f(clipA.x / clipA.w, clipA.y / clipA.w);
  const ndcB = d.vec2f(clipB.x / clipB.w, clipB.y / clipB.w);
  const zAvg = 0.5 * (clipA.z / clipA.w + clipB.z / clipB.w);
  const depthFade = std.clamp(1.2 - (zAvg - 0.5) * 1.35, 0.24, 1.0);

  const dirPx = d.vec2f((ndcB.x - ndcA.x) / p.invW, (ndcB.y - ndcA.y) / p.invH);
  const len = std.max(std.length(dirPx), 1e-4);
  const normPx = d.vec2f(-dirPx.y / len, dirPx.x / len);

  const proximity = 1.0 - dist / 0.25;
  const fresh = std.max(renderLayout.$.flash[u], renderLayout.$.flash[v]);
  const widthPx = 1.2 + proximity * 2.8 + fresh * 2.2;

  const uArr = d.arrayOf(d.f32, 6)(QUAD_U);
  const vArr = d.arrayOf(d.f32, 6)(QUAD_V);
  const uc = uArr[vid];
  const vc = vArr[vid];

  const center = std.mix(ndcA, ndcB, uc);
  const offset = d.vec2f(normPx.x * vc * widthPx * p.invW, normPx.y * vc * widthPx * p.invH);

  const baseCol = std.mix(d.vec3f(0.95, 0.72, 0.25), d.vec3f(0.24, 0.94, 0.86), fresh);
  const alpha = proximity * (0.26 + 0.55 * fresh) * depthFade;

  return {
    pos: d.vec4f(center.x + offset.x, center.y + offset.y, 0.0, 1.0),
    color: d.vec4f(baseCol, alpha),
    vCoord: vc,
  };
});

export const linkFragFn = tgpu.fragmentFn({
  in: { color: d.vec4f, vCoord: d.f32 },
  out: d.vec4f,
})(({ color, vCoord }) => {
  'use gpu';
  const soft = std.exp(-vCoord * vCoord * 3.8);
  const a = color.w * soft;
  return d.vec4f(std.mul(color.xyz, a), a);
});

export const cellVertFn = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex, iid: d.builtin.instanceIndex },
  out: { pos: d.builtin.position, uv: d.vec2f, fill: d.vec3f, alpha: d.f32, fresh: d.f32 },
})(({ vid, iid }) => {
  'use gpu';
  const p = renderLayout.$.params;
  const cell = renderLayout.$.pos[iid];
  if (cell.w < 0.5) {
    return {
      pos: d.vec4f(2.0, 2.0, 0.0, 1.0),
      uv: d.vec2f(0.0),
      fill: d.vec3f(0.0),
      alpha: 0.0,
      fresh: 0.0,
    };
  }
  const clip = std.mul(p.viewProj, d.vec4f(cell.xyz, 1.0));
  if (clip.w <= 0.1) {
    return {
      pos: d.vec4f(2.0, 2.0, 0.0, 1.0),
      uv: d.vec2f(0.0),
      fill: d.vec3f(0.0),
      alpha: 0.0,
      fresh: 0.0,
    };
  }
  const ndc = d.vec2f(clip.x / clip.w, clip.y / clip.w);
  const zNdc = clip.z / clip.w;
  const depthFade = std.clamp(1.22 - (zNdc - 0.5) * 1.35, 0.28, 1.0);
  const fresh = renderLayout.$.flash[iid];

  const fill = std.mix(d.vec3f(0.96, 0.76, 0.34), d.vec3f(0.22, 0.96, 0.85), fresh);
  const radiusPx = (6.8 + 4.8 * fresh) * (2.2 / std.max(clip.w, 0.8));

  const dxArr = d.arrayOf(d.f32, 6)(DISC_X);
  const dyArr = d.arrayOf(d.f32, 6)(DISC_Y);
  const ux = dxArr[vid];
  const uy = dyArr[vid];

  return {
    pos: d.vec4f(
      ndc.x + ux * radiusPx * p.invW * 2.0,
      ndc.y + uy * radiusPx * p.invH * 2.0,
      0.0,
      1.0,
    ),
    uv: d.vec2f(ux, uy),
    fill,
    alpha: 0.92 * depthFade,
    fresh,
  };
});

export const cellFragFn = tgpu.fragmentFn({
  in: { uv: d.vec2f, fill: d.vec3f, alpha: d.f32, fresh: d.f32 },
  out: d.vec4f,
})(({ uv, fill, alpha, fresh }) => {
  'use gpu';
  const r = std.length(uv);
  if (r > 1.0) return d.vec4f(0.0);
  const aura = std.exp(-r * r * 4.2) * (0.35 + 0.55 * fresh);
  const core = 1.0 - std.smoothstep(0.45, 0.72, r);
  const col = std.mix(fill, d.vec3f(1.0, 0.99, 0.95), core * 0.45);
  const a = std.clamp((aura + core * 0.92) * alpha, 0.0, 1.0);
  return d.vec4f(std.mul(col, a), a);
});

export const ghostVertFn = tgpu.vertexFn({
  in: { vid: d.builtin.vertexIndex, iid: d.builtin.instanceIndex },
  out: { pos: d.builtin.position, uv: d.vec2f, alpha: d.f32 },
})(({ vid, iid }) => {
  'use gpu';
  const p = renderLayout.$.params;
  if (p.showGhost === 0) {
    return { pos: d.vec4f(2.0, 2.0, 0.0, 1.0), uv: d.vec2f(0.0), alpha: 0.0 };
  }
  const pt = renderLayout.$.target[iid];
  const clip = std.mul(p.viewProj, d.vec4f(pt.xyz, 1.0));
  if (clip.w <= 0.1) {
    return { pos: d.vec4f(2.0, 2.0, 0.0, 1.0), uv: d.vec2f(0.0), alpha: 0.0 };
  }
  const ndc = d.vec2f(clip.x / clip.w, clip.y / clip.w);
  const radPx = 2.4;
  const dxArr = d.arrayOf(d.f32, 6)(DISC_X);
  const dyArr = d.arrayOf(d.f32, 6)(DISC_Y);
  return {
    pos: d.vec4f(
      ndc.x + dxArr[vid] * radPx * p.invW * 2.0,
      ndc.y + dyArr[vid] * radPx * p.invH * 2.0,
      0.0,
      1.0,
    ),
    uv: d.vec2f(dxArr[vid], dyArr[vid]),
    alpha: 0.22,
  };
});

export const ghostFragFn = tgpu.fragmentFn({
  in: { uv: d.vec2f, alpha: d.f32 },
  out: d.vec4f,
})(({ uv, alpha }) => {
  'use gpu';
  const r = std.length(uv);
  const a = (1.0 - std.smoothstep(0.6, 1.0, r)) * alpha;
  return d.vec4f(a, a, a, a);
});

// --- 3D Camera & Projection ---

function computeViewProj(yaw: number, pitch: number, dist: number, aspect: number): Float32Array {
  const cp = Math.cos(pitch);
  const sp = Math.sin(pitch);
  const sy = Math.sin(yaw);
  const cy = Math.cos(yaw);
  const ex = dist * cp * sy;
  const ey = dist * sp;
  const ez = dist * cp * cy;

  let fx = -ex;
  let fy = -ey;
  let fz = -ez;
  const fl = Math.hypot(fx, fy, fz) + 1e-6;
  fx /= fl;
  fy /= fl;
  fz /= fl;

  let rx = -fz;
  let rz = fx;
  const rl = Math.hypot(rx, rz) + 1e-6;
  rx /= rl;
  rz /= rl;

  const ux = -rz * fy;
  const uy = rz * fx - rx * fz;
  const uz = rx * fy;

  const f = 1 / Math.tan((42 * Math.PI) / 360);
  const near = 0.1;
  const far = 20.0;
  const nf = 1 / (near - far);

  const v03 = -(rx * ex + rz * ez);
  const v13 = -(ux * ex + uy * ey + uz * ez);
  const v23 = fx * ex + fy * ey + fz * ez;

  const p00 = f / Math.max(0.2, aspect);
  const p11 = f;
  const p22 = far * nf;
  const p23 = far * near * nf;

  return new Float32Array([
    p00 * rx, p11 * ux, p22 * -fx, fx,
    0, p11 * uy, p22 * -fy, fy,
    p00 * rz, p11 * uz, p22 * -fz, fz,
    p00 * v03, p11 * v13, p22 * v23 + p23, -v23,
  ]);
}

function projectPoint(
  m: Float32Array,
  x: number,
  y: number,
  z: number,
  width: number,
  height: number,
): { sx: number; sy: number } {
  const cx = m[0] * x + m[4] * y + m[8] * z + m[12];
  const cy = m[1] * x + m[5] * y + m[9] * z + m[13];
  const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
  const invW = 1 / Math.max(cw, 1e-4);
  return {
    sx: (cx * invW * 0.5 + 0.5) * width,
    sy: (0.5 - cy * invW * 0.5) * height,
  };
}

export interface MitosisTelemetry {
  label: string;
  step: number;
  aliveCount: number;
  dnaGen: number;
  dnaTotalGens: number;
  dnaLoss: number;
  dnaPreview: number[]; // first 24 DNA bars for live barcode
  tuning: boolean;
  /** 'fit' = per-mesh fitted DNAField genome; 'points' = point-cloud field over the input points. */
  fieldMode: 'fit' | 'points';
}

export interface MitosisSim3D {
  setPlaying(playing: boolean): void;
  setSpeed(stepsPerSec: number): void;
  setShowGhost(show: boolean): void;
  stepOnce(): void;
  growFromOneSeed(): void;
  orbitBy(dYaw: number, dPitch: number): void;
  zoomBy(delta: number): void;
  resetCamera(): void;
  amputateBrush(px: number, py: number, radiusPx: number, width: number, height: number): number;
  /** Latest read-back cell slots (xyz + alive), ~12 Hz behind the GPU. */
  getCells(): Float32Array;
  /** The 256 points of the current shape (encoder input and, in points mode, the field). */
  getTargetPoints(): Float32Array;
  loadShapeAndTune(shape: TargetShape3D, adamSteps?: number): Promise<void>;
  refineDnaMore(extraSteps?: number): Promise<void>;
  destroy(): void;
}

export async function createMitosisSim3D(
  canvas: HTMLCanvasElement,
  onTelemetry: (t: MitosisTelemetry) => void,
  initialShape?: TargetShape3D,
): Promise<MitosisSim3D> {
  if (!navigator.gpu) {
    throw new Error('WebGPU is not available in this browser.');
  }

  const [manifestRes, binRes] = await Promise.all([
    fetch('/weights.json'),
    fetch('/weights.bin'),
  ]);
  if (!manifestRes.ok || !binRes.ok) {
    throw new Error('Missing /weights.bin — run scripts/export_web.py first.');
  }
  const manifest = (await manifestRes.json()) as WeightsManifest;
  const weightsArr = new Float32Array(await binRes.arrayBuffer());

  const root = await tgpu.init();
  const surf = web.surface(root, canvas, { alphaMode: 'premultiplied' });
  const fmt = navigator.gpu.getPreferredCanvasFormat();

  const posBuf = [
    root.createBuffer(d.arrayOf(d.vec4f, N_SLOTS)).$usage('storage'),
    root.createBuffer(d.arrayOf(d.vec4f, N_SLOTS)).$usage('storage'),
  ] as const;
  const hBuf = [
    root.createBuffer(d.arrayOf(d.f32, N_SLOTS * CHANNELS)).$usage('storage'),
    root.createBuffer(d.arrayOf(d.f32, N_SLOTS * CHANNELS)).$usage('storage'),
  ] as const;
  const budBuf = root.createBuffer(d.arrayOf(d.vec4f, BUD_LEN)).$usage('storage');
  const budHBuf = root.createBuffer(d.arrayOf(d.f32, N_SLOTS * CHANNELS)).$usage('storage');
  const flashBuf = root.createBuffer(d.arrayOf(d.f32, N_SLOTS)).$usage('storage');
  const dnaBuf = root.createBuffer(d.arrayOf(d.f32, DNA_DIM)).$usage('storage');
  const targetBuf = root.createBuffer(d.arrayOf(d.vec4f, TARGET_PTS)).$usage('storage');
  const pointsMode = manifest.field_mode === 'points';
  // Points mode appends the TARGET_PTS input points (xyz) after the weights; fit mode is unchanged.
  const ptsOffset = weightsArr.length;
  const weightsBuf = root
    .createBuffer(d.arrayOf(d.f32, ptsOffset + (pointsMode ? TARGET_PTS * 3 : 0)))
    .$usage('storage');
  const paramsUni = root.createUniform(SimParams);

  root.device.queue.writeBuffer(root.unwrap(weightsBuf), 0, weightsArr);
  const genome = pointsMode
    ? null
    : createGpuGenomeTrainer(root, weightsBuf, dnaBuf, manifest, targetBuf);

  const stepPipeline = root.createComputePipeline({ compute: stepCellsFn });
  const fillPipeline = root.createComputePipeline({ compute: fillPointsFn });
  const mitosisPipeline = root.createComputePipeline({ compute: mitosisPassFn });

  const glowBlend: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  };
  const alphaBlend: GPUBlendState = {
    color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
    alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  };

  const ghostPipeline = root.createRenderPipeline({
    vertex: ghostVertFn,
    fragment: ghostFragFn,
    targets: { format: fmt, blend: alphaBlend },
  });
  const linkPipeline = root.createRenderPipeline({
    vertex: linkVertFn,
    fragment: linkFragFn,
    targets: { format: fmt, blend: glowBlend },
  });
  const cellPipeline = root.createRenderPipeline({
    vertex: cellVertFn,
    fragment: cellFragFn,
    targets: { format: fmt, blend: alphaBlend },
  });

  const stepGroups = [0, 1].map((cur) =>
    root.createBindGroup(stepLayout, {
      posIn: posBuf[cur],
      hIn: hBuf[cur],
      posOut: posBuf[1 - cur],
      hOut: hBuf[1 - cur],
      budOut: budBuf,
      budHOut: budHBuf,
      dna: dnaBuf,
      weights: weightsBuf,
      params: paramsUni,
    }),
  );
  const mitosisGroups = [0, 1].map((cur) =>
    root.createBindGroup(mitosisLayout, {
      posOut: posBuf[1 - cur],
      hOut: hBuf[1 - cur],
      budOut: budBuf,
      budHOut: budHBuf,
      flash: flashBuf,
      params: paramsUni,
    }),
  );
  const renderGroups = [0, 1].map((cur) =>
    root.createBindGroup(renderLayout, {
      pos: posBuf[cur],
      flash: flashBuf,
      target: targetBuf,
      params: paramsUni,
    }),
  );

  let shape: TargetShape3D = initialShape ?? makeStarfish3D();
  let currentDna = new Float32Array(DNA_DIM);
  let latestPos = new Float32Array(N_SLOTS * 4);
  let cur = 0;
  let step = 0;
  let aliveCount = 1;
  let showGhost = false;
  let pendingSteps = 0;
  let tuning = false;
  let dnaGen = 0;
  let dnaTotalGens = 600;
  let dnaLoss = 0;
  let tuneToken = 0;
  let tuneResolve: (() => void) | null = null;

  let yaw = 0.55;
  let pitch = 0.28;
  let dist = 2.6;
  let targetYaw = yaw;
  let targetPitch = pitch;
  let targetDist = dist;
  let viewProjMat = computeViewProj(yaw, pitch, dist, 1.6);

  const posProbe = readback.create(root, posBuf[0], {
    hz: 12,
    bytes: true,
    decode: (bytes) => new Float32Array(bytes.slice(0)),
  });

  const lossProbe = genome
    ? readback.create(root, genome.lossBuf, {
        hz: 8,
        bytes: true,
        decode: (bytes) => new Float32Array(bytes.slice(0))[0],
      })
    : null;
  const dnaProbe = genome
    ? readback.create(root, dnaBuf, {
        hz: 8,
        bytes: true,
        decode: (bytes) => new Float32Array(bytes.slice(0)),
      })
    : null;

  function emitTelemetry() {
    onTelemetry({
      label: shape.label,
      step,
      aliveCount,
      dnaGen,
      dnaTotalGens,
      dnaLoss,
      dnaPreview: Array.from(currentDna.subarray(0, 24)),
      tuning,
      fieldMode: pointsMode ? 'points' : 'fit',
    });
  }

  const fillAttract = manifest.fill_attract ?? 0;
  const fillK = Math.min(FILL_K_MAX, Math.max(1, Math.round(manifest.fill_k ?? 32)));
  const fillOn = fillAttract > 0;

  function writeUniforms(timeSec: number) {
    const w = Math.max(1, surf.width);
    const h = Math.max(1, surf.height);
    viewProjMat = computeViewProj(yaw, pitch, dist, w / h);
    const m = viewProjMat;
    const o = manifest.offsets;
    paramsUni.write({
      viewProj: d.mat4x4f(
        m[0], m[1], m[2], m[3],
        m[4], m[5], m[6], m[7],
        m[8], m[9], m[10], m[11],
        m[12], m[13], m[14], m[15],
      ),
      step,
      showGhost: showGhost ? 1 : 0,
      maxBirths: 12,
      chemotaxis: manifest.chemotaxis ?? 0,
      sigmaNear: manifest.sigma_near,
      sigmaFar: manifest.sigma_far,
      repelR: manifest.repel_r,
      time: timeSec,
      invW: 1 / w,
      invH: 1 / h,
      oDfW0: o['dna_field.net.0.weight'],
      oDfB0: o['dna_field.net.0.bias'],
      oDfW1: o['dna_field.net.2.weight'],
      oDfB1: o['dna_field.net.2.bias'],
      oDfW2: o['dna_field.net.4.weight'],
      oDfB2: o['dna_field.net.4.bias'],
      oNcaW0: o['nca.cell_mlp.0.weight'],
      oNcaB0: o['nca.cell_mlp.0.bias'],
      oNcaW1: o['nca.cell_mlp.2.weight'],
      oNcaB1: o['nca.cell_mlp.2.bias'],
      oNcaW2: o['nca.cell_mlp.4.weight'],
      oNcaB2: o['nca.cell_mlp.4.bias'],
      fillAttract,
      fillK,
      fillRho: manifest.fill_rho ?? 3.0,
      fillSigma: manifest.fill_sigma ?? 0.12,
      fillGate: manifest.fill_gate ?? 0.0,
      fieldMode: pointsMode ? 1 : 0,
      pcRadius: manifest.pc_radius ?? 0.095,
      pcWidth: manifest.pc_width ?? 0.05,
      oPts: ptsOffset,
    });
  }

  function seedOneCell() {
    cur = 0;
    step = 0;
    aliveCount = 1;
    const posInit = new Float32Array(N_SLOTS * 4);
    posInit[3] = 1.0; // slot 0 alive at (0, 0, 0)
    const hInit = new Float32Array(N_SLOTS * CHANNELS);
    hInit[3] = 1.0; // seed marker in channel dim=3, local Hox coord (0, 0, 0) in channels 0..2
    const flashInit = new Float32Array(N_SLOTS);
    flashInit[0] = 1.0;
    latestPos.set(posInit);

    const q = root.device.queue;
    q.writeBuffer(root.unwrap(posBuf[0]), 0, posInit);
    q.writeBuffer(root.unwrap(posBuf[1]), 0, posInit);
    q.writeBuffer(root.unwrap(hBuf[0]), 0, hInit);
    q.writeBuffer(root.unwrap(hBuf[1]), 0, hInit);
    q.writeBuffer(root.unwrap(flashBuf), 0, flashInit);
    posProbe.reset();
    emitTelemetry();
  }

  function uploadTargetGhost(s: TargetShape3D) {
    shape = s;
    const tgt4 = new Float32Array(TARGET_PTS * 4);
    for (let i = 0; i < TARGET_PTS; i++) {
      tgt4[i * 4] = s.pts[i * 3];
      tgt4[i * 4 + 1] = s.pts[i * 3 + 1];
      tgt4[i * 4 + 2] = s.pts[i * 3 + 2];
      tgt4[i * 4 + 3] = 1.0;
    }
    root.device.queue.writeBuffer(root.unwrap(targetBuf), 0, tgt4);
    if (pointsMode) {
      // The same TARGET_PTS points feed the encoder (DNA) and the point-cloud field.
      root.device.queue.writeBuffer(
        root.unwrap(weightsBuf),
        ptsOffset * 4,
        new Float32Array(s.pts.subarray(0, TARGET_PTS * 3)),
      );
    }
  }

  /** Fine-tune the DNAField weights + DNA by Adam on the GPU, spread over frames. */
  function tuneShape(s: TargetShape3D, adamSteps = 600, fromCurrent = false): Promise<void> {
    const myToken = ++tuneToken;
    tuneResolve?.();
    uploadTargetGhost(s);
    if (pointsMode) {
      // No genome fit: the field is the point cloud itself, so growth starts immediately.
      if (!fromCurrent) {
        currentDna.set(runShapeEncoder(s.pts, weightsArr, manifest.offsets));
        root.device.queue.writeBuffer(root.unwrap(dnaBuf), 0, currentDna);
        seedOneCell();
      }
      tuning = false;
      emitTelemetry();
      return Promise.resolve();
    }
    if (fromCurrent) {
      dnaTotalGens = dnaGen + adamSteps;
    } else {
      currentDna.set(runShapeEncoder(s.pts, weightsArr, manifest.offsets));
      root.device.queue.writeBuffer(root.unwrap(dnaBuf), 0, currentDna);
      genome?.reset();
      seedOneCell();
      dnaGen = 0;
      dnaTotalGens = adamSteps;
    }
    tuning = true;
    emitTelemetry();
    return new Promise<void>((resolve) => {
      tuneResolve = () => {
        if (myToken === tuneToken) tuning = false;
        resolve();
      };
    });
  }

  const simClock = clock.fixedStep({ step: 1 / 12, maxSteps: 2 });

  const loop = frames.create(root, (frame) => {
    const damp = 1 - Math.exp(-frame.dt * 14);
    yaw += (targetYaw - yaw) * damp;
    pitch += (targetPitch - pitch) * damp;
    dist += (targetDist - dist) * damp;

    if (tuning && genome) {
      const n = Math.min(ADAM_STEPS_PER_FRAME, dnaTotalGens - dnaGen);
      if (n > 0) {
        genome.step(frame.encoder, n);
        dnaGen += n;
      }
      if (dnaGen >= dnaTotalGens) {
        tuning = false;
        tuneResolve?.();
        tuneResolve = null;
      }
      emitTelemetry();
    }
    lossProbe?.capture(frame);
    dnaProbe?.capture(frame);

    const toRun = simClock.update(frame.dt) + pendingSteps;
    pendingSteps = 0;

    if (toRun > 0) {
      step++;
      writeUniforms(frame.time);
      const pass = frame.encoder.beginComputePass();
      if (fillOn) {
        pass.setPipeline(fillPipeline);
        pass.setBindGroup(stepGroups[cur]);
        pass.dispatchWorkgroups(Math.ceil(fillK / 64));
      }
      pass.setPipeline(stepPipeline);
      pass.setBindGroup(stepGroups[cur]);
      pass.dispatchWorkgroups(Math.ceil(N_SLOTS / 64));

      pass.setPipeline(mitosisPipeline);
      pass.setBindGroup(mitosisGroups[cur]);
      pass.dispatchWorkgroups(1);
      pass.end();
      cur = 1 - cur;
    } else {
      writeUniforms(frame.time);
    }

    if (cur === 0) posProbe.capture(frame);

    const rpass = frame.encoder.beginRenderPass({
      colorAttachments: [
        {
          view: surf.view(frame),
          clearValue: { r: 0.0, g: 0.0, b: 0.0, a: 0.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
    });
    rpass.setPipeline(ghostPipeline);
    rpass.setBindGroup(renderGroups[cur]);
    rpass.draw(6, TARGET_PTS);

    rpass.setPipeline(linkPipeline);
    rpass.setBindGroup(renderGroups[cur]);
    rpass.draw(6, NUM_LINK_PAIRS);

    rpass.setPipeline(cellPipeline);
    rpass.setBindGroup(renderGroups[cur]);
    rpass.draw(6, N_SLOTS);
    rpass.end();

    const lossSample = lossProbe?.take();
    if (lossSample !== undefined && lossSample !== null) dnaLoss = lossSample;
    const dnaSample = dnaProbe?.take();
    if (dnaSample) currentDna.set(dnaSample);

    const sample = posProbe.take();
    if (sample) {
      latestPos.set(sample);
      let cnt = 0;
      for (let i = 0; i < N_SLOTS; i++) if (sample[i * 4 + 3] > 0.5) cnt++;
      aliveCount = cnt;
      emitTelemetry();
    }
  });

  const anim = frames.animate(loop);
  void tuneShape(shape, 600, false);

  return {
    setPlaying(playing: boolean) {
      simClock.paused = !playing;
    },
    setSpeed(stepsPerSec: number) {
      simClock.step = 1 / Math.max(1, stepsPerSec);
    },
    setShowGhost(show: boolean) {
      showGhost = show;
    },
    stepOnce() {
      pendingSteps++;
    },
    growFromOneSeed() {
      seedOneCell();
    },
    orbitBy(dYaw: number, dPitch: number) {
      targetYaw += dYaw;
      targetPitch = Math.max(-1.42, Math.min(1.42, targetPitch + dPitch));
    },
    zoomBy(delta: number) {
      targetDist = Math.max(1.35, Math.min(5.5, targetDist * Math.exp(delta * 0.0014)));
    },
    resetCamera() {
      targetYaw = 0.55;
      targetPitch = 0.28;
      targetDist = 2.6;
    },
    getCells() {
      return latestPos.slice();
    },
    getTargetPoints() {
      return shape.pts.slice(0, TARGET_PTS * 3);
    },
    amputateBrush(px: number, py: number, radiusPx: number, width: number, height: number): number {
      const r2 = radiusPx * radiusPx;
      let killed = 0;
      let survivors = 0;
      for (let i = 0; i < N_SLOTS; i++) if (latestPos[i * 4 + 3] > 0.5) survivors++;
      if (survivors <= 6) return 0;

      for (let i = 0; i < N_SLOTS; i++) {
        if (latestPos[i * 4 + 3] < 0.5) continue;
        if (survivors - killed <= 6) break;
        const pr = projectPoint(
          viewProjMat,
          latestPos[i * 4],
          latestPos[i * 4 + 1],
          latestPos[i * 4 + 2],
          width,
          height,
        );
        const dx = pr.sx - px;
        const dy = pr.sy - py;
        if (dx * dx + dy * dy <= r2) {
          latestPos[i * 4] = 0;
          latestPos[i * 4 + 1] = 0;
          latestPos[i * 4 + 2] = 0;
          latestPos[i * 4 + 3] = 0;
          killed++;
        }
      }
      if (killed > 0) {
        const q = root.device.queue;
        q.writeBuffer(root.unwrap(posBuf[0]), 0, latestPos);
        q.writeBuffer(root.unwrap(posBuf[1]), 0, latestPos);
        aliveCount = Math.max(1, aliveCount - killed);
        emitTelemetry();
      }
      return killed;
    },
    async loadShapeAndTune(s: TargetShape3D, adamSteps = 600) {
      await tuneShape(s, adamSteps, false);
    },
    async refineDnaMore(extraSteps = 200) {
      await tuneShape(shape, extraSteps, true);
    },
    destroy() {
      tuneToken++;
      anim.destroy();
      loop.destroy();
      posProbe.destroy();
      tuneToken++;
      lossProbe?.destroy();
      dnaProbe?.destroy();
      genome?.destroy();
      surf.destroy();
      root.destroy();
    },
  };
}
