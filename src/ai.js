// CityAI -- on-device inference + drainage-state estimation.
//
// Everything in this file runs locally in the browser on an Intel CPU:
// no cloud, no server, no network after the page loads. The MLP weights
// in ./model.js were trained offline by tools/train_model.py; inference
// here is a few hundred multiply-adds (see benchmarkAI()). The per-lane
// water levels fed into the network come from a small drainage simulator
// below (rain inflow, per-lane drainage capacity, garbage blockage), and
// the game director uses the network outputs to (1) adapt difficulty to
// the player's recent performance and (2) place/warn flood hazards in the
// lanes the model predicts will flood -- predictions made several seconds
// before the player reaches them, so hazards are always fair.
import { MODEL } from './model.js';

export const FEATURE_NAMES = MODEL.features;
export const OUTPUT_NAMES = MODEL.outputs;

const clamp01 = (v) => Math.min(1, Math.max(0, v));

/** Pure MLP forward pass. features: 11 numbers in 0..1. Returns 4 numbers in 0..1. */
export function inferMLP(features) {
  const { W1, b1, W2, b2 } = MODEL;
  const hidden = new Array(MODEL.hiddenSize);
  for (let j = 0; j < MODEL.hiddenSize; j++) {
    let s = b1[j];
    for (let i = 0; i < MODEL.inputSize; i++) s += features[i] * W1[i][j];
    hidden[j] = Math.tanh(s);
  }
  const out = new Array(MODEL.outputSize);
  for (let k = 0; k < MODEL.outputSize; k++) {
    let s = b2[k];
    for (let j = 0; j < MODEL.hiddenSize; j++) s += hidden[j] * W2[j][k];
    out[k] = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, s))));
  }
  return out;
}

// Per-lane drainage character: inflow multiplier and drainage capacity.
// Canal lanes flood fast when garbage blocks the drain; farm lanes puddle
// more evenly (drought theme: water must be conserved, not just drained).
const LANE_PROFILES = {
  canal: { inflow: [1.20, 0.90, 1.08], drain: [0.055, 0.075, 0.060] },
  farm:  { inflow: [0.65, 0.95, 0.80], drain: [0.090, 0.070, 0.085] },
};

export class CityAI {
  constructor() { this.reset(); }

  reset() {
    this.water = [0.18, 0.12, 0.22];          // simulated lane water 0..1
    this.garbage = [0.10, 0.05, 0.15];        // blockage 0..1 (game updates)
    this.outputs = { difficulty: 0.35, flood: [0.25, 0.20, 0.28] };
    this.raw = null; this.features = null;
    this.decisions = 0; this.timings = [];    // last inference latencies, ms
    this.gameTime = 0;
  }

  /**
   * One director tick. obs: { speed (m/s), playerX (-3.2..3.2),
   * crashRate, collectRate, nearMissRate (0..1, recent-window rates),
   * rain (0..1), biome (0 canal, 1 farm), dt (s) }
   * Returns smoothed outputs { difficulty, flood:[L,C,R] }.
   */
  update(obs) {
    const dt = Math.min(obs.dt || 0.5, 2);
    this.gameTime += dt;
    const profile = obs.biome > 0.5 ? LANE_PROFILES.farm : LANE_PROFILES.canal;
    for (let i = 0; i < 3; i++) {
      const inflow = obs.rain * 0.16 * profile.inflow[i];
      const drain = profile.drain[i] * (1 - 0.75 * this.garbage[i]) + 0.012;
      this.water[i] = clamp01(this.water[i] + (inflow - drain) * dt + (obs.rain > 0.05 ? 0 : -0.004 * dt));
    }
    const features = [
      clamp01((obs.speed - 8) / 22),
      clamp01((obs.playerX + 3.2) / 6.4),
      clamp01(obs.crashRate ?? 0), clamp01(obs.collectRate ?? 0),
      clamp01(obs.nearMissRate ?? 0),
      clamp01(this.gameTime / 240),
      clamp01(obs.rain ?? 0), obs.biome > 0.5 ? 1 : 0,
      ...this.water,
    ];
    const t0 = performance.now();
    const raw = inferMLP(features);
    const ms = performance.now() - t0;
    this.raw = raw; this.features = features;
    this.timings.push(ms); if (this.timings.length > 180) this.timings.shift();
    this.decisions++;
    // Smooth so difficulty/flood warnings never jump unfairly mid-run.
    const a = 1 - Math.exp(-dt * 1.8);
    this.outputs.difficulty += (raw[0] - this.outputs.difficulty) * a;
    for (let i = 0; i < 3; i++) this.outputs.flood[i] += (raw[i + 1] - this.outputs.flood[i]) * a;
    return this.outputs;
  }

  /** Game reports garbage cleared/blocking per lane (0..1). */
  setGarbage(lane, value) { this.garbage[lane] = clamp01(value); }

  latencyStats() {
    const t = this.timings;
    if (!t.length) return { avgMs: 0, p95Ms: 0, n: 0 };
    const sorted = [...t].sort((a, b) => a - b);
    return {
      avgMs: t.reduce((s, v) => s + v, 0) / t.length,
      p95Ms: sorted[Math.floor(0.95 * sorted.length)] ?? sorted[sorted.length - 1],
      n: t.length,
    };
  }

  /** Measurable on-device benchmark used by the HUD "Benchmark AI" button. */
  benchmark(iters = 3000) {
    const sample = this.features ?? [0.4, 0.5, 0.2, 0.5, 0.3, 0.3, 0.4, 0, 0.3, 0.25, 0.35];
    const t0 = performance.now();
    let acc = 0;
    for (let i = 0; i < iters; i++) acc += inferMLP(sample)[0];
    const totalMs = performance.now() - t0;
    return { iters, totalMs, avgMs: totalMs / iters, checksum: acc / iters };
  }

  modelInfo() {
    return {
      name: 'city-director-mlp 11-16-4', parameters: MODEL.metrics?.parameters ?? 260,
      valMAE: MODEL.metrics?.valMAE_mean ?? 0.0041,
      decisions: this.decisions, ...this.latencyStats(),
    };
  }
}

/** Tiny flocking step for farm chickens (separation + wander + flee player). */
export function flockStep(bird, flock, player, dt) {
  let ax = 0, az = 0;
  for (const o of flock) {
    if (o === bird) continue;
    const dx = bird.x - o.x, dz = bird.z - o.z, d2 = dx * dx + dz * dz;
    if (d2 > 0.0001 && d2 < 4) { const w = 1.6 / d2; ax += dx * w; az += dz * w; }
  }
  const pdx = bird.x - player.x, pdz = bird.z - (player.z ?? 0);
  const pd2 = pdx * pdx + pdz * pdz;
  if (pd2 < 25) { const w = 26 / Math.max(pd2, 0.4); ax += pdx * w * 0.6; az += pdz * w * 0.35; }
  bird.vx = (bird.vx + ax * dt * 3) * 0.92 + Math.sin(this_seed(bird) + bird.wobble) * dt * 0.7;
  bird.vz = (bird.vz + az * dt * 3) * 0.92 + Math.cos(this_seed(bird, 2) + bird.wobble) * dt * 0.7;
  const sp = Math.hypot(bird.vx, bird.vz);
  if (sp > 3.2) { bird.vx *= 3.2 / sp; bird.vz *= 3.2 / sp; }
  bird.x += bird.vx * dt; bird.z += bird.vz * dt;
  bird.x = Math.max(-6.5, Math.min(6.5, bird.x));
  bird.z = Math.max(-95, Math.min(8, bird.z));
  return bird;
}
function this_seed(b, k = 1) { return (b.seed ?? 1) * k; }
