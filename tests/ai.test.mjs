import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CityAI, inferMLP, flockStep } from '../src/ai.js';
import { MODEL } from '../src/model.js';

const mid = [0.45, 0.5, 0.2, 0.5, 0.3, 0.3, 0.4, 0, 0.3, 0.25, 0.35];

test('model shapes match the shipped weights', () => {
  assert.equal(MODEL.inputSize, 11);
  assert.equal(MODEL.hiddenSize, 16);
  assert.equal(MODEL.outputSize, 4);
  assert.equal(MODEL.W1.length, 11);
  assert.equal(MODEL.W1[0].length, 16);
  assert.equal(MODEL.W2.length, 16);
  assert.equal(MODEL.metrics.parameters, 260);
  assert.ok(MODEL.metrics.valMAE_mean < 0.01, `val MAE ${MODEL.metrics.valMAE_mean}`);
});

test('inference is deterministic and bounded 0..1', () => {
  const a = inferMLP(mid), b = inferMLP(mid);
  assert.deepEqual(a, b);
  assert.equal(a.length, 4);
  for (const v of a) assert.ok(v >= 0 && v <= 1, `output ${v} out of range`);
});

test('extreme inputs stay bounded', () => {
  for (const f of [Array(11).fill(0), Array(11).fill(1), Array(11).fill(5)]) {
    for (const v of inferMLP(f)) assert.ok(v >= 0 && v <= 1);
  }
});

test('skilled play raises difficulty; crashing lowers it', () => {
  const skilled = inferMLP([0.5, 0.5, 0.05, 0.9, 0.5, 0.3, 0.2, 0, 0.3, 0.3, 0.3])[0];
  const struggling = inferMLP([0.5, 0.5, 0.9, 0.1, 0.1, 0.3, 0.2, 0, 0.3, 0.3, 0.3])[0];
  assert.ok(skilled > struggling, `${skilled} !> ${struggling}`);
});

test('CityAI: rain raises simulated lane water and flood risk', () => {
  const ai = new CityAI();
  let out;
  for (let i = 0; i < 120; i++) {
    out = ai.update({ speed: 16, playerX: 0, crashRate: 0.1, collectRate: 0.5,
      nearMissRate: 0.2, rain: 1, biome: 0, dt: 0.5 });
  }
  assert.ok(Math.max(...ai.water) > 0.4, `lane water ${ai.water}`);
  assert.ok(Math.max(...out.flood) > 0.45, `flood risk ${out.flood}`);
  assert.ok(ai.decisions >= 120);
  const lat = ai.latencyStats();
  assert.ok(lat.avgMs < 5, `inference avg ${lat.avgMs} ms — must stay cheap on Intel CPUs`);
});

test('CityAI benchmark completes and reports per-call cost', () => {
  const ai = new CityAI();
  const r = ai.benchmark(2000);
  assert.equal(r.iters, 2000);
  assert.ok(r.avgMs > 0 && r.avgMs < 2, `avg ${r.avgMs} ms`);
  assert.ok(r.checksum >= 0 && r.checksum <= 1);
});

test('flockStep flees the player and separates from neighbours', () => {
  const player = { x: 0, z: 0 };
  const bird = { x: 0.6, z: -2, vx: 0, vz: 0, seed: 3, wobble: 0 };
  const other = { x: 1.1, z: -2.4, vx: 0, vz: 0, seed: 4, wobble: 1 };
  flockStep(bird, [bird, other], player, 0.5);
  assert.ok(bird.x > 0.3, `expected flee/separation movement, x=${bird.x}`);
  const far = { x: -5, z: -40, vx: 0, vz: 0, seed: 1, wobble: 0 };
  flockStep(far, [far], { x: 3, z: 0 }, 0.016);
  assert.ok(Number.isFinite(far.x) && Number.isFinite(far.z));
});
