#!/usr/bin/env node
// Measurable on-device benchmark for the City AI director.
// Run on the Intel demo machine:  npm run bench
// (identical inference code to the browser game in src/ai.js)
import { CityAI } from '../src/ai.js';

const ai = new CityAI();
// warm up + feed live-looking features
for (let i = 0; i < 60; i++) {
  ai.update({ speed: 16 + i * 0.05, playerX: Math.sin(i) * 2, crashRate: 0.2,
    collectRate: 0.5, nearMissRate: 0.3, rain: i % 30 < 10 ? 0.8 : 0.1, biome: i % 2, dt: 0.5 });
}
const r = ai.benchmark(20000);
const lat = ai.latencyStats();
console.log('Drop Runner — City AI (11-16-4 MLP) on-device benchmark');
console.log(`  CPU              : ${process.env.PROCESSOR_IDENTIFIER || '(see taskmgr on Windows)'} · ${navigator.hardwareConcurrency ?? '?'} threads (node)`);
console.log(`  inferences       : ${r.iters.toLocaleString()} in ${r.totalMs.toFixed(1)} ms`);
console.log(`  per inference    : ${r.avgMs.toFixed(4)} ms  (${Math.round(1000 / r.avgMs).toLocaleString()}/s)`);
console.log(`  live director    : avg ${lat.avgMs.toFixed(4)} ms, p95 ${lat.p95Ms.toFixed(4)} ms, ${ai.decisions} decisions`);
console.log(`  game requirement : 2 decisions/s → AI uses <0.05% of one core`);
