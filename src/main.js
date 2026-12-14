// Drop Runner — Rebuild India (PS01) × AI Remake (Track 2)
//
// A 3D remake of the classic marble-runner shown in reference_game.mp4
// (canal town with train/bridges/tunnel, then autumn farm), rebuilt as a
// 4-district smart-city campaign starring a hovering Intel Core chip:
// Neon Docks -> Arctic Data Center -> Intel Metro -> Chip Fab -> Orbital Lab -> finish gate.
// A trained on-device MLP (src/ai.js, Intel CPU inference) predicts
// per-lane flood risk and adapts difficulty to the player in real time.
import * as THREE from 'three';
import { EffectComposer } from 'three/addons/postprocessing/EffectComposer.js';
import { RenderPass } from 'three/addons/postprocessing/RenderPass.js';
import { UnrealBloomPass } from 'three/addons/postprocessing/UnrealBloomPass.js';
import { OutputPass } from 'three/addons/postprocessing/OutputPass.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { CityAI, FEATURE_NAMES, flockStep } from './ai.js';

const $ = (id) => document.getElementById(id);
const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
const lerp = (a, b, t) => a + (b - a) * t;
const params = new URLSearchParams(location.search);
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => { a |= 0; a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

const SEG = 14;                 // metres per spawned row
const VIEW_Z = -128;            // spawn distance ahead
const LANES = [-2.1, 0, 2.1];
const BIOME_LEN = 550;          // metres per biome stretch
const WIN_DIST = BIOME_LEN * 5; // cross the Intel City Gate at 2750 m to win
const BIOME_META = [
  { name: '🌃 Neon Docks', sky: 0x39526e, ground: 0x2c3e50 },
  { name: '❄️ Arctic Data Center', sky: 0x19304a, ground: 0xa9bfd4 },
  { name: '🌆 Intel Metro', sky: 0xaedcf7, ground: 0x5a6a78 },
  { name: '🏭 Chip Fab', sky: 0x21455e, ground: 0x16222e },
  { name: '🚀 Orbital Quantum Lab', sky: 0x0b1026, ground: 0x111827 },
];
const demoMode = params.has('demo') || params.get('autostart') === 'demo';

// ---------------------------------------------------------------- state
const S = {
  mode: 'menu',                 // menu (attract) | playing | paused | over
  time: 0, distance: 0, speed: 0, px: 0, vx: 0, py: 0, vy: 0, grounded: true,
  score: 0, cleaned: 0, crashes: 0, nearMisses: 0, resilience: 100,
  invulnUntil: -1, crashSlowUntil: -1, squashT: 0, shake: 0,
  rain: 0, rainTarget: 0, stormTimer: 18, stormEnd: 0,
  nextRowDist: 0, lastObstacleDist: -999, lastRampDist: -999,
  nextTrainAt: 420, nextTractorAt: 300, nextFlockAt: 260, nextMonorailAt: 1250,
  aiTimer: 0, hudTimer: 0, fps: 60,
  events: { crash: [], collect: [], near: [] },
  garbageLevel: [0.1, 0.05, 0.15],
  assist: false, rampHintShown: false,
  overShown: false,
  combo: 0, comboUntil: 0, bestCombo: 0, level: 1,
  shield: false, magnetUntil: 0, boostUntil: 0, lastBoostDist: -999,
  finished: false, finishSpawned: false, finishWarned: false, finalStormWarned: false, lastPowerDist: -999,
  missionsDone: {}, lastZone: -1, wonRollout: 0,
};
const ai = new CityAI();
const opts = { assist: false, contrast: false, large: false, calm: false };

// ---------------------------------------------------------------- audio
const SoundFX = {
  ctx: null, master: null, sfxGain: null, musicGain: null, musicFilter: null, delaySend: null,
  muted: false, rainGain: null, noiseBuf: null,
  musicOn: false, step: 0, nextTime: 0, timer: null, biome: 0,
  // per-district music themes: tempo, bass root (Hz), arp filter cutoff
  themes: [
    { bpm: 126, root: 110.0, cutoff: 1150 },
    { bpm: 112, root: 98.0, cutoff: 800 },
    { bpm: 138, root: 82.41, cutoff: 1500 },
    { bpm: 122, root: 73.42, cutoff: 950 },
    { bpm: 116, root: 65.41, cutoff: 1250 },
  ],
  ensure() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume(); return; }
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.master = this.ctx.createGain(); this.master.gain.value = this.muted ? 0 : 0.9;
      this.master.connect(this.ctx.destination);
      this.sfxGain = this.ctx.createGain(); this.sfxGain.gain.value = 0.9; this.sfxGain.connect(this.master);
      this.musicFilter = this.ctx.createBiquadFilter(); this.musicFilter.type = 'lowpass';
      this.musicFilter.frequency.value = this.themes[0].cutoff;
      this.musicGain = this.ctx.createGain(); this.musicGain.gain.value = 0.3;
      this.musicFilter.connect(this.musicGain); this.musicGain.connect(this.master);
      // simple echo for arpeggios
      const delay = this.ctx.createDelay(1); delay.delayTime.value = 0.27;
      const fb = this.ctx.createGain(); fb.gain.value = 0.32;
      const wet = this.ctx.createGain(); wet.gain.value = 0.4;
      delay.connect(fb); fb.connect(delay); delay.connect(wet); wet.connect(this.musicFilter);
      this.delaySend = delay;
      const len = this.ctx.sampleRate * 2;
      const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      this.noiseBuf = buf;
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.loop = true;
      const filt = this.ctx.createBiquadFilter(); filt.type = 'lowpass'; filt.frequency.value = 900;
      this.rainGain = this.ctx.createGain(); this.rainGain.gain.value = 0;
      src.connect(filt).connect(this.rainGain).connect(this.master); src.start();
    } catch (e) { /* audio is optional */ }
  },
  toneAt(freq, t, dur, type = 'sine', gain = 0.15, dest = null, slideTo = 0) {
    if (!this.ctx) return;
    const o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = type; o.frequency.setValueAtTime(freq, t);
    if (slideTo) o.frequency.exponentialRampToValueAtTime(Math.max(25, slideTo), t + dur);
    g.gain.setValueAtTime(gain, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    o.connect(g).connect(dest || this.sfxGain); o.start(t); o.stop(t + dur + 0.02);
  },
  tone(freq, dur, type = 'sine', gain = 0.18, slide = 0, delay = 0) {
    if (!this.ctx || this.muted) return;
    this.toneAt(freq, this.ctx.currentTime + delay, dur, type, gain, this.sfxGain, slide ? freq + slide : 0);
  },
  noiseAt(t, dur, gain, type, f0, f1, dest = null) {
    if (!this.ctx || !this.noiseBuf) return;
    const src = this.ctx.createBufferSource(); src.buffer = this.noiseBuf;
    src.playbackRate.value = 0.7 + Math.random() * 0.6;
    const flt = this.ctx.createBiquadFilter(); flt.type = type; flt.Q.value = 1.1;
    flt.frequency.setValueAtTime(f0, t);
    flt.frequency.exponentialRampToValueAtTime(Math.max(40, f1), t + dur);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(gain, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    src.connect(flt).connect(g).connect(dest || this.sfxGain);
    src.start(t, Math.random()); src.stop(t + dur + 0.02);
  },
  noiseHit(dur, gain, type, f0, f1) {
    if (!this.ctx || this.muted) return;
    this.noiseAt(this.ctx.currentTime, dur, gain, type, f0, f1);
  },
  collect(combo = 0) {
    if (!this.ctx || this.muted) return;
    const base = 659 * Math.pow(2, Math.min(combo, 12) / 14);
    const t = this.ctx.currentTime;
    this.toneAt(base, t, 0.12, 'sine', 0.16);
    this.toneAt(base * 1.5, t + 0.055, 0.16, 'sine', 0.11);
    this.noiseAt(t, 0.05, 0.04, 'highpass', 5000, 7000);
  },
  jump() { this.noiseHit(0.28, 0.13, 'bandpass', 380, 2600); this.tone(300, 0.22, 'sine', 0.07, 380); },
  nearMiss() { this.noiseHit(0.18, 0.1, 'bandpass', 500, 3000); },
  crash() {
    this.noiseHit(0.35, 0.3, 'lowpass', 3200, 180);
    this.tone(130, 0.3, 'sine', 0.32, -70);
    this.tone(85, 0.42, 'square', 0.1, -35);
  },
  splash() { this.noiseHit(0.12, 0.07, 'bandpass', 950, 280); },
  squawk() { this.tone(1400, 0.09, 'square', 0.08, -700); },
  powerup() { if (!this.ctx || this.muted) return; [523, 659, 784, 1047].forEach((f, i) => this.toneAt(f, this.ctx.currentTime + i * 0.07, 0.18, 'triangle', 0.15)); },
  boost() { this.noiseHit(0.45, 0.16, 'bandpass', 300, 3400); this.tone(420, 0.35, 'sawtooth', 0.05, 700); },
  smash() { this.noiseHit(0.22, 0.22, 'lowpass', 2600, 300); this.tone(170, 0.18, 'square', 0.12, -80); },
  horn() { this.tone(311, 0.45, 'sawtooth', 0.1); this.tone(370, 0.45, 'sawtooth', 0.08); },
  bellAt(freq, t, gain = 0.12, dest = null) {
    // music-box bell: fundamental + inharmonic partials, long decay
    this.toneAt(freq, t, 0.7, 'sine', gain, dest);
    this.toneAt(freq * 2.76, t, 0.28, 'sine', gain * 0.35, dest);
    this.toneAt(freq * 5.4, t, 0.12, 'sine', gain * 0.12, dest);
  },
  bong(delay = 0) {
    // the nostalgic five-note startup chime every 90s kid remembers (C-G-E-A-F)
    if (!this.ctx || this.muted) return;
    const t0 = this.ctx.currentTime + delay;
    [523.25, 392.0, 329.63, 440.0, 349.23].forEach((f, i) => this.bellAt(f, t0 + i * 0.11, 0.16));
  },
  levelup() { if (!this.ctx || this.muted) return; [440, 554, 659, 880].forEach((f, i) => this.toneAt(f, this.ctx.currentTime + i * 0.08, 0.2, 'triangle', 0.14)); },
  win() {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime;
    this.bong();
    [523, 659, 784, 1047, 784, 1047, 1319].forEach((f, i) => {
      this.toneAt(f, t + 0.6 + i * 0.13, 0.3, 'triangle', 0.17);
      this.toneAt(f / 2, t + 0.6 + i * 0.13, 0.3, 'sine', 0.1);
    });
  },
  ui() { this.tone(820, 0.06, 'sine', 0.07); },
  setRain(v) { if (this.rainGain) this.rainGain.gain.value = this.muted ? 0 : v * 0.12; },
  setBiome(z) {
    this.biome = z;
    if (this.musicFilter) this.musicFilter.frequency.setTargetAtTime(this.themes[z]?.cutoff || 1000, this.ctx.currentTime, 0.4);
  },
  startMusic() {
    this.ensure();
    if (!this.ctx || this.timer) return;
    this.musicOn = true; this.step = 0;
    this.nextTime = this.ctx.currentTime + 0.08;
    this.timer = setInterval(() => this._tick(), 80);
  },
  stopMusic() {
    this.musicOn = false;
    if (this.timer) { clearInterval(this.timer); this.timer = null; }
  },
  _tick() {
    if (!this.ctx || !this.musicOn || this.muted) return;
    if (typeof S !== 'undefined' && S.mode === 'paused') { this.nextTime = Math.max(this.nextTime, this.ctx.currentTime + 0.12); return; }
    const th = this.themes[this.biome] || this.themes[0];
    const stepDur = 60 / th.bpm / 4;
    while (this.nextTime < this.ctx.currentTime + 0.28) {
      this._scheduleStep(this.step, this.nextTime, th, stepDur);
      this.nextTime += stepDur;
      this.step = (this.step + 1) % 64;
    }
  },
  _scheduleStep(s, t, th, stepDur) {
    const bar = Math.floor(s / 16) % 4;
    const root = th.root * Math.pow(2, [0, -4, 3, -2][bar] / 12);
    const st = s % 16;
    const M = this.musicFilter;
    if (st % 4 === 0) this.toneAt(145, t, 0.13, 'sine', 0.5, M, 42);               // kick
    if (st % 4 === 2) this.noiseAt(t, 0.04, 0.1, 'highpass', 7200, 8000, M);          // hat
    if (st === 14) this.noiseAt(t, 0.09, 0.06, 'bandpass', 1800, 1200, M);            // ghost hat
    const bassPat = [0, -1, 0, -1, 12, -1, 0, -1, 0, -1, 0, -1, 10, -1, 12, -1];
    const bp = bassPat[st];
    if (bp >= 0) this.toneAt(root * Math.pow(2, bp / 12), t, stepDur * 0.95, 'sawtooth', 0.14, M);
    if (st === 0) this.toneAt(root * 2, t, stepDur * 15, 'triangle', 0.045, M);       // pad root
    if (st % 2 === 0) {                                                                // arp + echo
      const scale = [0, 3, 5, 7, 10, 12, 15, 12];
      const f = root * 4 * Math.pow(2, scale[(s >> 1) % 8] / 12);
      this.toneAt(f, t, 0.11, 'triangle', 0.085, M);
      if (this.delaySend) this.toneAt(f, t, 0.11, 'triangle', 0.05, this.delaySend);
    }
    if (s % 64 === 0) {                                                                // nostalgic music-box motif (once per 4 bars)
      const motif = [12, 7, 4, 9, 5];
      motif.forEach((semi, i) => {
        const f = root * 4 * Math.pow(2, semi / 12);
        this.bellAt(f, t + i * stepDur * 3, 0.07, M);
        if (this.delaySend) this.bellAt(f, t + i * stepDur * 3, 0.045, this.delaySend);
      });
    }
  },
};


// ---------------------------------------------------------------- three setup
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
$('scene').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x8ecfee);
scene.fog = new THREE.Fog(0x9fd4ef, 52, 140);
const camera = new THREE.PerspectiveCamera(64, 1, 0.1, 400);

const hemi = new THREE.HemisphereLight(0xd8f1ff, 0xe8a35c, 1.05); scene.add(hemi);
const fillLight = new THREE.DirectionalLight(0x9fd4ff, 0.5);
fillLight.position.set(-16, 12, -20); scene.add(fillLight);
try {
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(new RoomEnvironment(renderer), 0.04).texture;
} catch (e) { /* reflections are a bonus, not a requirement */ }
const sun = new THREE.DirectionalLight(0xfff1d6, 1.7); sun.position.set(16, 28, 8); scene.add(sun);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
sun.shadow.camera.left = -36; sun.shadow.camera.right = 36;
sun.shadow.camera.top = 36; sun.shadow.camera.bottom = -36;
sun.shadow.camera.near = 1; sun.shadow.camera.far = 95;
sun.shadow.bias = -0.0006;
scene.add(sun.target);

// Bloom composer (glowing Intel core, lamps, billboards, fab lights).
// Dynamic quality (below) disables it on weak GPUs so the demo never tanks.
let composer = null, useBloom = true;
try {
  composer = new EffectComposer(renderer);
  composer.addPass(new RenderPass(scene, camera));
  const bloom = new UnrealBloomPass(new THREE.Vector2(innerWidth, innerHeight), 0.5, 0.65, 0.82);
  composer.addPass(bloom);
  composer.addPass(new OutputPass());
} catch (e) { composer = null; useBloom = false; console.warn('Bloom unavailable, direct render', e); }
let qualityLevel = 0, qualityTimer = 0, qualityToastShown = false;

let cloudMatRef = null;
// static backdrop: distant hills + clouds (never moves)
{
  const hillMat = new THREE.MeshStandardMaterial({ color: 0x8fae9b, roughness: 1, flatShading: true });
  const hillMat2 = new THREE.MeshStandardMaterial({ color: 0xa7b8a4, roughness: 1, flatShading: true });
  const r = mulberry32(42);
  for (let i = 0; i < 9; i++) {
    const h = new THREE.Mesh(new THREE.ConeGeometry(16 + r() * 16, 14 + r() * 14, 6), i % 2 ? hillMat : hillMat2);
    h.position.set(-90 + i * 23 + (r() - 0.5) * 8, 4, -118 - r() * 22); scene.add(h);
  }
  const cloudMat = new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 1, flatShading: true });
  cloudMatRef = cloudMat;
  for (let i = 0; i < 7; i++) {
    const g = new THREE.Group();
    for (let j = 0; j < 3; j++) {
      const s = new THREE.Mesh(new THREE.IcosahedronGeometry(2.2 - j * 0.4, 0), cloudMat);
      s.position.set(j * 2.6 - 2.4, (j % 2) * 0.5, 0); s.scale.y = 0.55; g.add(s);
    }
    g.position.set(-45 + i * 15 + (r() - 0.5) * 6, 15 + r() * 5, -95 - r() * 25);
    scene.add(g);
  }
}

// Aurora glows (visible only in the Arctic Data Center district) — soft-edged
// additive sprites stretched wide, so there are no hard plane edges.
const auroraGroup = new THREE.Group(); scene.add(auroraGroup);
{
  const cols = [0x3dffb0, 0x2dd4ff, 0x8b5cf6];
  const ac = document.createElement('canvas'); ac.width = ac.height = 64;
  const ag = ac.getContext('2d');
  const rg = ag.createRadialGradient(32, 32, 2, 32, 32, 30);
  rg.addColorStop(0, 'rgba(255,255,255,1)'); rg.addColorStop(0.5, 'rgba(255,255,255,.4)'); rg.addColorStop(1, 'rgba(255,255,255,0)');
  ag.fillStyle = rg; ag.fillRect(0, 0, 64, 64);
  const auroraTex = new THREE.CanvasTexture(ac);
  for (let i = 0; i < 3; i++) {
    const mat = new THREE.SpriteMaterial({ color: cols[i], transparent: true, opacity: 0.16 - i * 0.03, blending: THREE.AdditiveBlending, depthWrite: false, map: auroraTex });
    const band = new THREE.Sprite(mat);
    band.scale.set(130, 13 + i * 5, 1);
    band.position.set(-8 + i * 12, 30 + i * 7, -112 - i * 8);
    band.material.rotation = 0.08 - i * 0.05;
    auroraGroup.add(band);
  }
  auroraGroup.visible = false;
}

// ---------------------------------------------------------------- textures
function canvasTex(w, h, draw, repeat) {
  const c = document.createElement('canvas'); c.width = w; c.height = h;
  draw(c.getContext('2d'), w, h);
  const t = new THREE.CanvasTexture(c);
  t.colorSpace = THREE.SRGBColorSpace;
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(repeat[0], repeat[1]); }
  return t;
}
const brickTex = canvasTex(256, 128, (g, w, h) => {
  g.fillStyle = '#8d9299'; g.fillRect(0, 0, w, h);
  const r = mulberry32(7);
  for (let y = 0; y < 4; y++) for (let x = 0; x < 5; x++) {
    const l = 52 + r() * 14;
    g.fillStyle = `rgb(${l + 62},${l + 66},${l + 70})`;
    g.fillRect(x * 52 + (y % 2) * 26 - 20, y * 32 + 3, 48, 26);
  }
}, [3, 1]);
const wheatTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#e8861e'; g.fillRect(0, 0, w, h);
  const r = mulberry32(11);
  for (let i = 0; i < 2600; i++) {
    g.strokeStyle = r() < 0.5 ? '#c96d12' : '#f5a63a';
    const x = r() * w, y = r() * h;
    g.beginPath(); g.moveTo(x, y); g.lineTo(x + (r() - 0.5) * 4, y - 5 - r() * 7); g.stroke();
  }
}, [10, 4]);
const chevronTex = canvasTex(128, 256, (g, w, h) => {
  g.fillStyle = '#ffc61a'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#5d4a26';
  for (const cy of [70, 170]) {
    g.beginPath(); g.moveTo(14, cy + 34); g.lineTo(w / 2, cy - 26); g.lineTo(w - 14, cy + 34);
    g.lineTo(w - 14, cy + 58); g.lineTo(w / 2, cy - 2); g.lineTo(14, cy + 58); g.closePath(); g.fill();
  }
});
const hazardTex = canvasTex(128, 64, (g, w, h) => {
  g.fillStyle = '#ffd23e'; g.fillRect(0, 0, w, h); g.fillStyle = '#23272e';
  for (let x = -h; x < w; x += 32) { g.beginPath(); g.moveTo(x, h); g.lineTo(x + 16, h); g.lineTo(x + 16 + h, 0); g.lineTo(x + h, 0); g.fill(); }
}, [2, 1]);
const trainTex = canvasTex(512, 128, (g, w, h) => {
  g.fillStyle = '#57a693'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#e8f3ee'; g.fillRect(0, 34, w, 10);
  g.fillStyle = '#20313c';
  for (let x = 14; x < w - 30; x += 42) g.fillRect(x, 52, 30, 34);
  g.fillStyle = '#2d5a4e'; g.fillRect(0, h - 16, w, 16);
});
const waterTex = canvasTex(128, 128, (g, w, h) => {
  g.fillStyle = '#7fc4e8'; g.fillRect(0, 0, w, h);
  const r = mulberry32(3);
  g.strokeStyle = 'rgba(255,255,255,.28)'; g.lineWidth = 2;
  for (let i = 0; i < 22; i++) { const y = r() * h; g.beginPath(); g.moveTo(r() * w, y); g.lineTo(r() * w + 12, y); g.stroke(); }
}, [2, 2]);
const rainTex = canvasTex(16, 64, (g, w, h) => {
  g.clearRect(0, 0, w, h);
  g.fillStyle = 'rgba(210,238,255,.9)';
  g.fillRect(6, 0, 3, h);
});
const softTex = canvasTex(64, 64, (g, w, h) => {
  const rg = g.createRadialGradient(32, 32, 2, 32, 32, 30);
  rg.addColorStop(0, 'rgba(255,255,255,1)'); rg.addColorStop(0.5, 'rgba(255,255,255,.45)'); rg.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = rg; g.fillRect(0, 0, w, h);
});
function buildingTexMake(seed, litRatio) {
  return canvasTex(128, 256, (g, w, h) => {
    g.fillStyle = '#21384e'; g.fillRect(0, 0, w, h);
    const r = mulberry32(seed);
    for (let y = 0; y < 16; y++) for (let x = 0; x < 7; x++) {
      const lit = r() < litRatio;
      g.fillStyle = lit ? ['#9fdcff', '#ffe9a8', '#ffffff', '#7fe7d2'][(r() * 4) | 0] : '#31485e';
      g.fillRect(6 + x * 17, 8 + y * 15, 12, 9);
    }
  });
}
function drawSwirl(g, cx, cy, s, color) {
  g.strokeStyle = color; g.lineWidth = s * 0.16; g.lineCap = 'round';
  for (let i = 0; i < 3; i++) {
    g.beginPath();
    g.ellipse(cx, cy, s * (0.55 + i * 0.28), s * (0.30 + i * 0.16), -0.5 + i * 0.3, 0.4 + i, 4.4 + i * 0.7);
    g.stroke();
  }
}
function adTexMake(title, sub, bg, fg) {
  return canvasTex(512, 256, (g, w, h) => {
    g.fillStyle = bg; g.fillRect(0, 0, w, h);
    drawSwirl(g, 86, 128, 62, fg);
    g.fillStyle = fg; g.textAlign = 'left';
    g.font = '900 italic 64px Arial, sans-serif'; g.fillText(title, 185, 118);
    g.font = '700 34px Arial, sans-serif'; g.globalAlpha = 0.92; g.fillText(sub, 188, 172); g.globalAlpha = 1;
    g.font = 'italic 700 30px Arial, sans-serif'; g.fillText('intel', 30, 232);
  });
}
const circuitTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#0c1a26'; g.fillRect(0, 0, w, h);
  const r = mulberry32(23);
  g.strokeStyle = '#1fb6cc'; g.lineWidth = 3;
  for (let i = 0; i < 26; i++) {
    let x = r() * w, y = r() * h; g.beginPath(); g.moveTo(x, y);
    for (let s = 0; s < 4; s++) { if (r() < 0.5) x += (r() - 0.5) * 90; else y += (r() - 0.5) * 90; g.lineTo(x, y); }
    g.stroke();
    g.fillStyle = '#ffd23e'; g.beginPath(); g.arc(x, y, 4, 0, 7); g.fill();
  }
}, [7, 4]);
const asphaltTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#39434f'; g.fillRect(0, 0, w, h);
  const r = mulberry32(31);
  for (let i = 0; i < 1800; i++) { g.fillStyle = r() < 0.5 ? '#333e49' : '#434f5c'; g.fillRect(r() * w, r() * h, 2, 2); }
}, [3, 5]);
const pcbTopTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#14663f'; g.fillRect(0, 0, w, h);
  const r = mulberry32(41);
  g.strokeStyle = '#2fae6d'; g.lineWidth = 4;
  for (let i = 0; i < 18; i++) {
    let x = r() * w, y = r() * h; g.beginPath(); g.moveTo(x, y);
    for (let s = 0; s < 3; s++) { if (r() < 0.5) x += (r() - 0.5) * 110; else y += (r() - 0.5) * 110; g.lineTo(x, y); }
    g.stroke(); g.fillStyle = '#e8c85a'; g.beginPath(); g.arc(x, y, 5, 0, 7); g.fill();
  }
});
const pcbSideTex = canvasTex(256, 32, (g, w, h) => {
  g.fillStyle = '#0d4a2c'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#e8c85a';
  for (let x = 6; x < w; x += 14) g.fillRect(x, 6, 7, 20);
}, [4, 1]);
const dieTopTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#0a2c5e'; g.fillRect(0, 0, w, h);
  g.strokeStyle = '#2d7fd0'; g.lineWidth = 6; g.strokeRect(10, 10, w - 20, h - 20);
  drawSwirl(g, 128, 104, 74, '#56c8ff');
  g.fillStyle = '#ffffff'; g.textAlign = 'center';
  g.font = '900 italic 54px Arial, sans-serif'; g.fillText('intel', 128, 206);
  g.font = '700 25px Arial, sans-serif'; g.fillStyle = '#9fdcff'; g.fillText('C O R E', 128, 236);
});
const crateTex = canvasTex(128, 128, (g, w, h) => {
  g.fillStyle = '#22303e'; g.fillRect(0, 0, w, h);
  g.strokeStyle = '#22d3ee'; g.lineWidth = 6; g.strokeRect(8, 8, w - 16, h - 16);
  g.fillStyle = '#ffffff'; g.textAlign = 'center'; g.font = '900 italic 34px Arial'; g.fillText('intel', 64, 62);
  g.font = '700 17px Arial'; g.fillStyle = '#9fdcff'; g.fillText('▲▲ THIS WAY UP', 64, 92);
});
const rackTex = canvasTex(128, 256, (g, w, h) => {
  g.fillStyle = '#131e29'; g.fillRect(0, 0, w, h);
  const r = mulberry32(53);
  for (let y = 8; y < h - 8; y += 14) {
    g.fillStyle = '#1e2f40'; g.fillRect(6, y, w - 12, 10);
    for (let x = 12; x < w - 12; x += 12) {
      if (r() < 0.72) { g.fillStyle = ['#2dffb0', '#22d3ee', '#ffc53d'][(r() * 3) | 0]; g.fillRect(x, y + 3, 5, 5); }
    }
  }
});
const metroTrainTex = canvasTex(512, 128, (g, w, h) => {
  g.fillStyle = '#eef3f7'; g.fillRect(0, 0, w, h);
  g.fillStyle = '#0068b5'; g.fillRect(0, 78, w, 22);
  g.fillStyle = '#ffffff'; g.font = '900 italic 30px Arial'; g.fillText('intel metro', 18, 66);
  g.fillStyle = '#20313c';
  for (let x = 16; x < w - 30; x += 42) g.fillRect(x, 18, 30, 34);
});
const snowTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#c3d5e6'; g.fillRect(0, 0, w, h);
  const r = mulberry32(67);
  for (let i = 0; i < 1600; i++) {
    g.fillStyle = r() < 0.5 ? '#dbe9f4' : '#aec6da';
    g.fillRect(r() * w, r() * h, 2.5, 2.5);
  }
  g.strokeStyle = 'rgba(255,255,255,.9)'; g.lineWidth = 1.5;
  for (let i = 0; i < 40; i++) {
    const x = r() * w, y = r() * h;
    g.beginPath(); g.moveTo(x - 4, y); g.lineTo(x + 4, y); g.moveTo(x, y - 4); g.lineTo(x, y + 4); g.stroke();
  }
}, [10, 4]);
const checkerTex = canvasTex(128, 80, (g, w, h) => {
  const cw = w / 8, ch = h / 5;
  for (let y = 0; y < 5; y++) for (let x = 0; x < 8; x++) {
    g.fillStyle = (x + y) % 2 ? '#14181d' : '#ffffff';
    g.fillRect(x * cw, y * ch, cw, ch);
  }
});
checkerTex.wrapS = checkerTex.wrapT = THREE.RepeatWrapping;
const checkerGroundTex = checkerTex.clone();
checkerGroundTex.repeat.set(6, 2);
checkerGroundTex.needsUpdate = true;
const dockTex = canvasTex(256, 256, (g, w, h) => {
  g.fillStyle = '#31404f'; g.fillRect(0, 0, w, h);
  const r = mulberry32(71);
  for (let y = 0; y < h; y += 32) {
    g.fillStyle = '#2a3745'; g.fillRect(0, y, w, 3);
    g.fillStyle = '#3a4c5e'; g.fillRect(0, y + 3, w, 2);
    for (let x = (y % 64 === 0 ? 20 : 80); x < w; x += 90) g.fillRect(x, y, 3, 32);
  }
  for (let i = 0; i < 900; i++) { g.fillStyle = r() < 0.5 ? '#38485a' : '#2c3947'; g.fillRect(r() * w, r() * h, 2, 2); }
}, [6, 4]);
const ringGlowTex = canvasTex(128, 128, (g) => {
  g.clearRect(0, 0, 128, 128);
  for (const [r, a, lw] of [[44, 0.25, 18], [44, 0.55, 8], [44, 1, 3]]) {
    g.strokeStyle = `rgba(80,220,255,${a})`; g.lineWidth = lw;
    g.beginPath(); g.arc(64, 64, r, 0, 7); g.stroke();
  }
});

// Starfield (visible only in the Orbital Quantum Lab district)
const starGroup = new THREE.Group(); scene.add(starGroup);
{
  const N = 420, pos = new Float32Array(N * 3), r = mulberry32(131);
  for (let i = 0; i < N; i++) {
    const th = (r() - 0.5) * 2.4, ph = 0.25 + r() * 1.1, rad = 150;
    pos[i * 3] = Math.sin(th) * Math.cos(ph) * rad;
    pos[i * 3 + 1] = Math.sin(ph) * rad * 0.55 + 12;
    pos[i * 3 + 2] = -Math.cos(th) * Math.cos(ph) * rad - 20;
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  const stars = new THREE.Points(g, new THREE.PointsMaterial({ color: 0xdff4ff, size: 1.5, map: softTex, transparent: true, opacity: 0.95, depthWrite: false, sizeAttenuation: true }));
  starGroup.add(stars);
  starGroup.visible = false;
}

// Gradient sky dome + sun glow sprite (tinted per district in update())
const skyTex = canvasTex(16, 256, (g, w, h) => {
  const gr = g.createLinearGradient(0, 0, 0, h);
  gr.addColorStop(0, '#7fb2dd'); gr.addColorStop(0.55, '#cfe9f7'); gr.addColorStop(1, '#ffffff');
  g.fillStyle = gr; g.fillRect(0, 0, w, h);
});
const skyDomeMat = new THREE.MeshBasicMaterial({ map: skyTex, side: THREE.BackSide, fog: false, depthWrite: false });
const skyDome = new THREE.Mesh(new THREE.SphereGeometry(230, 24, 14), skyDomeMat);
skyDome.renderOrder = -1; scene.add(skyDome);
const sunSprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: softTex, color: 0xfff0b8, transparent: true, opacity: 0.85, blending: THREE.AdditiveBlending, depthWrite: false, fog: false }));
sunSprite.scale.set(34, 34, 1); sunSprite.position.set(88, 78, -190); scene.add(sunSprite);

// ---------------------------------------------------------------- materials & geometry
const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.9, metalness: 0.0, ...o });
const M = {
  canalTrack: std(0xa9d9f2, { roughness: 0.22, metalness: 0.08, map: waterTex }),
  canalDeep: std(0x1d6a86, { roughness: 0.3, metalness: 0.25, emissive: 0x0a3548, emissiveIntensity: 0.4 }),
  stoneWall: std(0xffffff, { map: brickTex, roughness: 0.95 }),
  farmGround: std(0xffffff, { map: wheatTex, roughness: 1 }),
  farmPath: std(0xb5762f, { roughness: 1 }),
  tireTrack: std(0x9c6527, { roughness: 1 }),
  baseGround: std(0x7fae7a, { roughness: 1 }),
  grass: std(0x74b06a),
  trunk: std(0x7a5230),
  pinkA: std(0xffa8cc, { flatShading: true }), pinkB: std(0xff8fb8, { flatShading: true }),
  leafA: std(0xf28c28, { flatShading: true }), leafB: std(0xe4572e, { flatShading: true }), leafC: std(0xffc53d, { flatShading: true }),
  woodDark: std(0x6b4a2b), wood: std(0xa9743f),
  roofBrown: std(0x8a5a3b), roofGrey: std(0x4a4f57), barnRed: std(0xb03036), barnTrim: std(0xf2ead8),
  cream: std(0xf6ead2), peach: std(0xf6c79b), mint: std(0xbfe3c8), skyHouse: std(0xa9cfe8),
  window: std(0x27384a, { roughness: 0.3, metalness: 0.3 }),
  rail: std(0x9aa2ab, { roughness: 0.35, metalness: 0.7 }),
  sleeper: std(0x5d4630),
  lampPost: std(0x3c4652, { metalness: 0.4, roughness: 0.5 }),
  lampGlow: std(0xffdf9e, { emissive: 0xffbe55, emissiveIntensity: 1.4 }),
  hay: std(0xd9a94f, { roughness: 1 }),
  pumpkin: std(0xe8720c, { roughness: 0.7, flatShading: true }),
  sheep: std(0xf4f1e8, { roughness: 1, flatShading: true }), sheepHead: std(0x3a3430),
  chicken: std(0xf7f4ec, { flatShading: true, roughness: 0.9 }), beak: std(0xff9f2e),
  comb: std(0xe23b3b),
  droplet: std(0x35b6ff, { emissive: 0x1b8fe0, emissiveIntensity: 1.05, roughness: 0.2 }),
  dropletCore: std(0xd9f5ff, { emissive: 0x9fdcff, emissiveIntensity: 0.8 }),
  garbage: std(0x5c6650, { roughness: 1 }),
  garbageBag: std(0x35424e, { roughness: 0.7 }),
  barrier: std(0xffffff, { map: hazardTex, roughness: 0.7 }),
  flood: std(0x2e7fb8, { roughness: 0.15, transparent: true, opacity: 0.82, emissive: 0x0d4d7a, emissiveIntensity: 0.35 }),
  cone: std(0xff6a1a, { roughness: 0.7 }),
  coneWhite: std(0xf5f5f0),
  tractorBody: std(0xf2b51e, { roughness: 0.5 }), tractorDark: std(0x2b2f36, { roughness: 0.7 }),
  glass: std(0x9fd8f0, { roughness: 0.15, metalness: 0.4 }),
  tire: std(0x1d2126, { roughness: 1 }),
  trainSide: std(0xffffff, { map: trainTex, roughness: 0.45, metalness: 0.25 }),
  trainFront: std(0x57a693, { roughness: 0.45, metalness: 0.25 }),
  trainRoof: std(0xd8d3c4, { roughness: 0.6 }),
  white: std(0xf7f7f2),
  ballBody: std(0x222833, { roughness: 0.25, metalness: 0.35 }),
  splashRing: new THREE.MeshBasicMaterial({ color: 0x39b6ff, transparent: true, opacity: 0.85 }),
  shadow: new THREE.MeshBasicMaterial({ color: 0x0a1c28, transparent: true, opacity: 0.32 }),
  tunnelBand: std(0x64b9e2, { roughness: 0.4, transparent: true, opacity: 0.72, side: THREE.DoubleSide }),
  // --- Intel Metro / Chip Fab palette ---
  asphalt: std(0xffffff, { map: asphaltTex, roughness: 0.95 }),
  sidewalk: std(0x9aa7b1, { roughness: 0.9 }),
  circuitFloor: std(0xffffff, { map: circuitTex, roughness: 0.35, metalness: 0.45, emissive: 0x1fb6cc, emissiveMap: circuitTex, emissiveIntensity: 0.5 }),
  conveyor: std(0x5a6875, { roughness: 0.35, metalness: 0.7 }),
  coolant: std(0x14b8a6, { roughness: 0.15, transparent: true, opacity: 0.85, emissive: 0x0a6b60, emissiveIntensity: 0.7 }),
  neonCyan: std(0x083344, { emissive: 0x22d3ee, emissiveIntensity: 1.5, roughness: 0.4 }),
  neonPink: std(0x33081c, { emissive: 0xff4fa3, emissiveIntensity: 2.0, roughness: 0.4 }),
  neonAmber: std(0x332108, { emissive: 0xffb020, emissiveIntensity: 2.0, roughness: 0.4 }),
  laserRed: std(0x330606, { emissive: 0xff2222, emissiveIntensity: 2.6, roughness: 0.4 }),
  silver: std(0xb9c8d4, { roughness: 0.28, metalness: 0.85 }),
  darkMetal: std(0x2a3542, { roughness: 0.45, metalness: 0.6 }),
  wafer: std(0xcfe0ee, { roughness: 0.2, metalness: 0.9 }),
  rackFront: std(0xffffff, { map: rackTex, emissive: 0xffffff, emissiveMap: rackTex, emissiveIntensity: 0.85, roughness: 0.6 }),
  metroTrainSide: std(0xffffff, { map: metroTrainTex, roughness: 0.35, metalness: 0.3 }),
  monorailBeam: std(0x8b98a5, { roughness: 0.6, metalness: 0.4 }),
  chipGold: std(0xd8a83a, { roughness: 0.32, metalness: 0.9 }),
  chipPCBTop: std(0xffffff, { map: pcbTopTex, roughness: 0.55 }),
  chipPCBSide: std(0xffffff, { map: pcbSideTex, roughness: 0.55 }),
  chipDieTop: std(0xffffff, { map: dieTopTex, emissive: 0x3d9be0, emissiveMap: dieTopTex, emissiveIntensity: 0.32, roughness: 0.3, metalness: 0.5 }),
  chipDieSide: std(0x7fb2dd, { roughness: 0.3, metalness: 0.8 }),
  crate: std(0xffffff, { map: crateTex, roughness: 0.7 }),
  crateFab: std(0x1d3a4a, { roughness: 0.5, metalness: 0.4 }),
  sunflowerHead: std(0xffc61a, { flatShading: true, roughness: 0.8 }),
  snowGround: std(0xffffff, { map: snowTex, roughness: 0.85 }),
  iceRoad: std(0x84aac6, { roughness: 0.22, metalness: 0.15 }),
  iceTrack: std(0x7d9fbc, { roughness: 0.45 }),
  icePatch: std(0xcfeefc, { roughness: 0.12, transparent: true, opacity: 0.88, emissive: 0x5fb6d9, emissiveIntensity: 0.35 }),
  crystal: std(0x9fe8ff, { roughness: 0.15, metalness: 0.2, transparent: true, opacity: 0.92, emissive: 0x2d9fd0, emissiveIntensity: 0.5, flatShading: true }),
  leafGreen: std(0x4d9c3f, { flatShading: true }),
  holoBlue: new THREE.MeshBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.55, side: THREE.DoubleSide }),
};
M.buildings = [11, 29, 47].map((seed) => {
  const t = buildingTexMake(seed, 0.55);
  return std(0xffffff, { map: t, emissive: 0xffffff, emissiveMap: t, emissiveIntensity: 0.5, roughness: 0.4, metalness: 0.3 });
});
M.ads = [
  adTexMake('CORE ULTRA', 'SUPERCHARGED PCS', '#0068b5', '#ffffff'),
  adTexMake('CORE ULTRA', 'GAME ON', '#ffffff', '#0068b5'),
  adTexMake('GAME FOR GOOD', '2026 · REBUILD INDIA', '#ff9f2e', '#231300'),
  adTexMake('intel EVO', 'FAST · COOL · QUIET', '#0b2a4a', '#7fe7ff'),
  adTexMake('POWERED BY', 'intel CORE INSIDE', '#101c26', '#ffffff'),
].map((t) => { const m = new THREE.MeshBasicMaterial({ map: t }); m.color.setScalar(1.35); return m; });
M.containers = [0x0068b5, 0xe8720c, 0x0f766e, 0x607080, 0xb03036].map((c) => std(c, { roughness: 0.55, metalness: 0.35 }));
M.dockFloor = std(0xffffff, { map: dockTex, roughness: 0.8 });
M.oilSlick = std(0x151a22, { roughness: 0.12, metalness: 0.35, transparent: true, opacity: 0.92, emissive: 0x241238, emissiveIntensity: 0.5 });
M.rocketWhite = std(0xf2f4f6, { roughness: 0.35, metalness: 0.4 });
M.containersDark = std(0x2c3947, { roughness: 0.6, metalness: 0.4 });
const hazardMats = [M.garbage, M.garbageBag, M.barrier, M.cone, M.flood];
for (const m of Object.values(M)) {
  for (const mm of (Array.isArray(m) ? m : [m])) {
    if (mm && 'envMapIntensity' in mm) mm.envMapIntensity = 0.35;
  }
}

const G = {
  box: new THREE.BoxGeometry(1, 1, 1),
  cyl: new THREE.CylinderGeometry(0.5, 0.5, 1, 10),
  cyl6: new THREE.CylinderGeometry(0.5, 0.5, 1, 6),
  ball: new THREE.SphereGeometry(0.5, 12, 9),
  ico: new THREE.IcosahedronGeometry(0.5, 0),
  cone: new THREE.ConeGeometry(0.5, 1, 8),
  cone4: new THREE.ConeGeometry(0.72, 1, 4),
  plane: new THREE.PlaneGeometry(1, 1),
  disc: new THREE.CircleGeometry(0.5, 20),
  torusHalf: new THREE.TorusGeometry(4.35, 0.22, 8, 18, Math.PI),
};
function put(parent, geo, mat, x, y, z, sx = 1, sy = 1, sz = 1, rx = 0, ry = 0, rz = 0) {
  const m = new THREE.Mesh(geo, mat);
  m.position.set(x, y, z); m.scale.set(sx, sy, sz); m.rotation.set(rx, ry, rz);
  m.castShadow = geo !== G.plane && geo !== G.disc;
  m.receiveShadow = true;
  parent.add(m); return m;
}
const box = (p, mat, w, h, d, x, y, z, rx = 0, ry = 0, rz = 0) => put(p, G.box, mat, x, y, z, w, h, d, rx, ry, rz);
const plane = (p, mat, w, d, x, y, z, rx = -Math.PI / 2) => put(p, G.plane, mat, x, y, z, w, d, 1, rx);
const disc = (p, mat, r, x, y, z) => put(p, G.disc, mat, x, y, z, r * 2, r * 2, 1, -Math.PI / 2);

// base ground (infinite-feeling plateau under the rows)
const baseGround = plane(scene, M.baseGround, 500, 500, 0, -0.08, -60);
baseGround.material = M.baseGround;

// ---------------------------------------------------------------- builders
function makeTree(parent, x, z, mats, s = 1) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.trunk, 0, 1.1 * s, 0, 0.32 * s, 2.2 * s, 0.32 * s);
  const r = mulberry32((x * 1000 + z * 37) | 0);
  for (let i = 0; i < 3; i++) {
    const m = put(g, G.ico, mats[i % mats.length], (r() - 0.5) * 1.5 * s, (2.6 + i * 0.75) * s, (r() - 0.5) * 1.5 * s,
      (2.4 - i * 0.35) * s, (2.0 - i * 0.25) * s, (2.4 - i * 0.35) * s);
    m.rotation.y = r() * 3;
  }
  return g;
}
const windmillBlades = [];
function makeLamp(parent, x, z) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.lampPost, 0, 1.7, 0, 0.16, 3.4, 0.16);
  box(g, M.lampGlow, 0.42, 0.55, 0.42, 0, 3.6, 0);
  put(g, G.cone4, M.lampPost, 0, 4.0, 0, 0.85, 0.45, 0.85, 0, Math.PI / 4);
  return g;
}
const animators = []; // {obj, fn(t, dt)} world-space cosmetic animation
function makeRamp(parent) {
  const g = new THREE.Group(); parent.add(g);
  const slope = new THREE.Group(); slope.position.set(0, 0.55, 0); slope.rotation.x = 0.38; g.add(slope);
  const chevMat = std(0xffffff, { map: chevronTex, roughness: 0.5 });
  box(slope, M.tractorBody, 2.3, 0.22, 3.6, 0, 0, 0);
  plane(slope, chevMat, 2.3, 3.6, 0, 0.12, 0);
  box(g, M.woodDark, 2.3, 1.15, 0.3, 0, 0.55, -1.55);
  box(g, M.woodDark, 2.3, 0.35, 0.3, 0, 0.17, 1.55);
  return g;
}
function makeCoreCell(parent) {
  // Collectible: a glowing Intel Core Energy cell — cyan bipyramid crystal
  // with a white-hot heart and a gold gyroscope ring. Spins via e.core.
  const g = new THREE.Group(); parent.add(g);
  const core = new THREE.Group(); g.add(core);
  put(core, G.cone4, M.droplet, 0, 0.26, 0, 0.52, 0.6, 0.52, 0, Math.PI / 4, 0);
  put(core, G.cone4, M.droplet, 0, -0.26, 0, 0.52, 0.6, 0.52, Math.PI, Math.PI / 4, 0);
  put(core, G.ball, M.dropletCore, 0, 0, 0, 0.3, 0.3, 0.3);
  const ring = put(core, new THREE.TorusGeometry(0.5, 0.055, 8, 22), M.chipGold, 0, 0, 0, 1, 1, 1, 1.15, 0, 0);
  ring.castShadow = true;
  const ring2 = put(core, new THREE.TorusGeometry(0.5, 0.04, 8, 22), M.neonCyan, 0, 0, 0, 1, 1, 1, 0.4, 0.7, 0);
  ring2.castShadow = false;
  return { g, core };
}
function makeGarbage(parent) {
  const g = new THREE.Group(); parent.add(g);
  put(g, G.ico, M.garbage, -0.7, 0.55, 0.2, 1.7, 1.2, 1.6);
  put(g, G.ico, M.garbage, 0.75, 0.5, -0.3, 1.4, 1.0, 1.4);
  put(g, G.ball, M.garbageBag, 0.1, 1.0, 0.35, 0.95, 0.9, 0.95);
  put(g, G.ball, M.garbageBag, -0.25, 0.85, -0.55, 0.8, 0.75, 0.8);
  box(g, M.wood, 2.0, 0.14, 0.5, 0.3, 1.18, 0, 0, 0.5);
  return g;
}
function makeBarrier(parent) {
  const g = new THREE.Group(); parent.add(g);
  for (const sx of [-1, 1]) {
    box(g, M.cone, 0.3, 0.85, 0.3, sx * 1.05, 0.42, 0);
    put(g, G.cone, M.cone, sx * 1.05, 1.05, 0, 0.55, 0.6, 0.55);
    put(g, G.cyl, M.coneWhite, sx * 1.05, 0.95, 0, 0.42, 0.22, 0.42);
  }
  box(g, M.barrier, 2.5, 0.55, 0.18, 0, 0.72, 0);
  box(g, M.barrier, 2.5, 0.3, 0.14, 0, 0.28, 0);
  return g;
}
function makeFlood(parent, mat = M.flood) {
  const g = new THREE.Group(); parent.add(g);
  const m = plane(g, mat, 2.5, 3.4, 0, 0.06, 0);
  m.rotation.z = 0.06;
  animators.push({ obj: m, fn: (t) => { m.scale.y = 3.4 + Math.sin(t * 3.2) * 0.12; } });
  return g;
}
function makeTractor(parent) {
  const g = new THREE.Group(); parent.add(g);
  box(g, M.tractorBody, 1.5, 0.95, 2.7, 0, 0.95, 0);
  box(g, M.tractorBody, 1.45, 0.6, 0.9, 0, 0.85, 1.65);
  box(g, M.glass, 1.3, 1.15, 1.15, 0, 1.95, -0.55);
  box(g, M.tractorDark, 1.42, 0.18, 1.3, 0, 2.6, -0.55);
  box(g, M.tractorDark, 0.16, 1.1, 0.16, 0.62, 1.9, 1.2);
  for (const [x, z, r] of [[-0.85, -1.0, 1.15], [0.85, -1.0, 1.15], [-0.8, 1.35, 0.8], [0.8, 1.35, 0.8]]) {
    put(g, G.cyl, M.tire, x, r / 2, z, r, 0.42, r, 0, 0, Math.PI / 2);
    put(g, G.cyl, M.tractorBody, x * 1.08, r / 2, z, r * 0.45, 0.46, r * 0.45, 0, 0, Math.PI / 2);
  }
  return g;
}
function makeTrain(metro = false) {
  const g = new THREE.Group();
  const sideMats = metro
    ? [M.metroTrainSide, M.metroTrainSide, M.white, M.tractorDark, M.silver, M.silver]
    : [M.trainSide, M.trainSide, M.trainRoof, M.tractorDark, M.trainFront, M.trainFront];
  for (let i = 0; i < 4; i++) {
    const car = new THREE.Group(); car.position.z = -i * 10.2; g.add(car);
    const body = new THREE.Mesh(new THREE.BoxGeometry(2.7, 2.5, 9.4), sideMats);
    body.position.y = 1.85; car.add(body);
    box(car, M.trainRoof, 2.8, 0.35, 9.5, 0, 3.25, 0);
    box(car, M.window, 1.5, 0.9, 0.1, 0, 2.3, 4.73);
    for (const wz of [-3, 3]) for (const wx of [-0.95, 0.95])
      put(car, G.cyl, M.tire, wx, 0.42, wz, 0.85, 0.3, 0.85, 0, 0, Math.PI / 2);
  }
  return g;
}
function makeChicken(parent) {
  const g = new THREE.Group(); parent.add(g);
  const body = put(g, G.ico, M.chicken, 0, 0.42, 0, 0.62, 0.66, 0.78);
  body.rotation.x = 0.2;
  put(g, G.ball, M.chicken, 0, 0.78, 0.34, 0.34, 0.36, 0.34);
  put(g, G.cone, M.beak, 0, 0.74, 0.58, 0.16, 0.3, 0.16, Math.PI / 2.3);
  put(g, G.ball, M.comb, 0, 0.98, 0.3, 0.16, 0.2, 0.22);
  put(g, G.cone, M.chicken, 0, 0.62, -0.42, 0.3, 0.55, 0.3, -0.9);
  return g;
}

// ---------------------------------------------------------------- metro / fab builders
function makeBuilding(parent, x, z, side, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2; parent.add(g);
  const w = 5 + r() * 3, h = 9 + r() * 15, d = 4.5 + r() * 2;
  const mat = M.buildings[(r() * M.buildings.length) | 0];
  box(g, mat, w, h, d, 0, h / 2, 0);
  box(g, M.darkMetal, w * 0.4, 1.2, d * 0.4, (r() - 0.5) * w * 0.4, h + 0.6, 0);
  if (r() < 0.5) put(g, G.cyl, M.lampPost, (r() - 0.5) * w * 0.5, h + 2.2, 0, 0.12, 3, 0.12);
  // glowing Intel advert billboard on the track-facing facade
  if (r() < 0.72) {
    const ad = M.ads[(r() * M.ads.length) | 0];
    box(g, M.darkMetal, w * 0.86, h * 0.3, 0.18, 0, h * 0.68, d / 2 + 0.12);
    put(g, G.plane, ad, 0, h * 0.68, d / 2 + 0.23, w * 0.8, h * 0.26, 1);
    box(g, M.neonCyan, w * 0.86, 0.12, 0.1, 0, h * 0.68 - h * 0.16, d / 2 + 0.2);
  }
  return g;
}
function makeMonorailBeam(parent, z) {
  for (const sx of [-1, 1]) put(parent, G.cyl, M.monorailBeam, sx * 5.4, 3.5, z, 0.7, 7, 0.7);
  box(parent, M.monorailBeam, 12.4, 0.7, 1.3, 0, 7.1, z);
  box(parent, M.darkMetal, 12.4, 0.25, 0.5, 0, 7.55, z);
  box(parent, M.neonCyan, 12.4, 0.1, 0.14, 0, 6.72, z + 0.68);
  box(parent, M.neonCyan, 12.4, 0.1, 0.14, 0, 6.72, z - 0.68);
}
function makeServerRack(parent, x, z, side) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2; parent.add(g);
  box(g, M.darkMetal, 2.4, 3.6, 1.1, 0, 1.8, 0);
  put(g, G.plane, M.rackFront, 0, 1.8, 0.57, 2.2, 3.4, 1);
  box(g, M.neonCyan, 2.4, 0.1, 0.1, 0, 3.65, 0.5);
  return g;
}
function makeRobotArm(parent, x, z, side, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.darkMetal, 0, 0.5, 0, 1.5, 1.0, 1.5);
  box(g, M.tractorBody, 0.9, 1.3, 0.9, 0, 1.5, 0);
  const pivot = new THREE.Group(); pivot.position.set(0, 2.2, 0); g.add(pivot);
  box(pivot, M.tractorBody, 0.55, 2.3, 0.55, 0, 1.0, 0);
  const elbow = new THREE.Group(); elbow.position.set(0, 2.1, 0); elbow.rotation.z = side * 0.9; pivot.add(elbow);
  box(elbow, M.darkMetal, 0.42, 1.7, 0.42, 0, 0.8, 0);
  box(elbow, M.neonCyan, 0.3, 0.3, 0.3, 0, 1.7, 0);
  const seed = r() * 9;
  animators.push({ obj: pivot, fn: (t) => { pivot.rotation.y = Math.sin(t * 0.8 + seed) * 0.85; elbow.rotation.z = side * (0.65 + Math.sin(t * 1.3 + seed) * 0.3); } });
  return g;
}
function makeGiantChip(parent, x, z, side) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side * 0.3; parent.add(g);
  put(g, G.cyl, M.darkMetal, 0, 0.6, 0, 3.4, 1.2, 3.4);
  const mats = [M.chipPCBSide, M.chipPCBSide, M.chipPCBTop, M.darkMetal, M.chipPCBSide, M.chipPCBSide];
  const pcb = new THREE.Mesh(new THREE.BoxGeometry(3.4, 0.5, 3.4), mats); pcb.position.y = 3.1; pcb.castShadow = true; g.add(pcb);
  const dieMats = [M.chipDieSide, M.chipDieSide, M.chipDieTop, M.chipDieSide, M.chipDieSide, M.chipDieSide];
  const die = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.55, 2.0), dieMats); die.position.y = 3.6; die.castShadow = true; g.add(die);
  const spin = new THREE.Group(); spin.position.y = 3.35; g.add(spin);
  animators.push({ obj: spin, fn: (t, dt) => { spin.rotation.y += dt * 0.5; } });
  return g;
}
function makeWaferStack(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  for (let i = 0; i < 4; i++)
    put(g, G.cyl, M.wafer, (r() - 0.5) * 0.15, 0.18 + i * 0.14, (r() - 0.5) * 0.15, 1.5, 0.1, 1.5);
  return g;
}
function makeLanternString(parent, z) {
  for (const sx of [-1, 1]) { put(parent, G.cyl, M.woodDark, sx * 4.9, 1.7, z, 0.16, 3.4, 0.16); }
  for (let i = 0; i <= 10; i++) {
    const x = -4.9 + i * 0.98, y = 3.3 - Math.sin((i / 10) * Math.PI) * 0.6;
    put(parent, G.ball, i % 2 ? M.lampGlow : M.pinkB, x, y, z, 0.34, 0.4, 0.34);
  }
}
function makeCrateStack(parent, fab) {
  const g = new THREE.Group(); parent.add(g);
  box(g, fab ? M.crateFab : M.crate, 1.7, 1.1, 1.4, -0.45, 0.55, 0, 0, 0.15);
  box(g, fab ? M.crate : M.crateFab, 1.5, 1.0, 1.3, 0.7, 0.5, 0.25, 0, -0.3);
  box(g, fab ? M.crate : M.crate, 1.3, 0.95, 1.15, 0.05, 1.55, -0.1, 0, 0.45);
  if (fab) box(g, M.neonCyan, 1.34, 0.09, 1.18, 0.05, 2.05, -0.1, 0, 0.45);
  return g;
}
function makeLaserBarrier(parent) {
  const g = new THREE.Group(); parent.add(g);
  for (const sx of [-1, 1]) {
    box(g, M.darkMetal, 0.34, 1.15, 0.34, sx * 1.15, 0.57, 0);
    put(g, G.ball, M.laserRed, sx * 1.15, 1.22, 0, 0.3, 0.3, 0.3);
  }
  put(g, G.cyl, M.laserRed, 0, 0.92, 0, 0.09, 2.3, 0.09, 0, 0, Math.PI / 2);
  put(g, G.cyl, M.laserRed, 0, 0.5, 0, 0.09, 2.3, 0.09, 0, 0, Math.PI / 2);
  const sheet = put(g, G.plane, new THREE.MeshBasicMaterial({ color: 0xff3333, transparent: true, opacity: 0.16, side: THREE.DoubleSide, depthWrite: false }), 0, 0.71, 0, 2.3, 0.85, 1);
  sheet.castShadow = false;
  return g;
}
function makeSweeperBot(parent) {
  const g = new THREE.Group(); parent.add(g);
  const body = new THREE.Mesh(new RoundedBoxGeometry(1.7, 0.8, 1.15, 2, 0.12), M.darkMetal);
  body.position.y = 0.95; body.castShadow = true; g.add(body);
  box(g, M.neonCyan, 1.5, 0.16, 0.1, 0, 1.05, 0.6);
  put(g, G.ball, M.laserRed, 0, 1.5, 0, 0.42, 0.42, 0.42);
  put(g, G.cyl, M.neonCyan, 0, 1.42, 0, 0.2, 0.25, 0.2);
  for (const sx of [-1, 1]) box(g, M.tractorBody, 0.16, 0.5, 0.9, sx * 0.95, 0.8, 0);
  const glow = put(g, G.disc, new THREE.MeshBasicMaterial({ color: 0x35d0ff, transparent: true, opacity: 0.5, depthWrite: false }), 0, 0.08, 0, 2.6, 2.6, 1);
  glow.castShadow = false;
  return g;
}
function makeDrone(parent) {
  const g = new THREE.Group(); parent.add(g);
  const body = new THREE.Mesh(new RoundedBoxGeometry(1.15, 0.42, 1.15, 2, 0.1), M.white);
  body.position.y = 0; body.castShadow = true; g.add(body);
  box(g, M.neonPink, 1.17, 0.12, 0.3, 0, 0.05, 0);
  put(g, G.ball, M.laserRed, 0, -0.22, -0.4, 0.34, 0.34, 0.34);
  const rotors = [];
  for (const [rx, rz] of [[-0.75, -0.75], [0.75, -0.75], [-0.75, 0.75], [0.75, 0.75]]) {
    box(g, M.darkMetal, 0.5, 0.1, 0.16, rx * 0.62, 0.16, rz * 0.62, 0, Math.atan2(rx, rz));
    const rot = put(g, G.cyl, M.darkMetal, rx, 0.3, rz, 0.78, 0.05, 0.78);
    rotors.push(rot);
  }
  animators.push({ obj: g, fn: (t, dt) => { for (const r of rotors) r.rotation.y += dt * 22; } });
  return g;
}
// ---- Arctic Data Center builders ----
function makePine(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.trunk, 0, 0.6, 0, 0.22, 1.2, 0.22);
  for (let i = 0; i < 3; i++)
    put(g, G.cone, M.leafGreen, 0, (1.5 + i * 0.95), 0, (2.0 - i * 0.45), 1.5, (2.0 - i * 0.45));
  put(g, G.cone, M.white, 0, 3.75, 0, 0.5, 0.55, 0.5);
  g.scale.setScalar(0.85 + r() * 0.4);
  return g;
}
function makeIceCrystal(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  for (let i = 0; i < 3; i++) {
    const h = 1 + r() * 1.5;
    put(g, G.cone, M.crystal, (r() - 0.5) * 0.8, h / 2, (r() - 0.5) * 0.8, 0.5, h, 0.5, (r() - 0.5) * 0.35, 0, (r() - 0.5) * 0.35);
  }
  return g;
}
function makeSnowMound(parent, x, z, r) {
  const m = put(parent, G.ico, M.snowGround, x, 0.28, z, 1.6 + r() * 1.5, 1.1 + r() * 0.7, 1.2 + r() * 0.9);
  m.rotation.y = r() * 3;
  return m;
}
function makeIgloo(parent, x, z, side) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  const dome = new THREE.Mesh(new THREE.SphereGeometry(1.9, 14, 8, 0, Math.PI * 2, 0, Math.PI / 2), M.white);
  dome.position.y = 0.1; dome.castShadow = true; dome.receiveShadow = true; g.add(dome);
  box(g, M.darkMetal, 0.9, 1.2, 0.5, side * -1.7, 0.6, 0);
  put(g, G.ball, M.lampGlow, side * -1.85, 1.35, 0, 0.3, 0.3, 0.3);
  return g;
}
function makeAntennaMast(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.darkMetal, 0, 3.4, 0, 0.22, 6.8, 0.22);
  box(g, M.darkMetal, 1.8, 0.12, 0.12, 0, 5.6, 0);
  box(g, M.darkMetal, 1.3, 0.12, 0.12, 0, 6.3, 0);
  const lamp = put(g, G.ball, M.laserRed, 0, 6.95, 0, 0.32, 0.32, 0.32);
  const seed = r() * 9;
  animators.push({ obj: lamp, fn: (t) => { const s = Math.sin(t * 2.6 + seed) > 0 ? 0.38 : 0.16; lamp.scale.set(s, s, s); } });
  return g;
}
function makeCoolingFan(parent, x, z, side) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2; parent.add(g);
  box(g, M.darkMetal, 3.2, 2.8, 1.6, 0, 1.4, 0);
  put(g, G.plane, M.rackFront, 0, 1.4, 0.82, 2.8, 2.4, 1);
  const ring = put(g, new THREE.TorusGeometry(1.05, 0.14, 8, 20), M.silver, 0, 1.5, 0.95);
  ring.castShadow = true;
  const blades = new THREE.Group(); blades.position.set(0, 1.5, 0.95); g.add(blades);
  for (let i = 0; i < 5; i++) {
    const arm = new THREE.Group(); arm.rotation.z = (i / 5) * Math.PI * 2; blades.add(arm);
    box(arm, M.silver, 0.3, 1.0, 0.06, 0.18, 0.5, 0);
  }
  put(blades, G.cyl, M.neonCyan, 0, 0, 0.05, 0.4, 0.3, 0.4, Math.PI / 2);
  windmillBlades.push(blades);
  put(g, G.ball, M.neonCyan, 0, 2.95, 0.85, 0.22, 0.22, 0.22);
  return g;
}
function makeCheckeredFlag(parent, x, y, z, dir) {
  const g = new THREE.Group(); g.position.set(x, y, z); parent.add(g);
  put(g, G.cyl, M.darkMetal, 0, 1.6, 0, 0.11, 3.4, 0.11);
  put(g, G.ball, M.chipGold, 0, 3.35, 0, 0.22, 0.22, 0.22);
  const geo = new THREE.PlaneGeometry(3.6, 2.0, 12, 6);
  geo.translate(dir * 1.8, 0, 0);
  const flag = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ map: checkerTex, side: THREE.DoubleSide }));
  flag.position.set(0, 2.55, 0);
  flag.castShadow = true;
  g.add(flag);
  const base = Float32Array.from(geo.attributes.position.array);
  animators.push({
    obj: flag,
    fn: (t) => {
      const arr = geo.attributes.position.array;
      for (let i = 0; i < arr.length; i += 3) {
        const bx = base[i];
        arr[i + 2] = Math.sin(bx * 2.2 - t * 9) * 0.22 * (Math.abs(bx) / 3.6);
      }
      geo.attributes.position.needsUpdate = true;
    },
  });
  return g;
}
// ---- Neon Docks / Orbital builders ----
function makeContainer(parent, x, z, side, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2; parent.add(g);
  const mat = M.containers[(r() * M.containers.length) | 0];
  box(g, mat, 4.6, 2.3, 2.3, 0, 1.15, 0);
  for (const px of [-2.2, 2.2]) box(g, M.darkMetal, 0.18, 2.3, 2.34, px, 1.15, 0);
  if (r() < 0.55) {
    const ad = M.ads[(r() * M.ads.length) | 0];
    put(g, G.plane, ad, 0, 1.25, 1.17, 3.6, 1.5, 1);
  }
  if (r() < 0.45) {
    box(g, M.containers[(r() * M.containers.length) | 0], 4.2, 2.1, 2.1, (r() - 0.5) * 0.5, 3.35, 0, 0, (r() - 0.5) * 0.25);
  }
  return g;
}
function makeCrane(parent, z, side) {
  const g = new THREE.Group(); g.position.z = z; parent.add(g);
  for (const sx of [-1, 1]) box(g, M.tractorBody, 0.55, 7.6, 0.55, sx * 5.6, 3.8, 0);
  box(g, M.tractorBody, 12.4, 0.6, 0.6, 0, 7.6, 0);
  box(g, M.darkMetal, 12.4, 0.18, 0.2, 0, 7.95, 0.3);
  const trolley = new THREE.Group(); trolley.position.set(side * 2.2, 7.6, 0); g.add(trolley);
  box(trolley, M.darkMetal, 1.1, 0.5, 0.9, 0, 0, 0);
  const cable = box(trolley, M.darkMetal, 0.08, 3.2, 0.08, 0, -1.6, 0);
  cable.castShadow = false;
  box(trolley, M.containers[2], 2.6, 1.2, 1.4, 0, -3.8, 0);
  put(trolley, G.ball, M.neonAmber, 0, 0.4, 0.5, 0.28, 0.28, 0.28);
  animators.push({ obj: trolley, fn: (t) => { trolley.rotation.z = Math.sin(t * 0.7 + side) * 0.05; trolley.position.x = side * (2.2 + Math.sin(t * 0.35 + side * 2) * 1.4); } });
  return g;
}
function makeBoat(parent, x, z, side, r) {
  const g = new THREE.Group(); g.position.set(x, 0.12, z); g.rotation.y = side > 0 ? 0.12 : -0.12 + Math.PI; parent.add(g);
  box(g, M.barnRed, 1.9, 0.9, 5.2, 0, 0.45, 0);
  box(g, M.white, 1.5, 1.1, 1.8, 0, 1.35, -1.2);
  box(g, M.window, 1.54, 0.5, 1.2, 0, 1.55, -1.2);
  put(g, G.cyl, M.woodDark, 0, 1.6, 1.6, 0.12, 3.2, 0.12);
  put(g, G.ball, M.neonAmber, 0, 3.25, 1.6, 0.26, 0.26, 0.26);
  box(g, M.containers[(r() * M.containers.length) | 0], 1.5, 1.1, 2.0, 0, 1.4, 1.2);
  const seed = r() * 9;
  animators.push({ obj: g, fn: (t) => { g.position.y = 0.12 + Math.sin(t * 1.4 + seed) * 0.09; g.rotation.z = Math.sin(t * 0.9 + seed) * 0.035; } });
  return g;
}
function makeRocket(parent, x, z, side, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  box(g, M.darkMetal, 5.2, 0.5, 5.2, 0, 0.25, 0);
  put(g, G.cyl, M.rocketWhite, 0, 3.6, 0, 2.1, 5.6, 2.1);
  put(g, G.cone, M.cone, 0, 7.1, 0, 2.1, 1.6, 2.1);
  put(g, G.cyl, M.neonCyan, 0, 5.2, 0, 2.16, 0.5, 2.16);
  put(g, G.cyl, M.tractorBody, 0, 1.5, 0, 2.16, 0.45, 2.16);
  for (let i = 0; i < 3; i++) {
    const a = (i / 3) * Math.PI * 2 + 0.5;
    box(g, M.barnRed, 0.18, 2.2, 1.3, Math.cos(a) * 1.35, 1.5, Math.sin(a) * 1.35, 0, -a + Math.PI / 2);
  }
  const lamp = put(g, G.ball, M.laserRed, 0, 7.95, 0, 0.3, 0.3, 0.3);
  const seed = r() * 9;
  animators.push({ obj: lamp, fn: (t) => { const s = Math.sin(t * 3 + seed) > 0.2 ? 0.4 : 0.14; lamp.scale.set(s, s, s); } });
  return g;
}
function makeDish(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.darkMetal, 0, 1.2, 0, 0.7, 2.4, 0.7);
  const head = new THREE.Group(); head.position.y = 2.7; g.add(head);
  const dish = put(head, G.cone, M.silver, 0, 0.5, 0.6, 3.6, 1.1, 3.6, -0.9);
  dish.castShadow = true;
  put(head, G.cyl, M.darkMetal, 0, 1.0, 1.3, 0.1, 1.6, 0.1, 0.9);
  put(head, G.ball, M.neonCyan, 0, 1.35, 1.95, 0.32, 0.32, 0.32);
  const seed = r() * 9;
  animators.push({ obj: head, fn: (t) => { head.rotation.y = Math.sin(t * 0.45 + seed) * 0.8; } });
  return g;
}
function makeHoloPlanet(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  box(g, M.darkMetal, 2.4, 1.6, 2.4, 0, 0.8, 0);
  put(g, G.cyl, M.neonPink, 0, 1.65, 0, 1.8, 0.12, 1.8);
  const spin = new THREE.Group(); spin.position.y = 4.1; g.add(spin);
  const planet = new THREE.Mesh(new THREE.SphereGeometry(1.35, 18, 12), M.holoBlue);
  planet.castShadow = false; spin.add(planet);
  const ring = new THREE.Mesh(new THREE.TorusGeometry(2.1, 0.09, 8, 32), M.neonCyan);
  ring.rotation.x = 1.25; ring.castShadow = false; spin.add(ring);
  const seed = r() * 9;
  animators.push({ obj: spin, fn: (t, dt) => { spin.rotation.y += dt * 0.7; spin.position.y = 4.1 + Math.sin(t * 0.9 + seed) * 0.25; } });
  return g;
}
// Train segments along local X (loco leads at +x). The flatcar (off -3.4) is
// LOW — jump it. Gaps between cars can be threaded. Others always crash.
const TRAIN_SEGS = [
  { off: 10.2, half: 2.6, top: 99 },
  { off: 3.4, half: 3.1, top: 99 },
  { off: -3.4, half: 3.1, top: 1.05 },
  { off: -10.2, half: 3.0, top: 99 },
];
function makeTrainCrossing(parent) {
  // Freight train crossing the whole track sideways (loco leads at +x local).
  const g = new THREE.Group(); parent.add(g);
  const flatEdgeMat = std(0x0d3319, { emissive: 0x2dff6a, emissiveIntensity: 1.8, roughness: 0.4 });
  const carXs = [0, 6.8, 13.6, 20.4];
  carXs.forEach((cx, i) => {
    const car = new THREE.Group(); car.position.x = 10.2 - cx; g.add(car);
    if (i === 0) {
      box(car, M.barnRed, 4.6, 2.5, 2.3, 0, 1.75, 0);
      box(car, M.darkMetal, 1.4, 1.1, 2.0, 1.5, 3.4, 0);
      box(car, M.window, 0.1, 0.8, 1.7, 2.32, 2.1, 0);
      put(car, G.ball, M.lampGlow, 2.42, 1.5, -0.7, 0.3, 0.3, 0.3);
      put(car, G.ball, M.lampGlow, 2.42, 1.5, 0.7, 0.3, 0.3, 0.3);
      box(car, M.neonCyan, 0.12, 0.3, 2.2, 2.32, 2.85, 0);
    } else if (i === 2) {
      // LOW FLATCAR — jump over it (green edges + bouncing arrow marker)
      box(car, M.darkMetal, 5.8, 0.55, 2.2, 0, 0.72, 0);
      box(car, M.conveyor, 5.8, 0.16, 2.24, 0, 1.05, 0);
      for (const sz of [-1, 1]) box(car, flatEdgeMat, 5.8, 0.14, 0.14, 0, 1.16, sz * 1.05);
      const arrow = put(car, G.cone, flatEdgeMat, 0, 4.3, 0, 1.15, 1.7, 1.15, 0, 0, Math.PI);
      arrow.castShadow = false;
      animators.push({ obj: arrow, fn: (t) => { arrow.position.y = 4.3 + Math.sin(t * 3.2) * 0.3; } });
    } else {
      box(car, M.darkMetal, 5.8, 0.5, 2.2, 0, 0.75, 0);
      box(car, M.containers[(i - 1) % M.containers.length], 5.4, 2.2, 2.1, 0, 2.1, 0);
      box(car, M.containers[(i + 1) % M.containers.length], 3.2, 1.4, 1.9, -0.4, 3.9, 0);
    }
    for (const sx of [-1, 1]) for (const wz of [-0.95, 0.95])
      put(car, G.cyl, M.tire, sx * 1.8, 0.42, wz, 0.82, 0.3, 0.82, Math.PI / 2, 0, 0);
  });
  return g;
}
const boostTex = canvasTex(128, 256, (g, w, h) => {
  g.fillStyle = '#062a44'; g.fillRect(0, 0, w, h);
  g.strokeStyle = '#22d3ee'; g.lineWidth = 8; g.strokeRect(6, 6, w - 12, h - 12);
  g.fillStyle = '#7fe7ff';
  for (const cy of [62, 128, 194]) {
    g.beginPath(); g.moveTo(18, cy + 26); g.lineTo(w / 2, cy - 24); g.lineTo(w - 18, cy + 26);
    g.lineTo(w - 18, cy + 46); g.lineTo(w / 2, cy - 4); g.lineTo(18, cy + 46); g.closePath(); g.fill();
  }
  g.fillStyle = '#ffffff'; g.font = '900 30px Arial'; g.textAlign = 'center'; g.fillText('BOOST', w / 2, 242);
});
function makeBoostPad(parent) {
  const g = new THREE.Group(); parent.add(g);
  const mat = std(0xffffff, { map: boostTex, emissive: 0x38bdf8, emissiveMap: boostTex, emissiveIntensity: 0.9, roughness: 0.4 });
  const pad = put(g, G.plane, mat, 0, 0.06, 0, 2.4, 3.4, 1, -Math.PI / 2);
  pad.castShadow = false;
  for (const sx of [-1, 1]) {
    box(g, M.neonAmber, 0.16, 0.22, 3.4, sx * 1.3, 0.11, 0);
    put(g, G.ball, M.neonCyan, sx * 1.3, 0.38, -1.55, 0.26, 0.26, 0.26);
    put(g, G.ball, M.neonCyan, sx * 1.3, 0.38, 1.55, 0.26, 0.26, 0.26);
  }
  return g;
}
function makePowerup(parent, kind) {
  const g = new THREE.Group(); parent.add(g);
  if (kind === 'shield') {
    put(g, G.cyl6, M.neonCyan, 0, 0, 0, 0.85, 0.95, 0.85);
    box(g, M.white, 0.52, 0.16, 0.1, 0, 0, 0.46);
    box(g, M.white, 0.16, 0.52, 0.1, 0, 0, 0.46);
  } else {
    const arc = put(g, new THREE.TorusGeometry(0.44, 0.15, 8, 14, Math.PI), M.comb, 0, 0.05, 0);
    arc.castShadow = true;
    box(g, M.silver, 0.24, 0.3, 0.24, -0.44, -0.12, 0);
    box(g, M.silver, 0.24, 0.3, 0.24, 0.44, -0.12, 0);
  }
  return g;
}
const finishTex = adTexMake('FINISH', 'INTEL CITY GATE · 2750m', '#0068b5', '#ffffff');
// Stamp the official Intel logo (assets/intellogo.png, supplied by the team)
// onto Chip's die, the billboards, crates and the finish banner.
{
  const stamp = (tex, img, x, y, w, h) => {
    const c = tex.image; if (!c || !c.getContext) return;
    c.getContext('2d').drawImage(img, x, y, w, h); tex.needsUpdate = true;
  };
  const ll = new THREE.TextureLoader();
  ll.load('assets/intellogo.png', (tex) => {
    const img = tex.image;
    const dc = dieTopTex.image;
    if (dc && dc.getContext) {
      const g = dc.getContext('2d');
      g.fillStyle = '#0a2c5e'; g.fillRect(54, 124, 148, 124);
      g.drawImage(img, 68, 130, 120, 120);
      dieTopTex.needsUpdate = true;
    }
    stamp(finishTex, img, 18, 68, 120, 120);
    stamp(M.ads[0].map, img, 18, 138, 118, 118);
    stamp(M.ads[1].map, img, 18, 138, 118, 118);
    stamp(M.ads[3].map, img, 18, 138, 118, 118);
    stamp(crateTex, img, 22, 22, 84, 84);
  });
}
function makeFinishGate(parent) {
  const g = new THREE.Group(); parent.add(g);
  for (const sx of [-1, 1]) {
    for (let i = 0; i < 6; i++)
      box(g, i % 2 ? M.tractorDark : M.white, 0.95, 1.0, 0.95, sx * 4.7, 0.5 + i * 1.0, 0);
    // big waving checkered flags on both pillars — unmistakable finish line
    makeCheckeredFlag(g, sx * 4.7, 6.0, 0, sx);
  }
  // checkered finish strip painted across the track under the gate
  put(g, G.plane, new THREE.MeshBasicMaterial({ map: checkerGroundTex }), 0, 0.07, 0, 8.4, 2.6, 1, -Math.PI / 2).castShadow = false;
  box(g, M.darkMetal, 11.2, 0.8, 0.9, 0, 6.1, 0);
  put(g, G.plane, new THREE.MeshBasicMaterial({ map: finishTex }), 0, 6.1, 0.48, 9.6, 1.9, 1);
  put(g, G.plane, new THREE.MeshBasicMaterial({ map: finishTex }), 0, 6.1, -0.48, 9.6, 1.9, 1, 0, Math.PI, 0);
  for (let i = 0; i <= 12; i++) {
    const x = -4.4 + i * 0.73, y = 5.55 - Math.sin((i / 12) * Math.PI) * 0.4;
    put(g, G.ball, [M.neonCyan, M.neonPink, M.neonAmber][i % 3], x, y, 0, 0.3, 0.36, 0.3);
  }
  return g;
}

// ---------------------------------------------------------------- player
const playerG = new THREE.Group(); scene.add(playerG);
// Chip — a heroic hovering Intel Core: PCB substrate, gold pins, glowing die.
const chipInner = new THREE.Group(); playerG.add(chipInner);
{
  const pcbMats = [M.chipPCBSide, M.chipPCBSide, M.chipPCBTop, M.chipPCBSide, M.chipPCBSide, M.chipPCBSide];
  const pcb = new THREE.Mesh(new RoundedBoxGeometry(1.12, 0.2, 1.12, 2, 0.05), pcbMats);
  pcb.castShadow = true; chipInner.add(pcb);
  const dieMats = [M.chipDieSide, M.chipDieSide, M.chipDieTop, M.chipDieSide, M.chipDieSide, M.chipDieSide];
  const die = new THREE.Mesh(new RoundedBoxGeometry(0.72, 0.22, 0.72, 2, 0.04), dieMats);
  die.position.y = 0.2; die.castShadow = true; chipInner.add(die);
  // gold pin rows on the underside edges
  for (const sx of [-1, 1]) for (let i = 0; i < 7; i++)
    box(chipInner, M.chipGold, 0.09, 0.12, 0.09, sx * 0.62, -0.08, -0.45 + i * 0.15);
  // rear tail-lights (facing the camera) + front headlights
  box(chipInner, M.laserRed, 0.22, 0.1, 0.06, -0.32, 0.02, 0.58);
  box(chipInner, M.laserRed, 0.22, 0.1, 0.06, 0.32, 0.02, 0.58);
  box(chipInner, M.lampGlow, 0.22, 0.1, 0.06, -0.32, 0.02, -0.58);
  box(chipInner, M.lampGlow, 0.22, 0.1, 0.06, 0.32, 0.02, -0.58);
  // side fins with neon tips
  for (const sx of [-1, 1]) {
    box(chipInner, M.chipDieSide, 0.3, 0.07, 0.55, sx * 0.72, 0.08, 0.1, 0, 0, sx * -0.18);
    put(chipInner, G.ball, M.neonCyan, sx * 0.88, 0.13, 0.1, 0.16, 0.16, 0.16);
  }
}
const thruster = put(chipInner, G.cone, M.neonCyan, 0, -0.32, 0, 0.5, 0.55, 0.5, Math.PI);
thruster.castShadow = false;
const thrusterGlow = new THREE.Sprite(new THREE.SpriteMaterial({ map: softTex, color: 0x55ccff, transparent: true, opacity: 0.5, blending: THREE.AdditiveBlending, depthWrite: false }));
thrusterGlow.scale.set(1.7, 1.7, 1); thrusterGlow.position.set(0, -0.35, 0); chipInner.add(thrusterGlow);
const shieldBubble = put(playerG, G.ball, new THREE.MeshBasicMaterial({ color: 0x4fd8ff, transparent: true, opacity: 0.18, depthWrite: false }), 0, 0.05, 0, 1.7, 1.45, 1.7);
shieldBubble.visible = false; shieldBubble.castShadow = false;
const playerLight = new THREE.PointLight(0x55ccff, 3, 7, 1.8); playerLight.position.set(0, 0.15, 0.4); playerG.add(playerLight);
const ringMat = new THREE.MeshBasicMaterial({ map: ringGlowTex, transparent: true, depthWrite: false, opacity: 0.95 });
const playerRing = put(scene, G.plane, ringMat, 0, 0.05, 0, 2.3, 2.3, 1);
playerRing.castShadow = false; playerRing.receiveShadow = false;
const playerShadow = disc(scene, M.shadow, 0.5, 0, 0.03, 0);

// ---------------------------------------------------------------- rain
const RAIN_N = 500;
const rainGeo = new THREE.BufferGeometry();
const rainPos = new Float32Array(RAIN_N * 3);
{
  const r = mulberry32(5);
  for (let i = 0; i < RAIN_N; i++) {
    rainPos[i * 3] = (r() - 0.5) * 26; rainPos[i * 3 + 1] = r() * 14; rainPos[i * 3 + 2] = -r() * 45 + 4;
  }
}
rainGeo.setAttribute('position', new THREE.BufferAttribute(rainPos, 3));
const rainPts = new THREE.Points(rainGeo, new THREE.PointsMaterial({
  color: 0xbfe3ff, size: 0.34, map: rainTex, transparent: true, opacity: 0, depthWrite: false, sizeAttenuation: true,
}));
scene.add(rainPts);

// Ambient drifting particles (petals / leaves / metro sparkles / fab dust)
const AMB_N = 260;
const ambGeo = new THREE.BufferGeometry();
const ambPos = new Float32Array(AMB_N * 3);
{
  const r = mulberry32(97);
  for (let i = 0; i < AMB_N; i++) {
    ambPos[i * 3] = (r() - 0.5) * 30; ambPos[i * 3 + 1] = r() * 10 + 0.3; ambPos[i * 3 + 2] = -r() * 50 + 5;
  }
}
ambGeo.setAttribute('position', new THREE.BufferAttribute(ambPos, 3));
const ambMat = new THREE.PointsMaterial({ color: 0xffb7d5, size: 0.17, map: softTex, transparent: true, opacity: 0.55, depthWrite: false });
const ambPts = new THREE.Points(ambGeo, ambMat);
scene.add(ambPts);
const AMB_COLORS = [new THREE.Color(0xffc98a), new THREE.Color(0xffffff), new THREE.Color(0x9fe8ff), new THREE.Color(0x7fffe0), new THREE.Color(0xc4b5fd)];

// ---------------------------------------------------------------- particles
const particles = [];
{
  const pGeo = new THREE.SphereGeometry(0.09, 6, 5);
  const pMats = [M.droplet, M.splashRing, M.white, M.hay, M.pinkA];
  for (let i = 0; i < 90; i++) {
    const m = new THREE.Mesh(pGeo, pMats[i % pMats.length]);
    m.visible = false; scene.add(m);
    particles.push({ m, vx: 0, vy: 0, vz: 0, life: 0 });
  }
}
function burst(x, y, z, n = 10, spread = 3, up = 4) {
  let made = 0;
  for (const p of particles) {
    if (p.life > 0) continue;
    p.life = 0.45 + Math.random() * 0.3;
    p.m.visible = true; p.m.position.set(x, y, z);
    p.vx = (Math.random() - 0.5) * spread * 2; p.vy = Math.random() * up; p.vz = (Math.random() - 0.5) * spread * 2;
    if (++made >= n) break;
  }
}

// ---------------------------------------------------------------- entities & rows
let entities = [];
let birds = [];
let nextRowIndex = 0;
const animatorsSeen = new Set();

function addEntity(obj, kind, x, z, extra = {}) {
  obj.position.set(x, extra.y ?? 0, z);
  scene.add(obj);
  const e = { obj, kind, x, z, lane: extra.lane ?? -1, r: extra.r ?? 0.8, passed: false, hit: false, used: false, ...extra, entZ: z };
  if (extra.y !== undefined) e.baseY = extra.y;
  entities.push(e);
  return e;
}
function clearWorld() {
  for (const e of entities) scene.remove(e.obj);
  for (const b of birds) scene.remove(b.mesh);
  entities = []; birds = [];
  animators.length = 0; windmillBlades.length = 0;
}

function biomeAt(dist) { return Math.floor(dist / BIOME_LEN) % 5; } // 0 docks, 1 arctic DC, 2 metro, 3 fab, 4 orbital

function buildRowDecor(g, biome, rowIndex, r, zLocal) {
  if (biome === 0) {
    // ---- Neon Docks: dusk harbor boardwalk, containers, cranes, boats ----
    plane(g, M.dockFloor, 48, SEG, 0, 0.0, zLocal);
    plane(g, M.conveyor, 8.2, SEG, 0, 0.02, zLocal);
    for (const sx of [-1, 1]) {
      box(g, M.neonAmber, 0.16, 0.14, SEG, sx * 4.05, 0.1, zLocal);
      plane(g, M.canalDeep, 6.5, SEG, sx * 10.8, 0.015, zLocal);
      // railing posts + rails along the water edge
      for (let i = 0; i < 4; i++) box(g, M.darkMetal, 0.13, 1.0, 0.13, sx * 4.7, 0.5, zLocal - SEG / 2 + 1.8 + i * 3.5);
      box(g, M.darkMetal, 0.1, 0.12, SEG, sx * 4.7, 0.98, zLocal);
      box(g, M.darkMetal, 0.08, 0.1, SEG, sx * 4.7, 0.55, zLocal);
      if (r() < 0.58) makeContainer(g, sx * (8.6 + r() * 2.6), zLocal + (r() - 0.5) * 6, sx, r);
      if (r() < 0.22) makeBoat(g, sx * (10.4 + r() * 1.2), zLocal + (r() - 0.5) * 7, sx, r);
      if (r() < 0.34) {
        put(g, G.cyl, M.darkMetal, sx * 4.9, 1.7, zLocal + (r() - 0.5) * 8, 0.13, 3.4, 0.13);
        put(g, G.ball, M.neonAmber, sx * 4.9, 3.5, zLocal, 0.36, 0.36, 0.36);
      }
      if (r() < 0.2) { const c = makeCrateStack(g, false); c.position.set(sx * 5.6, 0, zLocal + (r() - 0.5) * 8); }
    }
    if (rowIndex % 9 === 4) makeCrane(g, zLocal, rowIndex % 18 < 9 ? -1 : 1);
    if (rowIndex % 10 === 5) makeLanternString(g, zLocal);
  } else if (biome === 1) {
    // ---- Arctic Data Center: snowfield, ice road, server modules under aurora ----
    plane(g, M.snowGround, 48, SEG, 0, 0.0, zLocal);
    plane(g, M.iceRoad, 6.2, SEG, 0, 0.03, zLocal);
    for (const tx of [-0.95, 0.95]) plane(g, M.iceTrack, 0.34, SEG, tx, 0.045, zLocal);
    for (const sx of [-1, 1]) {
      if (r() < 0.85) makeSnowMound(g, sx * (4.3 + r() * 2.2), zLocal + (r() - 0.5) * 9, r);
      if (r() < 0.65) makePine(g, sx * (5.2 + r() * 3.2), zLocal + (r() - 0.5) * 9, r);
      if (r() < 0.45) makeIceCrystal(g, sx * (4.4 + r() * 2.4), zLocal + (r() - 0.5) * 8, r);
      if (r() < 0.6) makeServerRack(g, sx * (7.2 + r() * 2), zLocal + (r() - 0.5) * 7, sx);
      if (r() < 0.3) { const rk = put(g, G.ico, M.stoneWall, sx * (6 + r() * 4), 0.3, zLocal + (r() - 0.5) * 9, 1.6 + r(), 1 + r() * 0.6, 1.4 + r()); rk.rotation.y = r() * 3; }
      if (r() < 0.16) makeIgloo(g, sx * 9.5, zLocal + (r() - 0.5) * 6, sx);
      if (r() < 0.14) makeAntennaMast(g, sx * (8 + r() * 2), zLocal + (r() - 0.5) * 8, r);
      if (r() < 0.28) makeLamp(g, sx * 4.6, zLocal + (r() - 0.5) * 8);
      if (r() < 0.18) { const c = makeCrateStack(g, false); c.position.set(sx * 5.4, 0, zLocal + (r() - 0.5) * 7); }
    }
    if (rowIndex % 7 === 3) makeCoolingFan(g, rowIndex % 14 < 7 ? -8.6 : 8.6, zLocal, rowIndex % 14 < 7 ? -1 : 1);
    if (rowIndex % 9 === 5) {
      for (const sx of [-1, 1]) makeIceCrystal(g, sx * 4.5, zLocal, r);
      box(g, M.crystal, 9.6, 0.45, 0.45, 0, 3.4, zLocal);
    }
  } else if (biome === 2) {
    // ---- Intel Metro: neon avenue, glass towers with Intel adverts, monorail ----
    plane(g, M.asphalt, 48, SEG, 0, 0.0, zLocal);
    plane(g, M.conveyor, 8.2, SEG, 0, 0.02, zLocal);
    for (let i = 0; i < 4; i++) plane(g, M.white, 0.3, 1.7, 0, 0.045, zLocal - SEG / 2 + 1.8 + i * 3.5);
    for (const sx of [-1, 1]) {
      plane(g, M.white, 0.16, SEG, sx * 3.8, 0.04, zLocal);
      box(g, M.sidewalk, 3.4, 0.16, SEG, sx * 5.9, 0.08, zLocal);
      if (r() < 0.66) makeBuilding(g, sx * (11.5 + r() * 4.5), zLocal + (r() - 0.5) * 5, sx, r);
      if (r() < 0.34) makeTree(g, sx * 5.6, zLocal + (r() - 0.5) * 8, [M.leafGreen, M.pinkA], 0.65);
      if (r() < 0.4) {
        put(g, G.cyl, M.darkMetal, sx * 4.6, 2.2, zLocal + (r() - 0.5) * 6, 0.14, 4.4, 0.14);
        put(g, G.ball, M.neonCyan, sx * 4.6, 4.5, zLocal, 0.4, 0.4, 0.4);
      }
      if (r() < 0.2) { const c = makeCrateStack(g, false); c.position.set(sx * 5.2, 0.16, zLocal + (r() - 0.5) * 7); }
    }
    if (rowIndex % 4 === 1) makeMonorailBeam(g, zLocal);
    if (rowIndex % 6 === 3) {
      put(g, G.cyl, M.darkMetal, -4.4, 2.6, zLocal, 0.16, 5.2, 0.16);
      box(g, M.darkMetal, 2.6, 0.2, 0.2, -3.4, 5.1, zLocal);
      box(g, M.tractorDark, 0.55, 1.5, 0.4, -2.3, 4.3, zLocal);
      put(g, G.ball, M.laserRed, -2.3, 4.75, zLocal + 0.24, 0.3, 0.3, 0.18);
      put(g, G.ball, M.neonAmber, -2.3, 4.3, zLocal + 0.24, 0.3, 0.3, 0.18);
      put(g, G.ball, M.sheep, -2.3, 3.85, zLocal + 0.24, 0.3, 0.3, 0.18);
    }
  } else if (biome === 3) {
    // ---- Chip Fab: dusk cleanroom campus, circuit floor, racks, robot arms ----
    plane(g, M.circuitFloor, 44, SEG, 0, 0.0, zLocal);
    plane(g, M.conveyor, 6.6, SEG, 0, 0.03, zLocal);
    for (let i = 0; i < 8; i++) box(g, M.darkMetal, 6.6, 0.05, 0.32, 0, 0.07, zLocal - SEG / 2 + 0.9 + i * 1.75);
    for (const sx of [-1, 1]) {
      box(g, M.neonCyan, 0.14, 0.12, SEG, sx * 3.5, 0.12, zLocal);
      if (r() < 0.6) makeServerRack(g, sx * (6.4 + r() * 1.6), zLocal + (r() - 0.5) * 7, sx);
      if (r() < 0.32) makeWaferStack(g, sx * (4.7 + r() * 1.2), zLocal + (r() - 0.5) * 8, r);
      if (r() < 0.22) { const c = makeCrateStack(g, true); c.position.set(sx * 5.6, 0, zLocal + (r() - 0.5) * 7); }
      if (r() < 0.3) makeTree(g, sx * (8 + r() * 3), zLocal + (r() - 0.5) * 8, [M.leafGreen], 0.7);
    }
    if (rowIndex % 6 === 2) makeRobotArm(g, rowIndex % 12 < 6 ? -5.6 : 5.6, zLocal, rowIndex % 12 < 6 ? -1 : 1, r);
    if (rowIndex % 16 === 7) makeGiantChip(g, rowIndex % 32 < 16 ? -10.5 : 10.5, zLocal, rowIndex % 32 < 16 ? -1 : 1);
    if (rowIndex % 3 === 0) {
      for (const sx of [-1, 1]) put(g, G.cyl, M.darkMetal, sx * 6.6, 3.6, zLocal, 0.35, 7.2, 0.35);
      box(g, M.darkMetal, 13.8, 0.4, 0.6, 0, 7.2, zLocal);
      box(g, M.lampGlow, 9.5, 0.18, 0.4, 0, 6.95, zLocal);
      box(g, M.neonCyan, 13.8, 0.09, 0.1, 0, 6.78, zLocal + 0.32);
    }
    if (rowIndex % 11 === 5) {
      const ad = M.ads[(r() * M.ads.length) | 0];
      box(g, M.darkMetal, 6.4, 2.9, 0.25, 0, 8.6, zLocal - 6.5);
      put(g, G.plane, ad, 0, 8.6, zLocal - 6.34, 6.0, 2.5, 1);
    }
  } else {
    // ---- Orbital Quantum Lab: starfield launch field in the Fab aesthetic ----
    plane(g, M.circuitFloor, 46, SEG, 0, 0.0, zLocal);
    plane(g, M.conveyor, 7.4, SEG, 0, 0.03, zLocal);
    for (let i = 0; i < 8; i++) box(g, M.darkMetal, 7.4, 0.05, 0.32, 0, 0.07, zLocal - SEG / 2 + 0.9 + i * 1.75);
    for (const sx of [-1, 1]) {
      box(g, M.neonPink, 0.14, 0.12, SEG, sx * 3.85, 0.12, zLocal);
      if (r() < 0.5) makeServerRack(g, sx * (6.6 + r() * 1.6), zLocal + (r() - 0.5) * 7, sx);
      if (r() < 0.26) makeWaferStack(g, sx * (4.9 + r() * 1.2), zLocal + (r() - 0.5) * 8, r);
      if (r() < 0.2) { const c = makeCrateStack(g, true); c.position.set(sx * 5.8, 0, zLocal + (r() - 0.5) * 7); }
    }
    if (rowIndex % 6 === 2) makeRobotArm(g, rowIndex % 12 < 6 ? -5.8 : 5.8, zLocal, rowIndex % 12 < 6 ? -1 : 1, r);
    if (rowIndex % 13 === 6) makeRocket(g, rowIndex % 26 < 13 ? -11.5 : 11.5, zLocal, rowIndex % 26 < 13 ? -1 : 1, r);
    if (rowIndex % 8 === 3) makeDish(g, rowIndex % 16 < 8 ? -7.6 : 7.6, zLocal + 1, r);
    if (rowIndex % 15 === 9) makeHoloPlanet(g, rowIndex % 30 < 15 ? -9.5 : 9.5, zLocal, r);
    if (rowIndex % 18 === 11) makeGiantChip(g, rowIndex % 36 < 18 ? -10.5 : 10.5, zLocal, rowIndex % 36 < 18 ? -1 : 1);
    if (rowIndex % 3 === 0) {
      for (const sx of [-1, 1]) put(g, G.cyl, M.darkMetal, sx * 6.8, 3.6, zLocal, 0.35, 7.2, 0.35);
      box(g, M.darkMetal, 14.2, 0.4, 0.6, 0, 7.2, zLocal);
      box(g, M.lampGlow, 9.5, 0.18, 0.4, 0, 6.95, zLocal);
      box(g, M.neonPink, 14.2, 0.09, 0.1, 0, 6.78, zLocal + 0.32);
    }
  }
}

function spawnRow(rowDist) {
  const rowIndex = Math.round(rowDist / SEG);
  const r = mulberry32(rowIndex * 7919 + 104729);
  const z = -(rowDist - S.distance);
  const biome = biomeAt(rowDist);
  const g = new THREE.Group(); g.position.z = z; scene.add(g);
  buildRowDecor(g, biome, rowIndex, r, 0);
  const ent = { obj: g, kind: 'row', x: 0, z, r: 0, passed: false, hit: false, rowDist };
  entities.push(ent);

  const diff = ai.outputs.difficulty;
  const grace = rowDist < 45;
  // --- ramp rows (arc of Core Cells over a chevron ramp, like the reference) ---
  const wantRamp = !grace && r() < 0.16 && rowDist - S.lastRampDist > 70;
  if (wantRamp) {
    S.lastRampDist = rowDist;
    const lane = (r() * 3) | 0;
    const ramp = makeRamp(new THREE.Group());
    addEntity(ramp, 'ramp', LANES[lane], z - 1, { lane, r: 1.3 });
    for (let i = 0; i < 5; i++) {
      const d = makeCoreCell(new THREE.Group());
      const y = 1.1 + Math.sin((i / 4) * Math.PI) * 1.5;
      addEntity(d.g, 'drop', LANES[lane], z - 4.6 + i * 2.1, { lane, r: 0.55, y, core: d.core });
    }
    if (!S.rampHintShown && S.mode === 'playing') {
      S.rampHintShown = true;
      showToast('Nice — ramps launch you into the air for bonus Core Cells!');
    }
    return;
  }
  // --- obstacle rows (fair: never blocks all 3 lanes, gaps scaled by difficulty) ---
  const prog = clamp(S.distance / WIN_DIST, 0, 1); // later districts get denser + faster
  const obstacleChance = grace ? 0 : 0.26 + diff * 0.42 + prog * 0.16;
  const gapNeeded = Math.max(9, 30 - diff * 16 - prog * 6);
  if (!grace && r() < obstacleChance && rowDist - S.lastObstacleDist > gapNeeded) {
    S.lastObstacleDist = rowDist;
    const flood = ai.outputs.flood;
    // AI-weighted lane choice: the lane predicted to flood most is the likeliest hazard lane
    const weights = flood.map((f) => f + 0.25);
    let pick = r() * weights.reduce((a, b) => a + b, 0), lane = 0;
    for (let i = 0; i < 3; i++) { pick -= weights[i]; if (pick <= 0) { lane = i; break; } }
    const blocked = [lane];
    if (diff > 0.45 && r() < 0.45) {
      const others = [0, 1, 2].filter((l) => l !== lane);
      blocked.push(others[(r() * 2) | 0]);
    }
    for (const bl of blocked) {
      const roll = r();
      if (biome <= 2 && roll < 0.24) {
        // Metro drone: flies at jump height — stay LOW to pass under it
        addEntity(makeDrone(new THREE.Group()), 'drone', LANES[bl], z,
          { lane: bl, r: 1.05, dir: r() < 0.5 ? -1 : 1, baseX: LANES[bl], seed: r() * 9, y: 1.35 });
      } else if (biome >= 3 && roll < 0.26) {
        // Fab sweeper bot: patrols sideways across its lane
        addEntity(makeSweeperBot(new THREE.Group()), 'sweeper', LANES[bl], z,
          { lane: bl, r: 1.0, baseX: LANES[bl], seed: r() * 9 });
      } else if (flood[bl] > 0.5 && roll < 0.72) {
        addEntity(makeFlood(new THREE.Group(), biome >= 3 ? M.coolant : biome === 1 ? M.icePatch : biome === 0 ? M.oilSlick : M.flood), 'flood', LANES[bl], z, { lane: bl, r: 1.25 });
        S.garbageLevel[bl] = clamp(S.garbageLevel[bl] + 0.1, 0, 1);
      } else if (roll < 0.62) {
        const maker = biome >= 1 ? () => makeCrateStack(new THREE.Group(), biome >= 3)
          : () => makeGarbage(new THREE.Group());
        addEntity(maker(), 'garbage', LANES[bl], z, { lane: bl, r: 1.05 });
        S.garbageLevel[bl] = clamp(S.garbageLevel[bl] + 0.3, 0, 1);
        ai.setGarbage(bl, S.garbageLevel[bl]);
      } else {
        const maker = biome >= 3 ? () => makeLaserBarrier(new THREE.Group()) : () => makeBarrier(new THREE.Group());
        addEntity(maker(), 'barrier', LANES[bl], z, { lane: bl, r: 1.15 });
      }
    }
  }
  // --- Core Cell lines ---
  if (!grace && r() < 0.6) {
    const lane = (r() * 3) | 0;
    const n = 3 + ((r() * 3) | 0);
    for (let i = 0; i < n; i++) {
      const d = makeCoreCell(new THREE.Group());
      addEntity(d.g, 'drop', LANES[lane], z - 3 + i * 2.2, { lane, r: 0.55, y: 0.95, core: d.core });
    }
  }
  // --- boost pads: drive over them for a risky speed burst ---
  if (!grace && r() < 0.1 && rowDist - S.lastBoostDist > 200) {
    S.lastBoostDist = rowDist;
    const lane = (r() * 3) | 0;
    addEntity(makeBoostPad(new THREE.Group()), 'boost', LANES[lane], z, { lane, r: 1.2 });
  }
  // --- powerups: shield core / magnet (rare, alternating) ---
  if (!grace && r() < 0.07 && rowDist - S.lastPowerDist > 230) {
    S.lastPowerDist = rowDist;
    const kind = r() < 0.5 ? 'shield' : 'magnet';
    const lane = (r() * 3) | 0;
    const pu = makePowerup(new THREE.Group(), kind);
    addEntity(pu, 'powerup', LANES[lane], z, { lane, r: 0.7, y: 1.05, power: kind, core: pu });
  }
}

// ---------------------------------------------------------------- events: train / tractor / flock
function spawnTrain() {
  const train = makeTrain();
  train.position.set(-7.4, 0.28, VIEW_Z - 30);
  const e = addEntity(train, 'train', -7.4, VIEW_Z - 30, { r: 0, selfSpeed: 15 });
  e.obj.position.x = -7.4;
  if (S.mode === 'playing') showBanner('A train is passing on the embankment to your left.', 2200);
}
function spawnMonorail() {
  const train = makeTrain(true);
  train.position.set(0, 7.65, VIEW_Z - 40);
  addEntity(train, 'monorail', 0, VIEW_Z - 40, { r: 0, selfSpeed: 24 });
  if (S.mode === 'playing') showBanner('🚝 The Metro monorail is passing overhead.', 2000);
}
function spawnTractor() {
  const fromLeft = Math.random() < 0.5;
  const t = makeTractor(new THREE.Group());
  const e = addEntity(t, 'tractor', fromLeft ? -9.5 : 9.5, -72, { r: 1.7, dir: fromLeft ? 1 : -1, selfSpeed: 0 });
  e.obj.rotation.y = fromLeft ? Math.PI / 2 : -Math.PI / 2;
  if (S.mode === 'playing') showBanner('🚜 Careful — a tractor is crossing the road!', 2400);
}
function spawnTrainCrossing() {
  const dir = Math.random() < 0.5 ? 1 : -1;
  const train = makeTrainCrossing(new THREE.Group());
  const e = addEntity(train, 'trainx', dir > 0 ? -30 : 30, -66, { r: 0, dir, selfSpeed: 0 });
  e.obj.rotation.y = dir > 0 ? 0 : Math.PI;
  SoundFX.horn();
  if (S.mode === 'playing') showBanner('🚆 A train is crossing! Brake to wait, jump the low flatcar, or slip through a gap.', 3200);
}
function spawnBoostPad(z = -42, x = 0) {
  addEntity(makeBoostPad(new THREE.Group()), 'boost', x, z, { r: 1.2 });
}
function spawnDrone() {
  addEntity(makeDrone(new THREE.Group()), 'drone', -1.5, -55, { r: 1.05, dir: 1, baseX: -1.5, seed: 2, y: 1.35 });
}
function spawnSweeper() {
  addEntity(makeSweeperBot(new THREE.Group()), 'sweeper', 0, -55, { r: 1.0, baseX: 0, seed: 1 });
}
function spawnPowerup(kind = 'shield') {
  const pu = makePowerup(new THREE.Group(), kind);
  addEntity(pu, 'powerup', 0, -32, { r: 0.7, y: 1.05, power: kind, core: pu });
}
function spawnFlock() {
  const n = 6 + ((Math.random() * 4) | 0);
  for (let i = 0; i < n; i++) {
    const mesh = makeChicken(new THREE.Group());
    const b = {
      mesh, x: -3.5 + Math.random() * 7, z: -58 - Math.random() * 10,
      vx: (Math.random() - 0.5) * 2, vz: (Math.random() - 0.5) * 2,
      seed: Math.random() * 10, wobble: Math.random() * 9, hop: 0, hitCd: 0,
    };
    mesh.position.set(b.x, 0, b.z);
    scene.add(mesh);
    birds.push(b);
  }
  if (S.mode === 'playing') showToast('🐔 Chickens ahead — they will scatter as you get close.');
}

// ---------------------------------------------------------------- input
const keys = new Set();
let jumpQueued = false, jumpHeldVia = false;
const touch = { left: false, right: false, brake: false };
let drag = null;

addEventListener('keydown', (ev) => {
  SoundFX.ensure();
  if (['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'Space'].includes(ev.code)) ev.preventDefault();
  if (ev.repeat) return;
  keys.add(ev.code);
  if (ev.code === 'Space' || ev.code === 'ArrowUp' || ev.code === 'KeyW') jumpQueued = true;
  if (ev.code === 'KeyP' || ev.code === 'Escape') togglePause();
  if (ev.code === 'KeyM') toggleSound();
  if (ev.code === 'Enter' && S.mode === 'menu') startGame();
});
addEventListener('keyup', (ev) => keys.delete(ev.code));

renderer.domElement.addEventListener('pointerdown', (ev) => {
  SoundFX.ensure();
  if (S.mode !== 'playing') return;
  drag = { id: ev.pointerId, startX: ev.clientX, startPX: S.px, startT: performance.now(), moved: false };
  renderer.domElement.setPointerCapture(ev.pointerId);
});
renderer.domElement.addEventListener('pointermove', (ev) => {
  if (!drag || ev.pointerId !== drag.id) return;
  const dx = ev.clientX - drag.startX;
  if (Math.abs(dx) > 6) drag.moved = true;
  drag.targetPX = clamp(drag.startPX + dx * 0.022, -3.2, 3.2);
});
const endDrag = (ev) => {
  if (!drag || ev.pointerId !== drag.id) return;
  if (!drag.moved && performance.now() - drag.startT < 250) jumpQueued = true; // tap = jump
  drag = null;
};
renderer.domElement.addEventListener('pointerup', endDrag);
renderer.domElement.addEventListener('pointercancel', endDrag);

function bindHold(id, on, off) {
  const el = $(id);
  el.addEventListener('pointerdown', (e) => { e.preventDefault(); SoundFX.ensure(); on(); });
  for (const t of ['pointerup', 'pointerleave', 'pointercancel']) el.addEventListener(t, off);
}
bindHold('tLeft', () => touch.left = true, () => touch.left = false);
bindHold('tRight', () => touch.right = true, () => touch.right = false);
bindHold('tBrake', () => touch.brake = true, () => touch.brake = false);
bindHold('tJump', () => jumpQueued = true, () => {});

function readSteer() {
  if (S.mode === 'menu' || demoMode) return autopilotSteer();
  let s = 0;
  if (keys.has('ArrowLeft') || keys.has('KeyA') || touch.left) s -= 1;
  if (keys.has('ArrowRight') || keys.has('KeyD') || touch.right) s += 1;
  const pads = navigator.getGamepads?.() || [];
  const gp = pads && [...pads].find((p) => p && p.connected);
  let jumpPad = false;
  if (gp) {
    const ax = gp.axes[0] || 0;
    if (Math.abs(ax) > 0.25) s = ax;
    jumpPad = !!(gp.buttons[0]?.pressed || gp.buttons[7]?.pressed);
    if (gp.buttons[2]?.pressed) touch.brake = true; else if (!keys.has('ArrowDown')) touch.brake = touch.brake && false;
  }
  if (jumpPad && !jumpHeldVia) jumpQueued = true;
  jumpHeldVia = jumpPad;
  return s;
}
function autopilotSteer() {
  // attract/demo driver: seek Core Cells, dodge imminent hazards, use ramps
  let target = 0, bestDrop = null, danger = null;
  for (const e of entities) {
    if (e.z < -34 || e.z > 1) continue;
    if (e.kind === 'drop' && !e.hit && (!bestDrop || e.z > bestDrop.z)) bestDrop = e;
    if ((e.kind === 'garbage' || e.kind === 'barrier' || e.kind === 'tractor' || e.kind === 'sweeper' || e.kind === 'drone') && !e.hit) {
      if (!danger || e.z > danger.z) danger = e;
    }
    if (e.kind === 'ramp' && !e.used && e.z > -14) target = e.x;
  }
  if (danger && danger.z > -16) {
    target = danger.x <= 0 ? danger.x + 2.2 : danger.x - 2.2;
    if (danger.kind === 'barrier' && danger.z > -6) jumpQueued = true;
  } else if (bestDrop) target = bestDrop.x;
  if (danger && danger.z > -5 && Math.abs(danger.x - S.px) < 0.8 && danger.kind === 'garbage') jumpQueued = true;
  return clamp((target - S.px) * 0.9, -1, 1);
}

// ---------------------------------------------------------------- UI helpers
let bannerTimer = null, toastTimer = null;
function showBanner(text, dur = 2600) {
  const b = $('banner'); b.textContent = text; b.classList.remove('hidden');
  clearTimeout(bannerTimer); bannerTimer = setTimeout(() => b.classList.add('hidden'), dur);
}
function showToast(text, dur = 2400) {
  const t = $('toast'); t.textContent = text; t.classList.remove('hidden');
  clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.add('hidden'), dur);
}
function toggleSound() {
  SoundFX.ensure();
  SoundFX.muted = !SoundFX.muted;
  $('btnSound').textContent = SoundFX.muted ? '🔇' : '🔊';
  if (SoundFX.master) SoundFX.master.gain.value = SoundFX.muted ? 0 : 0.9;
  if (SoundFX.muted && SoundFX.rainGain) SoundFX.rainGain.gain.value = 0;
}
function togglePause() {
  if (S.mode === 'playing') { S.mode = 'paused'; $('pauseMenu').classList.remove('hidden'); }
  else if (S.mode === 'paused') { S.mode = 'playing'; $('pauseMenu').classList.add('hidden'); }
}

// ---------------------------------------------------------------- game flow
function resetRun() {
  clearWorld();
  Object.assign(S, {
    time: 0, distance: 0, speed: 12, px: 0, vx: 0, py: 0, vy: 0, grounded: true,
    score: 0, cleaned: 0, crashes: 0, nearMisses: 0, resilience: 100,
    invulnUntil: -1, crashSlowUntil: -1, shake: 0,
    rain: 0, rainTarget: 0, stormTimer: 16, stormEnd: 0,
    nextRowDist: 0, lastObstacleDist: -999, lastRampDist: -999,
    nextTrainAt: 380, nextTractorAt: 240, nextFlockAt: 200, nextMonorailAt: 1250,
    aiTimer: 0, events: { crash: [], collect: [], near: [] },
    garbageLevel: [0.1, 0.05, 0.15], rampHintShown: false, overShown: false,
    combo: 0, comboUntil: 0, bestCombo: 0, level: 1,
    shield: false, magnetUntil: 0, boostUntil: 0, lastBoostDist: -999, lastPowerDist: -999,
    finished: false, finishSpawned: false, finishWarned: false, finalStormWarned: false,
    missionsDone: {}, lastZone: -1,
  });
  ai.reset();
  nextRowIndex = 0;
  while (S.nextRowDist < S.distance + VIEW_Z * -1 + SEG) {
    spawnRow(S.nextRowDist); S.nextRowDist += SEG;
  }
  updateHUD(true);
}
let coachDone = false;
function startGame() {
  SoundFX.ensure();
  SoundFX.startMusic();
  SoundFX.bong(0.05);
  syncOptions();
  resetRun();
  S.mode = 'playing';
  $('menu').classList.add('hidden');
  $('pauseMenu').classList.add('hidden');
  $('overMenu').classList.add('hidden');
  $('winMenu').classList.add('hidden');
  $('hud').classList.remove('hidden');
  showBanner('Off you go! Collect Core Energy and race to the checkered flags 🏁', 2800);
  if (!coachDone) {
    coachDone = true;
    setTimeout(() => { if (S.mode === 'playing') showToast('Steer with ← and → — or just drag on touch screens 🙂', 3800); }, 3200);
    setTimeout(() => { if (S.mode === 'playing') showToast('Press Space (or tap Jump) to hop — ramps send you flying!', 3800); }, 7600);
    setTimeout(() => { if (S.mode === 'playing') showToast('Collect Core Cells to build a combo — and mind your hearts!', 3800); }, 12000);
  }
}
function toMenu() {
  SoundFX.stopMusic();
  S.mode = 'menu';
  $('overMenu').classList.add('hidden'); $('pauseMenu').classList.add('hidden'); $('winMenu').classList.add('hidden');
  $('hud').classList.add('hidden'); $('menu').classList.remove('hidden');
  resetRun();
}
function statsHTML() {
  const elapsed = `${Math.floor(S.time / 60)}:${String(Math.floor(S.time % 60)).padStart(2, '0')}`;
  return [
    [`${Math.floor(S.distance).toLocaleString()} m`, `in ${elapsed}`],
    [S.score.toLocaleString(), 'points'],
    [S.cleaned, `Core Cells collected · best combo x${S.bestCombo}`],
  ].map(([v, l]) => `<div><b>${v}</b><small>${l}</small></div>`).join('');
}
function rankFor() {
  const v = S.score + S.resilience * 8 + S.bestCombo * 5;
  return v >= 3800 ? 'S' : v >= 2600 ? 'A' : v >= 1600 ? 'B' : 'C';
}
function winRun() {
  if (S.mode !== 'playing') return;
  S.mode = 'won';
  S.finished = true;
  S.score += 500;
  burst(S.px, 2, -2, 30, 5, 7);
  SoundFX.win();
  showBanner('🎉 You made it! Chip crossed the finish gate!', 3400);
  setTimeout(() => {
    if (S.mode !== 'won') return;
    $('winRank').textContent = rankFor();
    $('winStats').innerHTML = statsHTML();
    $('winMenu').classList.remove('hidden');
  }, 1500);
}
function continueEndless() {
  $('winMenu').classList.add('hidden');
  S.mode = 'playing';
  S.rainTarget = 0; S.stormTimer = 14;
  SoundFX.ensure(); SoundFX.startMusic();
  showBanner('Endless mode — how far can you go? Keep it up! ∞', 3000);
}
function gameOver() {
  if (S.mode !== 'playing') return;
  S.mode = 'over';
  burst(S.px, 0.6, 0, 22, 4, 6);
  SoundFX.crash();
  SoundFX.stopMusic();
  setTimeout(() => SoundFX.tone(220, 0.5, 'triangle', 0.14, -90), 250);
  setTimeout(() => {
    if (S.mode !== 'over' || S.overShown) return;
    S.overShown = true;
    $('overBlurb').textContent = S.distance > 2400
      ? 'So close to the finish gate — Chip overheated right at the end. One more try?'
      : S.distance > 1200
        ? 'You made it deep into the districts before overheating. Chip gave it everything!'
        : 'Chip overheated — don\'t worry, have another go and beat your distance.';
    $('finalStats').innerHTML = statsHTML();
    $('overMenu').classList.remove('hidden');
  }, 900);
}
function syncOptions() {
  opts.assist = $('optAssist').checked;
  opts.contrast = $('optContrast').checked;
  opts.large = $('optLarge').checked;
  opts.calm = $('optCalm').checked;
  document.body.classList.toggle('large-text', opts.large);
  document.body.classList.toggle('calm', opts.calm);
  for (const m of hazardMats) {
    if (opts.contrast) { m.emissive.setHex(m === M.flood ? 0x8a1414 : 0x7a2d08); m.emissiveIntensity = 1.1; }
    else if (m === M.flood) { m.emissive.setHex(0x0d4d7a); m.emissiveIntensity = 0.35; }
    else { m.emissive.setHex(0x000000); m.emissiveIntensity = 0; }
  }
}
for (const id of ['optAssist', 'optContrast', 'optLarge', 'optCalm'])
  $(id).addEventListener('change', syncOptions);

$('btnStart').addEventListener('click', startGame);
$('btnAgain').addEventListener('click', startGame);
$('btnWinAgain').addEventListener('click', startGame);
$('btnContinue').addEventListener('click', continueEndless);
$('btnWinMenu').addEventListener('click', toMenu);
$('btnResume').addEventListener('click', togglePause);
$('btnRestart1').addEventListener('click', startGame);
$('btnMenu1').addEventListener('click', toMenu);
$('btnMenu2').addEventListener('click', toMenu);
$('btnPause').addEventListener('click', togglePause);
$('btnSound').addEventListener('click', () => { SoundFX.ensure(); toggleSound(); });
$('btnFull').addEventListener('click', () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $('scene').requestFullscreen?.().catch(() => {});
});
document.addEventListener('visibilitychange', () => {
  if (document.hidden && S.mode === 'playing') togglePause();
});

// ---------------------------------------------------------------- events & rates
function pushEvent(kind) {
  const arr = S.events[kind]; arr.push(S.time);
  while (arr.length && S.time - arr[0] > 20) arr.shift();
}
function pruneEvents() {
  for (const k of Object.keys(S.events))
    while (S.events[k].length && S.time - S.events[k][0] > 20) S.events[k].shift();
}
function rate(kind, scale) { return clamp(S.events[kind].length / scale, 0, 1); }

const CRASH_MSGS = {
  barrier: 'Ouch! That barrier cost a heart — try jumping it next time!',
  drone: 'Careful! Drones fly at jumping height, so stay low underneath them.',
  tractor: 'Careful — a tractor is crossing!',
  train: 'That was the train! Next time, brake and let it pass.',
};
function crash(kind) {
  if (S.mode === 'menu' || demoMode) return;
  if (S.time < S.invulnUntil || S.mode !== 'playing') return;
  S.invulnUntil = S.time + 0.7; // short grace — back-to-back obstacles still bite
  if (S.shield) {
    S.shield = false;
    burst(S.px, 0.8, -0.5, 18, 3, 5);
    SoundFX.tone(520, 0.25, 'triangle', 0.2);
    showToast('Phew! Your shield took that hit for you. 🛡️');
    spawnPopup('Shield saved you!', 'gold');
    return;
  }
  S.crashSlowUntil = S.time + 1.6;
  S.crashes++; pushEvent('crash');
  S.combo = 0;
  S.resilience = clamp(S.resilience - 20, 0, 100); // exactly one heart
  S.shake = 0.5;
  burst(S.px, 0.7, -0.5, 14, 3, 4);
  SoundFX.crash();
  showToast(CRASH_MSGS[kind] || 'Ouch! That cost Chip a heart.');
  spawnPopup('Ouch! −1 heart', 'bad');
  updateHUD(true);
  if (S.resilience <= 0) gameOver();
}
function comboMult() { return clamp(1 + Math.floor(S.combo / 5), 1, 5); }
function smashThrough(e) {
  // Boosting through crates/barriers: smash them, bonus points, tiny shake.
  e.obj.visible = false;
  burst(e.x, 0.8, e.z, 16, 4, 5);
  SoundFX.smash();
  S.shake = Math.max(S.shake, 0.22);
  if (S.mode === 'playing') {
    S.score += 15;
    spawnPopup('SMASH +15', 'gold');
  }
}
function scorePopupAt(x, y, z, text, cls = '') {
  try {
    const v = new THREE.Vector3(x, y, z).project(camera);
    if (v.z > 1) return;
    spawnPopup(text, cls, (v.x * 0.5 + 0.5) * innerWidth, (-v.y * 0.5 + 0.5) * innerHeight);
  } catch (e) { /* projection is decorative */ }
}
function spawnPopup(text, cls = '', px = null, py = null) {
  if (S.mode === 'menu') return;
  const box = $('popups');
  if (!box || box.children.length > 14) return;
  const el = document.createElement('div');
  el.className = 'pop ' + cls; el.textContent = text;
  el.style.left = (px ?? innerWidth / 2) + 'px';
  el.style.top = (py ?? innerHeight * 0.42) + 'px';
  box.appendChild(el);
  setTimeout(() => el.remove(), 950);
}
const MISSIONS = [
  { id: 'clean10', label: 'Collect 10 Core Cells', check: () => S.cleaned >= 10, reward: 100 },
  { id: 'near3', label: 'Near-miss 3 hazards', check: () => S.nearMisses >= 3, reward: 150 },
  { id: 'metro', label: 'Reach Intel Metro', check: () => S.distance >= 1100, reward: 200 },
  { id: 'clean40', label: 'Collect 40 Core Cells', check: () => S.cleaned >= 40, reward: 300 },
  { id: 'fab', label: 'Reach the Chip Fab', check: () => S.distance >= 1650, reward: 300 },
  { id: 'orbital', label: 'Reach the Orbital Lab', check: () => S.distance >= 2200, reward: 350 },
];
function checkMissions() {
  if (S.mode !== 'playing') return;
  for (const m of MISSIONS) {
    if (!S.missionsDone[m.id] && m.check()) {
      S.missionsDone[m.id] = true;
      S.score += m.reward;
      SoundFX.powerup();
      showToast(`Mission complete: ${m.label} (+${m.reward} points) 🎉`);
      spawnPopup(`+${m.reward} MISSION`, 'gold');
    }
  }
  const lvl = 1 + Math.floor(S.cleaned / 10);
  if (lvl > S.level) {
    S.level = lvl;
    showToast(`Level ${lvl} reached — Chip's core is burning brighter!`);
    SoundFX.levelup();
    spawnPopup(`LEVEL ${lvl}`, 'gold');
    burst(S.px, 1, 0, 16, 3, 5);
  }
}

// ---------------------------------------------------------------- main update
function update(dt) {
  const playing = S.mode === 'playing';
  const attract = S.mode === 'menu' || demoMode;
  S.time += dt;
  pruneEvents();

  // --- AI director tick (2×/s) ---
  S.aiTimer += dt;
  if (S.aiTimer >= 0.5) {
    S.aiTimer = 0;
    const crashDelivery = rate('crash', 4), collectDelivery = rate('collect', 12), nearDelivery = rate('near', 8);
    const bz = biomeAt(S.distance);
    ai.update({
      speed: S.speed, playerX: S.px,
      crashRate: attract ? 0.15 : crashDelivery,
      collectRate: attract ? 0.55 : collectDelivery,
      nearMissRate: attract ? 0.3 : nearDelivery,
      rain: S.rain, biome: (bz === 1 || bz === 3) ? 1 : 0, dt: 0.5,
    });
    for (let i = 0; i < 3; i++) ai.setGarbage(i, S.garbageLevel[i]);
    SoundFX.setRain(S.rain);
  }

  // --- storm cycle ---
  S.stormTimer -= dt;
  const stormByBiome = [
    ['Oh no, a storm is rolling in over the harbor — puddles ahead!', 0.85],
    ['Brrr — a snow flurry is picking up. The ice is slippery!', 0.55],
    ['Rain over Metro — watch out for flooded lanes!', 0.7],
    ['A mist surge in the Fab — coolant puddles are rising.', 0.4],
    ['A solar storm crackles over the Lab — stay sharp!', 0.5],
  ];
  if (S.rainTarget === 0 && S.stormTimer <= 0) {
    const st = stormByBiome[biomeAt(S.distance)];
    S.rainTarget = st[1];
    S.stormEnd = S.time + 9 + Math.random() * 5;
    if (playing) showBanner(st[0], 3000);
  }
  if (S.rainTarget > 0 && S.time > S.stormEnd) {
    S.rainTarget = 0; S.stormTimer = 24 + Math.random() * 18;
  }
  S.rain = lerp(S.rain, S.rainTarget, 1 - Math.exp(-dt * 0.8));

  // --- campaign structure: chapter banners, final storm, finish gate ---
  const zoneRaw = biomeAt(S.distance);
  if (zoneRaw !== S.lastZone) {
    if (S.lastZone !== -1 && playing) {
      const chapters = [
        '🌃 Welcome to the Neon Docks — mind the patrol drones!',
        '❄️ Welcome to the Arctic Data Center — nice and chilly up here!',
        '🌆 Welcome to Intel Metro — stay low under the drones!',
        '🏭 Welcome to the Chip Fab — mind the sweeper robots!',
        '🚀 Welcome to the Orbital Lab — nearly there, just one last stretch!',
      ];
      showBanner(chapters[zoneRaw], 3400);
      SoundFX.setBiome(zoneRaw);
      SoundFX.tone(523, 0.18, 'sine', 0.15); setTimeout(() => SoundFX.tone(784, 0.24, 'sine', 0.15), 110);
    }
    S.lastZone = zoneRaw;
  }
  if (!S.finished && S.distance > WIN_DIST - 280 && S.distance < WIN_DIST) {
    if (!S.finalStormWarned) {
      S.finalStormWarned = true;
      if (playing) showBanner('Here comes the final storm — hold on, the finish is just ahead! ⛈️', 3400);
    }
    S.rainTarget = 0.95; S.stormEnd = S.time + 999;
  }
  if (!S.finishSpawned && S.distance > WIN_DIST - 70) {
    S.finishSpawned = true;
    addEntity(makeFinishGate(new THREE.Group()), 'finish', 0, -70, { r: 0 });
    if (playing) showBanner('The finish gate is just ahead — follow the checkered flags! 🏁', 2800);
  }
  if (!S.finished && S.distance >= WIN_DIST && S.mode === 'playing') winRun();
  if (S.mode === 'won' && Math.random() < dt * 6) {
    burst(S.px + (Math.random() - 0.5) * 4, 2.2 + Math.random() * 1.5, -3 - Math.random() * 3, 10, 3.5, 4);
  }
  checkMissions();

  // --- speed ---
  const diff = ai.outputs.difficulty;
  let targetSpeed;
  if (S.mode === 'over') targetSpeed = 0;
  else if (S.mode === 'won') targetSpeed = 7;
  else if (attract) {
    targetSpeed = 15 + (S.time < S.boostUntil ? 9 : 0);
    for (const e of entities) {
      if (e.kind === 'trainx' && e.z > -44 && e.z < -6 && S.px > e.x - 16 && S.px < e.x + 16) { targetSpeed = 5; break; }
    }
  }
  else {
    targetSpeed = 13.5 + diff * 6.5 + Math.min(S.distance / 1100, 4.5);
    if (opts.assist) targetSpeed = Math.min(targetSpeed, 13.5);
    if (S.time < S.boostUntil) targetSpeed += 9;
    if (keys.has('ArrowDown') || keys.has('KeyS') || touch.brake) targetSpeed *= 0.62;
    if (S.time < S.crashSlowUntil) targetSpeed *= 0.55;
  }
  S.speed = lerp(S.speed, targetSpeed, 1 - Math.exp(-dt * (S.mode === 'over' ? 1.4 : 0.9)));
  const spd = S.speed;

  // --- steering ---
  const steer = readSteer();
  if (drag && drag.targetPX !== undefined && playing) {
    S.px = lerp(S.px, drag.targetPX, 1 - Math.exp(-dt * 14));
    S.vx = 0;
  } else {
    S.vx = lerp(S.vx, steer * 10.5, 1 - Math.exp(-dt * 9));
    S.px = clamp(S.px + S.vx * dt, -3.2, 3.2);
  }
  if (jumpQueued) {
    jumpQueued = false;
    if (S.grounded && (playing || attract)) {
      S.vy = 11.5; S.grounded = false; SoundFX.jump();
    }
  }
  // gravity / landing
  if (!S.grounded) {
    S.vy -= 33 * dt; S.py += S.vy * dt;
    if (S.py <= 0) {
      const hard = S.vy < -13;
      S.py = 0; S.vy = 0; S.grounded = true; S.squashT = 0.18;
      if (hard) burst(S.px, 0.25, 0, 8, 2.5, 2);
      SoundFX.splash();
    }
  }
  S.squashT = Math.max(0, S.squashT - dt);

  // --- move the world toward the player ---
  S.distance += spd * dt;
  let flooded = false;
  for (let i = entities.length - 1; i >= 0; i--) {
    const e = entities[i];
    let dz = spd * dt;
    if (e.kind === 'tractor') {
      e.x += e.dir * 2.3 * dt; e.obj.position.x = e.x;
      if (e.x > 10 || e.x < -10) { scene.remove(e.obj); entities.splice(i, 1); continue; }
    }
    if (e.kind === 'trainx') {
      e.x += e.dir * 8.5 * dt; e.obj.position.x = e.x;
      if (e.x > 42 || e.x < -42) { scene.remove(e.obj); entities.splice(i, 1); continue; }
    }
    if (e.kind === 'drone') {
      e.x += e.dir * dt * 1.7;
      if (e.x > 3.1) { e.x = 3.1; e.dir = -1; } if (e.x < -3.1) { e.x = -3.1; e.dir = 1; }
      e.obj.position.x = e.x;
      e.obj.position.y = 1.35 + Math.sin(S.time * 3 + e.seed) * 0.12;
      e.obj.rotation.y = e.dir * 0.45;
    }
    if (e.kind === 'sweeper') {
      e.x = clamp(e.baseX + Math.sin(S.time * 1.3 + e.seed) * 1.9, -3.1, 3.1);
      e.obj.position.x = e.x;
      e.obj.position.y = 0.12 + Math.sin(S.time * 4 + e.seed) * 0.07;
      e.obj.rotation.y = Math.cos(S.time * 1.3 + e.seed) > 0 ? 0.5 : -0.5;
    }
    if (S.time > S.comboUntil && S.combo > 0) S.combo = 0;
    if (e.selfSpeed) dz += e.selfSpeed * dt;
    e.z += dz; e.obj.position.z = e.z;
    if (e.core) { e.core.rotation.y += dt * 4; e.obj.position.y = (e.baseY ?? 0) + Math.sin(S.time * 3 + e.x) * 0.08; }
    if (e.z > 18) { scene.remove(e.obj); entities.splice(i, 1); continue; }

    // ramp launch
    if (e.kind === 'ramp' && !e.used && S.grounded && e.z > -1.9 && e.z < 0.9 && Math.abs(S.px - e.x) < 1.25) {
      e.used = true; S.vy = 13.8; S.grounded = false; SoundFX.jump();
      burst(S.px, 0.5, -1, 8, 2, 3);
    }
    // boost pad trigger
    if (e.kind === 'boost' && !e.hit && Math.abs(S.px - e.x) < 1.3 && Math.abs(e.z) < 1.5 && S.py < 1.3) {
      e.hit = true; e.obj.visible = false;
      S.boostUntil = S.time + 2.6;
      burst(e.x, 0.6, e.z, 14, 3, 4);
      SoundFX.boost();
      if (playing) { S.score += 10; spawnPopup('🚀 BOOST!', 'gold'); }
    }
    // flood puddle drag
    if (e.kind === 'flood' && S.grounded && Math.abs(S.px - e.x) < 1.3 && Math.abs(e.z) < 1.8) {
      flooded = true;
      if (Math.random() < dt * 6) SoundFX.splash();
    }
    // collisions
    const dx = S.px - e.x;
    if (e.kind === 'drop' && !e.hit) {
      // magnet powerup pulls nearby Core Cells toward Chip
      if (playing && S.time < S.magnetUntil && e.z < 1 && e.z > -9 && dx * dx + e.z * e.z < 22) {
        e.x += (S.px - e.x) * dt * 7; e.obj.position.x = e.x;
      }
      const dy = (S.py + 0.6) - (e.obj.position.y);
      if (dx * dx + e.z * e.z + dy * dy < 1.3) {
        e.hit = true; e.obj.visible = false;
        if (playing) {
          S.combo++; S.comboUntil = S.time + 2.5;
          S.bestCombo = Math.max(S.bestCombo, S.combo);
          const pts = 10 * comboMult();
          S.score += pts; S.cleaned++; pushEvent('collect'); // no passive healing — hearts are precious
          scorePopupAt(e.x, e.obj.position.y + 0.4, e.z, comboMult() > 1 ? `+${pts} x${comboMult()}` : `+${pts}`);
        }
        burst(e.x, e.obj.position.y, e.z, 6, 2, 3);
        SoundFX.collect(S.combo);
      }
    } else if ((e.kind === 'garbage' || e.kind === 'tractor' || e.kind === 'sweeper') && !e.hit) {
      const rr = e.r + 0.38;
      if (dx * dx + e.z * e.z < rr * rr && S.py < 1.0) {
        e.hit = true;
        if (e.kind === 'garbage' && S.time < S.boostUntil) smashThrough(e);
        else crash(e.kind);
      }
    } else if (e.kind === 'barrier' && !e.hit) {
      const rr = e.r + 0.3;
      if (dx * dx + e.z * e.z < rr * rr && S.py < 0.78) {
        e.hit = true;
        if (S.time < S.boostUntil) smashThrough(e);
        else crash('barrier');
      }
    } else if (e.kind === 'drone' && !e.hit) {
      const rr = e.r + 0.35;
      if (dx * dx + e.z * e.z < rr * rr && S.py > 0.55) { e.hit = true; crash('drone'); }
    } else if (e.kind === 'trainx' && !e.hit) {
      if (Math.abs(e.z) < 1.5) {
        for (const seg of TRAIN_SEGS) {
          const segX = e.x + (e.dir > 0 ? seg.off : -seg.off);
          if (Math.abs(S.px - segX) < seg.half + 0.35 && S.py < seg.top) { e.hit = true; crash('train'); break; }
        }
      }
    }
    if (e.kind === 'powerup' && !e.hit) {
      const dy = (S.py + 0.6) - e.obj.position.y;
      if (dx * dx + e.z * e.z + dy * dy < 1.5) {
        e.hit = true; e.obj.visible = false;
        burst(e.x, e.obj.position.y, e.z, 14, 3, 4);
        if (e.power === 'shield') {
          if (playing) { S.shield = true; S.score += 25; }
          showToast('Shield on! It will protect you from one crash. 🛡️');
          spawnPopup('SHIELD +25', 'gold');
        } else {
          if (playing) { S.magnetUntil = S.time + 10; S.score += 25; }
          showToast('Magnet on! Core Cells will fly to you for a little while. 🧲');
          spawnPopup('MAGNET +25', 'gold');
        }
        SoundFX.powerup();
      }
    }
    // near miss: a hazard sweeps past you closely, untouched
    if (!e.passed && e.z > 0.6) {
      e.passed = true;
      if ((e.kind === 'garbage' || e.kind === 'barrier' || e.kind === 'sweeper') && !e.hit && Math.abs(dx) < 1.75 && playing) {
        S.nearMisses++; pushEvent('near'); S.score += 5;
        SoundFX.nearMiss();
        if (S.nearMisses % 3 === 0) showToast('Close one! +5 points 😮');
      }
    }
  }
  if (flooded && playing) S.speed *= (1 - 0.35 * dt * 3);

  // --- chickens (flocking NPCs) ---
  for (let i = birds.length - 1; i >= 0; i--) {
    const b = birds[i];
    b.z += spd * dt;                       // world moves toward the player…
    flockStep(b, birds, { x: S.px, z: 0 }, dt); // …then boids wander/flee on top
    b.hop = Math.max(0, b.hop - dt * 2);
    if (b.hitCd > 0) b.hitCd -= dt;
    const dx = S.px - b.x;
    if (b.hitCd <= 0 && Math.abs(dx) < 0.75 && Math.abs(b.z) < 0.9 && S.grounded) {
      b.hitCd = 1.2; b.hop = 1; SoundFX.squawk();
      burst(b.x, 0.7, b.z, 7, 2, 3);
      if (playing) { S.score += 2; showToast('Boop! The chicken scattered. (+2 points)'); }
    }
    b.mesh.position.set(b.x, Math.abs(Math.sin(S.time * 9 + b.seed)) * 0.08 + b.hop * 0.7, b.z);
    b.mesh.rotation.y = Math.atan2(b.vx, Math.max(-3, Math.min(3, b.vz)) || 0.01);
    b.mesh.rotation.z = clamp(-b.vx * 0.12, -0.4, 0.4);
    if (b.z > 8 || b.z < -95) { scene.remove(b.mesh); birds.splice(i, 1); }
  }

  // --- spawn rows ahead ---
  while (S.nextRowDist < S.distance + (-VIEW_Z) + SEG) {
    spawnRow(S.nextRowDist); S.nextRowDist += SEG;
  }
  // --- scheduled events ---
  const zoneNow = biomeAt(S.distance + 30);
  if (S.distance > S.nextTrainAt) {
    S.nextTrainAt = S.distance + 1400 + Math.random() * 700;
    if (zoneNow === 0) {
      if (Math.random() < 0.55) spawnTrainCrossing();
      else {
        spawnDrone();
        if (playing) showBanner('A patrol drone is ahead — stay low and slip underneath it!', 2600);
      }
    }
  }
  if (S.distance > S.nextFlockAt) {
    // District 2 event: a patrol drone swoops across the ice road
    S.nextFlockAt = S.distance + 1100 + Math.random() * 600;
    if (zoneNow === 1) {
      spawnDrone();
      if (playing) showBanner('A patrol drone is ahead — stay low and slip underneath it!', 2600);
    }
  }
  if (S.distance > (S.nextMonorailAt ?? 1e9)) {
    S.nextMonorailAt = S.distance + 1700 + Math.random() * 800;
    if (zoneNow === 2) spawnMonorail();
  }
  // garbage blockage slowly clears as you progress (and instantly near pickups you collect)
  for (let i = 0; i < 3; i++) S.garbageLevel[i] = clamp(S.garbageLevel[i] - dt * 0.008, 0.03, 1);

  // --- cosmetic animation ---
  for (const w of windmillBlades) w.rotation.z += dt * (2.2 + S.rain * 5);
  {
    const tmpV = new THREE.Vector3();
    for (let i = animators.length - 1; i >= 0; i--) {
      animators[i].fn(S.time, dt);
      animators[i].obj.getWorldPosition(tmpV);
      if (tmpV.z > 18) animators.splice(i, 1);
    }
  }
  for (const p of particles) {
    if (p.life <= 0) continue;
    p.life -= dt;
    p.vy -= 9 * dt;
    p.m.position.x += p.vx * dt; p.m.position.y += p.vy * dt; p.m.position.z += (p.vz + spd * 0.4) * dt;
    if (p.life <= 0 || p.m.position.y < 0) { p.life = 0; p.m.visible = false; }
  }

  // --- player visuals (the hovering Intel chip) ---
  playerG.position.set(S.px, S.py + 0.62 + Math.sin(S.time * 3.2) * 0.05, 0);
  if (S.mode === 'won') chipInner.rotation.y += dt * 7;
  else chipInner.rotation.y = lerp(chipInner.rotation.y, -S.vx * 0.05, dt * 8);
  chipInner.rotation.z = lerp(chipInner.rotation.z, clamp(-S.vx * 0.05, -0.38, 0.38), dt * 8);
  chipInner.rotation.x = lerp(chipInner.rotation.x, clamp(S.vy * 0.014, -0.22, 0.34) + (S.grounded ? 0.04 : 0), dt * 8);
  const squash = S.squashT > 0 ? 1 - S.squashT * 1.3 : 1;
  const stretch = S.grounded ? 1 : clamp(1 + Math.abs(S.vy) * 0.006, 1, 1.12);
  chipInner.scale.set(1.22 / Math.sqrt(Math.max(squash, 0.6) * stretch), 1.22 * squash * stretch, 1.22 / Math.sqrt(Math.max(squash, 0.6) * stretch));
  const blink = S.time < S.invulnUntil && Math.floor(S.time * 12) % 2 === 0;
  chipInner.visible = !blink;
  thruster.scale.set(0.5, S.grounded ? 0.36 + Math.sin(S.time * 28) * 0.08 : 0.85, 0.5);
  thrusterGlow.material.opacity = S.grounded ? 0.16 + Math.sin(S.time * 24) * 0.04 : 0.34;
  { const gs = S.grounded ? 1.05 : 1.55; thrusterGlow.scale.set(gs, gs, 1); }
  shieldBubble.visible = S.shield;
  if (S.shield) { const s = 1.75 + Math.sin(S.time * 5) * 0.09; shieldBubble.scale.set(s, s * 0.82, s); }
  playerLight.intensity = 1.1 + Math.min(S.level, 8) * 0.25;
  playerRing.position.set(S.px, 0.05, 0);
  playerRing.rotation.z += dt * 2.2;
  const ringS = S.grounded ? 1 : clamp(1 - S.py * 0.09, 0.55, 1);
  playerRing.scale.set(2.3 * ringS, 2.3 * ringS, 1);
  playerShadow.position.set(S.px, 0.035, 0);
  playerShadow.scale.setScalar(clamp(1 - S.py * 0.12, 0.4, 1));
  if ((playing || attract) && S.grounded && Math.random() < dt * (S.time < S.boostUntil ? 70 : 20))
    burst(S.px, 0.3, 0.35, 1, 0.8, 0.6);

  // --- atmosphere ---
  const rain = S.rain;
  rainPts.material.opacity = rain * 0.75 * (biomeAt(S.distance) === 1 ? 0.15 : 1); // snow district: flurries, not rain streaks
  if (rain > 0.03) {
    const arr = rainGeo.attributes.position.array;
    for (let i = 0; i < RAIN_N; i++) {
      arr[i * 3 + 1] -= dt * 17;
      arr[i * 3] += dt * 2.5;
      if (arr[i * 3 + 1] < 0) { arr[i * 3 + 1] = 13; arr[i * 3] = S.px * 0.5 + (Math.random() - 0.5) * 26; }
      if (arr[i * 3 + 2] > 6) arr[i * 3 + 2] = -45;
      arr[i * 3 + 2] += spd * dt * 0.85;
      if (arr[i * 3 + 2] > 6) arr[i * 3 + 2] -= 50;
    }
    rainGeo.attributes.position.needsUpdate = true;
  }
  const zoneAtm = biomeAt(S.distance);
  const desiredSky = new THREE.Color(BIOME_META[zoneAtm].sky).lerp(new THREE.Color(0x5f7589), rain * 0.85);
  scene.background.lerp(desiredSky, 1 - Math.exp(-dt * 1.6));
  scene.fog.color.copy(scene.background);
  skyDomeMat.color.copy(desiredSky).lerp(new THREE.Color(0xffffff), (zoneAtm >= 3 || zoneAtm === 1) ? 0.12 : 0.25);
  sunSprite.material.opacity = (zoneAtm >= 3 || zoneAtm === 1 ? 0.15 : 0.55) * (1 - rain * 0.8);
  if (cloudMatRef) cloudMatRef.color.lerp(new THREE.Color(zoneAtm === 1 || zoneAtm >= 3 ? 0x54687e : 0xffffff), 1 - Math.exp(-dt * 2));
  sun.position.set(S.px + 16, 27, 7);
  sun.target.position.set(S.px, 0, -12);
  sun.target.updateMatrixWorld();
  sun.intensity = lerp(zoneAtm >= 3 ? 0.95 : zoneAtm === 1 ? 1.12 : 1.7, 0.7, rain);
  hemi.intensity = lerp(zoneAtm === 1 ? 0.82 : zoneAtm >= 3 ? 0.75 : 1.05, 0.8, rain);
  M.baseGround.color.lerp(new THREE.Color(BIOME_META[zoneAtm].ground), 1 - Math.exp(-dt * 2));
  // ambient particles: drift, wrap around the camera, tint per biome
  ambMat.color.lerp(AMB_COLORS[zoneAtm], 1 - Math.exp(-dt * 1.5));
  ambMat.size = zoneAtm === 1 ? 0.3 : 0.17;
  ambMat.opacity = zoneAtm === 1 ? 0.34 + rain * 0.3 : 0.55;
  auroraGroup.visible = zoneAtm === 1;
  starGroup.visible = zoneAtm === 4;
  {
    const arr = ambGeo.attributes.position.array;
    for (let i = 0; i < AMB_N; i++) {
      arr[i * 3 + 1] -= dt * (0.35 + (i % 5) * 0.07);
      arr[i * 3] += Math.sin(S.time * 1.4 + i) * dt * 0.5;
      arr[i * 3 + 2] += spd * dt * 0.9;
      if (arr[i * 3 + 1] < 0.1) arr[i * 3 + 1] = 9 + (i % 3);
      if (arr[i * 3 + 2] > 6) { arr[i * 3 + 2] -= 52; arr[i * 3] = S.px + (Math.random() - 0.5) * 28; }
    }
    ambGeo.attributes.position.needsUpdate = true;
  }

  // --- camera ---
  const aspect = camera.aspect || 1;
  const portrait = aspect < 0.95;
  const camBack = portrait ? 10.5 : 7.8;
  S.shake = Math.max(0, S.shake - dt * 1.8);
  const shx = S.shake > 0 ? (Math.random() - 0.5) * S.shake : 0;
  const shy = S.shake > 0 ? (Math.random() - 0.5) * S.shake : 0;
  camera.position.set(S.px * 0.55 + shx, 5.0 + S.py * 0.38 + shy, S.mode === 'won' ? camBack + 2.5 : camBack);
  camera.lookAt(S.px * 0.82, 1.15 + S.py * 0.25, -11);
  camera.rotation.z += clamp(-S.vx * 0.011, -0.09, 0.09);
  const targetFov = 62 + clamp(spd / 22, 0, 1) * 7 + (S.vy > 9 ? 3 : 0);
  if (Math.abs(camera.fov - targetFov) > 0.1) { camera.fov = lerp(camera.fov, targetFov, dt * 3); camera.updateProjectionMatrix(); }

  // --- HUD ---
  S.hudTimer += dt;
  if (S.hudTimer >= 0.1) { S.hudTimer = 0; updateHUD(); }
}

function updateHUD(force) {
  $('hudScore').textContent = S.score.toLocaleString();
  $('hudDist').textContent = Math.floor(S.distance).toLocaleString();
  $('hudClean').textContent = S.cleaned;
  $('hudZone').textContent = BIOME_META[biomeAt(S.distance)].name + (S.finished ? ' ∞' : '');
  $('hudLevel').textContent = 'Level ' + S.level + (S.shield ? ' 🛡️' : S.time < S.magnetUntil ? ' 🧲' : '');
  {
    const badge = $('comboBadge');
    if (S.combo >= 2 && S.time < S.comboUntil) {
      badge.classList.remove('hidden');
      $('comboTxt').textContent = `${S.combo} in a row · x${comboMult()} combo`;
    } else badge.classList.add('hidden');
    const jf = $('journeyFill');
    if (jf) jf.style.width = clamp(S.distance / WIN_DIST * 100, 0, 100) + '%';
  }
  const hearts = clamp(Math.ceil(S.resilience / 20), 0, 5);
  if (S._heartsShown !== hearts) {
    const lost = S._heartsShown !== undefined && hearts < S._heartsShown;
    S._heartsShown = hearts;
    const el = $('hearts');
    $('heartsIcons').textContent = '❤️'.repeat(hearts) + '🖤'.repeat(5 - hearts);
    if (lost) { el.classList.remove('hit'); void el.offsetWidth; el.classList.add('hit'); }
  }
  $('hudSpeed').textContent = Math.round(S.speed * 3.6);
  $('hudSpeed').style.color = S.time < S.boostUntil ? '#ffb020' : '';
}

// ---------------------------------------------------------------- boot & loop
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  if (composer) composer.setSize(w, h);
}
function applyQuality() {
  if (qualityLevel === 1) {
    useBloom = false;
    if (S.mode === 'playing' && !qualityToastShown) { qualityToastShown = true; showToast('Graphics adjusted automatically so the game stays smooth.'); }
  } else if (qualityLevel === 2) {
    sun.castShadow = false;
    scene.environment = null;
    renderer.setPixelRatio(1);
    if (composer) composer.setSize(innerWidth, innerHeight);
    if (S.mode === 'playing' && !qualityToastShown) { qualityToastShown = true; showToast('Graphics adjusted automatically so the game stays smooth.'); }
  }
}
addEventListener('resize', resize);
resize();
resetRun();            // attract mode behind the menu
syncOptions();
if (params.get('autostart') === '1' || demoMode) startGame();
// Debug/testing hooks (used for screenshots & demo recording, harmless in play):
//   ?dist=620  start at a given distance (Arctic DC, tunnel approaches, ...)
//   ?storm=1   start inside a storm event
if (params.has('dist')) {
  const d = parseFloat(params.get('dist'));
  if (Number.isFinite(d) && d > 0) {
    S.distance = d;
    S.nextRowDist = Math.ceil(d / SEG) * SEG;
    S.nextTrainAt = d + 500; S.nextTractorAt = d + 650; S.nextFlockAt = d + 450; S.nextMonorailAt = d + 350;
    clearWorld();
  }
}
if (params.get('storm') === '1') { S.rainTarget = 0.9; S.stormEnd = S.time + 60; }

const clock = new THREE.Clock();
function loop() {
  requestAnimationFrame(loop);
  const dt = Math.min(clock.getDelta(), 0.05);
  if (dt > 0) S.fps = lerp(S.fps, 1 / Math.max(dt, 0.001), 0.05);
  if (S.mode !== 'paused') update(dt);
  // auto quality: after 6 s of play, step down bloom -> shadows if struggling
  if (S.time > 6 && (S.mode === 'playing' || S.mode === 'menu') && qualityLevel < 2) {
    qualityTimer += dt;
    if (qualityTimer > 2.5) {
      qualityTimer = 0;
      if (S.fps < 40) { qualityLevel++; applyQuality(); }
    }
  }
  if (useBloom && composer) composer.render();
  else renderer.render(scene, camera);
}
loop();

// debug / judging hooks (also used by automated tests & demo recording)
window.__game = {
  state: S, ai, startGame, resetRun, spawnRow, spawnTrain, spawnTractor, spawnFlock, spawnMonorail,
  spawnDrone, spawnSweeper, spawnPowerup, spawnTrainCrossing, spawnBoostPad,
  setQuality: (n) => { qualityLevel = n; if (n >= 1) useBloom = false; if (n >= 2) { sun.castShadow = false; scene.environment = null; renderer.setPixelRatio(1); } },
  crash, gameOver, winRun, continueEndless,
  benchmark: (n) => ai.benchmark(n),
  setSpeed: (v) => { S.speed = v; },
  teleport: (x) => { S.px = x; },
  getEntities: () => entities,
  getBirds: () => birds,
};
