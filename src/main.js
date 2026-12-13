// Drop Runner — Rebuild India (PS01) × AI Remake (Track 2)
//
// A 3D remake of the classic marble-runner shown in reference_game.mp4
// (canal town with train/bridges/tunnel, then autumn farm with barns,
// tractors, chickens and sheep), rebuilt as a smart-city mission:
// guide a sensor droplet through flooded canals and drought farms.
// A trained on-device MLP (src/ai.js, Intel CPU inference) predicts
// per-lane flood risk and adapts difficulty to the player in real time.
import * as THREE from '../vendor/three.module.js';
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
const demoMode = params.has('demo') || params.get('autostart') === 'demo';

// ---------------------------------------------------------------- state
const S = {
  mode: 'menu',                 // menu (attract) | playing | paused | over
  time: 0, distance: 0, speed: 0, px: 0, vx: 0, py: 0, vy: 0, grounded: true,
  score: 0, cleaned: 0, crashes: 0, nearMisses: 0, resilience: 100,
  invulnUntil: -1, crashSlowUntil: -1, squashT: 0, shake: 0,
  rain: 0, rainTarget: 0, stormTimer: 18, stormEnd: 0,
  nextRowDist: 0, lastObstacleDist: -999, lastRampDist: -999,
  nextTrainAt: 420, nextTractorAt: 300, nextFlockAt: 260,
  aiTimer: 0, hudTimer: 0, fps: 60,
  events: { crash: [], collect: [], near: [] },
  garbageLevel: [0.1, 0.05, 0.15],
  assist: false, rampHintShown: false,
  overShown: false,
};
const ai = new CityAI();
const opts = { assist: false, contrast: false, large: false, calm: false };

// ---------------------------------------------------------------- audio
const SoundFX = {
  ctx: null, master: null, muted: false, rainGain: null,
  ensure() {
    if (this.ctx) { if (this.ctx.state === 'suspended') this.ctx.resume(); return; }
    try {
      const AC = window.AudioContext || window.webkitAudioContext;
      this.ctx = new AC();
      this.master = this.ctx.createGain(); this.master.gain.value = 0.5;
      this.master.connect(this.ctx.destination);
      const len = this.ctx.sampleRate * 2;
      const buf = this.ctx.createBuffer(1, len, this.ctx.sampleRate);
      const d = buf.getChannelData(0);
      for (let i = 0; i < len; i++) d[i] = Math.random() * 2 - 1;
      const src = this.ctx.createBufferSource(); src.buffer = buf; src.loop = true;
      const filt = this.ctx.createBiquadFilter(); filt.type = 'lowpass'; filt.frequency.value = 900;
      this.rainGain = this.ctx.createGain(); this.rainGain.gain.value = 0;
      src.connect(filt).connect(this.rainGain).connect(this.master); src.start();
    } catch (e) { /* audio is optional */ }
  },
  tone(freq, dur, type = 'sine', gain = 0.18, slide = 0) {
    if (!this.ctx || this.muted) return;
    const t = this.ctx.currentTime, o = this.ctx.createOscillator(), g = this.ctx.createGain();
    o.type = type; o.frequency.setValueAtTime(freq, t);
    if (slide) o.frequency.exponentialRampToValueAtTime(Math.max(30, freq + slide), t + dur);
    g.gain.setValueAtTime(gain, t); g.gain.exponentialRampToValueAtTime(0.001, t + dur);
    o.connect(g).connect(this.master); o.start(t); o.stop(t + dur);
  },
  collect() { this.tone(880, 0.12, 'sine', 0.16); setTimeout(() => this.tone(1320, 0.14, 'sine', 0.12), 50); },
  jump() { this.tone(320, 0.22, 'sine', 0.12, 420); },
  crash() { this.tone(120, 0.3, 'square', 0.2, -60); },
  splash() { this.tone(500, 0.1, 'triangle', 0.07, -250); },
  squawk() { this.tone(1400, 0.09, 'square', 0.1, -700); },
  setRain(v) { if (this.rainGain && !this.muted) this.rainGain.gain.value = v * 0.12; },
};

// ---------------------------------------------------------------- three setup
const renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
$('scene').appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color(0x8ecfee);
scene.fog = new THREE.Fog(0x9fd4ef, 48, 132);
const camera = new THREE.PerspectiveCamera(64, 1, 0.1, 400);

const hemi = new THREE.HemisphereLight(0xd8f1ff, 0xe8a35c, 1.05); scene.add(hemi);
const sun = new THREE.DirectionalLight(0xfff1d6, 1.7); sun.position.set(16, 28, 8); scene.add(sun);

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

// ---------------------------------------------------------------- materials & geometry
const std = (color, o = {}) => new THREE.MeshStandardMaterial({ color, roughness: 0.9, metalness: 0.0, ...o });
const M = {
  canalTrack: std(0xa9d9f2, { roughness: 0.22, metalness: 0.08, map: waterTex }),
  canalDeep: std(0x3f9db8, { roughness: 0.5 }),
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
  droplet: std(0x35b6ff, { emissive: 0x1b8fe0, emissiveIntensity: 1.5, roughness: 0.2 }),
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
};
const hazardMats = [M.garbage, M.garbageBag, M.barrier, M.cone, M.flood];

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
function makeHouse(parent, x, z, side, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2; parent.add(g);
  const cols = [M.cream, M.peach, M.mint, M.skyHouse, M.wood];
  const w = 3.4 + r() * 1.4, d = 3 + r(), h = 2.4 + r() * 1.2;
  box(g, cols[(r() * cols.length) | 0], w, h, d, 0, h / 2, 0);
  put(g, G.cone4, r() < 0.5 ? M.roofBrown : M.roofGrey, 0, h + 0.75, 0, w * 1.05, 1.5, d * 1.05, 0, Math.PI / 4);
  box(g, M.window, 0.7, 0.8, 0.08, -w * 0.28, h * 0.55, d / 2 + 0.03);
  box(g, M.window, 0.7, 0.8, 0.08, w * 0.28, h * 0.55, d / 2 + 0.03);
  box(g, M.woodDark, 0.75, 1.3, 0.08, 0, 0.65, d / 2 + 0.03);
  return g;
}
function makeBarn(parent, x, z, side) {
  const g = new THREE.Group(); g.position.set(x, 0, z); g.rotation.y = side > 0 ? -Math.PI / 2 : Math.PI / 2; parent.add(g);
  box(g, M.barnRed, 5.2, 3.1, 4.2, 0, 1.55, 0);
  put(g, G.cone4, M.roofGrey, 0, 3.9, 0, 5.9, 1.7, 4.9, 0, Math.PI / 4);
  box(g, M.woodDark, 1.9, 2.1, 0.1, 0, 1.05, 2.13);
  box(g, M.barnTrim, 2.3, 0.22, 0.06, 0, 1.95, 2.2, 0, 0, 0.72);
  box(g, M.barnTrim, 2.3, 0.22, 0.06, 0, 1.95, 2.2, 0, 0, -0.72);
  box(g, M.barnTrim, 2.3, 0.22, 0.06, 0, 0.25, 2.2, 0, 0, 0.72);
  box(g, M.barnTrim, 2.3, 0.22, 0.06, 0, 0.25, 2.2, 0, 0, -0.72);
  put(g, G.cyl, M.rail, -3.4, 1.9, 0.4, 1.3, 3.8, 1.3);
  put(g, G.cone, M.roofGrey, -3.4, 4.1, 0.4, 1.6, 0.7, 1.6);
  return g;
}
const windmillBlades = [];
function makeWindmill(parent, x, z, side) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.woodDark, 0, 3.4, 0, 0.5, 6.8, 0.5);
  box(g, M.woodDark, 2.6, 0.3, 0.3, 0, 0.9, 0); box(g, M.woodDark, 0.3, 0.3, 2.6, 0, 0.9, 0);
  // rotor faces the track (+z, toward the approaching player) so it reads from the run
  const pivot = new THREE.Group(); pivot.position.set(0, 6.6, side > 0 ? -0.55 : 0.55); g.add(pivot);
  const blades = new THREE.Group(); pivot.add(blades);
  put(blades, G.cyl, M.barnRed, 0, 0, 0, 0.5, 0.5, 1.6, Math.PI / 2);
  for (let i = 0; i < 4; i++) {
    const arm = new THREE.Group(); arm.rotation.z = i * Math.PI / 2; blades.add(arm);
    box(arm, M.wood, 0.16, 2.6, 0.08, 0, 1.5, 0);
    box(arm, M.barnTrim, 0.85, 1.5, 0.06, 0.45, 2.0, 0);
  }
  windmillBlades.push(blades);
  return g;
}
function makeLamp(parent, x, z) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.lampPost, 0, 1.7, 0, 0.16, 3.4, 0.16);
  box(g, M.lampGlow, 0.42, 0.55, 0.42, 0, 3.6, 0);
  put(g, G.cone4, M.lampPost, 0, 4.0, 0, 0.85, 0.45, 0.85, 0, Math.PI / 4);
  return g;
}
function makeHay(parent, x, z, r) {
  // round bale lying on its side, axle across the track direction
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.cyl, M.hay, 0, 0.78, 0, 1.55, 1.15, 1.55, 0, 0, Math.PI / 2);
  put(g, G.cyl, M.wood, 0, 0.78, 0, 0.5, 1.2, 0.5, 0, 0, Math.PI / 2);
  return g;
}
function makeFence(parent, x, z, len, alongZ = true) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  const n = Math.max(2, Math.round(len / 2));
  for (let i = 0; i <= n; i++) {
    const off = -len / 2 + (len * i) / n;
    box(g, M.woodDark, 0.18, 1.05, 0.18, alongZ ? 0 : off, 0.5, alongZ ? off : 0);
  }
  for (const y of [0.42, 0.82]) {
    if (alongZ) box(g, M.wood, 0.1, 0.16, len, 0, y, 0); else box(g, M.wood, len, 0.16, 0.1, 0, y, 0);
  }
  return g;
}
function makePumpkin(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.ico, M.pumpkin, 0, 0.45, 0, 1.1, 0.85, 1.1);
  put(g, G.cyl, M.trunk, 0, 0.95, 0, 0.16, 0.3, 0.16);
  return g;
}
function makeSheep(parent, x, z, r) {
  const g = new THREE.Group(); g.position.set(x, 0, z); parent.add(g);
  put(g, G.ico, M.sheep, 0, 0.55, 0, 1.15, 0.95, 1.45);
  put(g, G.ico, M.sheep, 0, 0.78, 0.55, 0.7, 0.6, 0.7);
  put(g, G.ball, M.sheepHead, 0, 0.62, 1.05, 0.5, 0.55, 0.65);
  g.rotation.y = r() * Math.PI * 2;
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
function makeDroplet(parent) {
  const g = new THREE.Group(); parent.add(g);
  const core = put(g, G.ball, M.droplet, 0, 0, 0, 0.62, 0.78, 0.62);
  put(g, G.cone, M.droplet, 0, 0.42, 0, 0.4, 0.65, 0.4);
  put(g, G.ball, M.dropletCore, 0, -0.05, 0.12, 0.3, 0.36, 0.3);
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
function makeFlood(parent) {
  const g = new THREE.Group(); parent.add(g);
  const m = plane(g, M.flood, 2.5, 3.4, 0, 0.06, 0);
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
function makeTrain() {
  const g = new THREE.Group();
  const sideMats = [M.trainSide, M.trainSide, M.trainRoof, M.tractorDark, M.trainFront, M.trainFront];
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

// ---------------------------------------------------------------- player
const playerG = new THREE.Group(); scene.add(playerG);
const ballMesh = put(playerG, G.ball, M.ballBody, 0, 0, 0, 0.84, 0.84, 0.84);
put(ballMesh, G.ball, M.droplet, 0, 0.28, 0.28, 0.34, 0.4, 0.3);
const playerRing = disc(scene, M.splashRing, 0.62, 0, 0.04, 0);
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

function biomeAt(dist) { return Math.floor(dist / BIOME_LEN) % 2; } // 0 canal, 1 farm

function buildRowDecor(g, biome, rowIndex, r, zLocal) {
  if (biome === 0) {
    // canal-city row: glossy flooded aqueduct street, stone walls, houses, pink trees
    plane(g, M.canalTrack, 7, SEG, 0, 0.02, zLocal);
    for (const sx of [-1, 1]) {
      box(g, M.stoneWall, 1.1, 1.5, SEG, sx * 4.15, 0.75 - 0.55, zLocal);
      box(g, M.stoneWall, 1.1, 1.5, SEG, sx * 4.15, -0.35, zLocal);
      plane(g, M.grass, 7, SEG, sx * 8.2, -0.02, zLocal);
      if (r() < 0.5) makeHouse(g, sx * (10 + r() * 3), zLocal + (r() - 0.5) * 6, sx, r);
      if (r() < 0.62) makeTree(g, sx * (5.6 + r() * 1.6), zLocal + (r() - 0.5) * 9, [M.pinkA, M.pinkB], 0.95 + r() * 0.3);
      if (r() < 0.3) makeLamp(g, sx * 5.1, zLocal + (r() - 0.5) * 8);
    }
    // embankment train track, left side (as in the reference)
    plane(g, M.sleeper, 3.2, SEG, -7.4, 0.12, zLocal);
    box(g, M.rail, 0.14, 0.16, SEG, -8.1, 0.22, zLocal);
    box(g, M.rail, 0.14, 0.16, SEG, -6.7, 0.22, zLocal);
    // bridge every ~7 rows
    if (rowIndex % 7 === 3) {
      box(g, M.wood, 11.5, 0.35, 1.7, 0, 3.5, zLocal);
      box(g, M.woodDark, 11.5, 0.5, 0.18, 0, 4.0, zLocal - 0.75);
      box(g, M.woodDark, 11.5, 0.5, 0.18, 0, 4.0, zLocal + 0.75);
      for (const px of [-5.2, -2.6, 0, 2.6, 5.2]) for (const pz of [-0.7, 0.7])
        box(g, M.woodDark, 0.16, 0.9, 0.16, px, 4.05, zLocal + pz);
      for (const sx of [-1, 1]) box(g, M.stoneWall, 1.4, 3.4, 1.9, sx * 5.1, 1.7, zLocal);
    }
    // aqueduct tunnel stretch every ~18 rows: pale-blue arch ribs over the
    // deeper channel, echoing the half-pipe tunnel in the reference video.
    if (rowIndex % 18 >= 15) {
      plane(g, M.canalDeep, 7.4, SEG, 0, 0.035, zLocal);
      for (let i = 0; i < 5; i++) {
        put(g, G.torusHalf, M.tunnelBand, 0, 0.1, zLocal - SEG / 2 + 1.5 + i * 2.9);
      }
    }
  } else {
    // autumn farm row: orange wheat, dirt path, barns, windmills, sheep pens
    plane(g, M.farmGround, 46, SEG, 0, 0.0, zLocal);
    plane(g, M.farmPath, 5.4, SEG, 0, 0.03, zLocal);
    for (const tx of [-0.95, 0.95]) plane(g, M.tireTrack, 0.42, SEG, tx, 0.045, zLocal);
    for (const sx of [-1, 1]) {
      if (r() < 0.55) makeTree(g, sx * (5 + r() * 3.5), zLocal + (r() - 0.5) * 9, [M.leafA, M.leafB, M.leafC], 0.9 + r() * 0.35);
      if (r() < 0.45) makeFence(g, sx * 4.4, zLocal + (r() - 0.5) * 4, 3.5 + r() * 3);
      if (r() < 0.25) makeHay(g, sx * (5.5 + r() * 3), zLocal + (r() - 0.5) * 8, r);
      if (r() < 0.16) makePumpkin(g, sx * (3.8 + r() * 2), zLocal + (r() - 0.5) * 8, r);
    }
    if (rowIndex % 13 === 5) makeBarn(g, rowIndex % 26 < 13 ? -11 : 11, zLocal, rowIndex % 26 < 13 ? -1 : 1);
    else if (rowIndex % 17 === 8) makeWindmill(g, rowIndex % 34 < 17 ? -8.5 : 8.5, zLocal, rowIndex % 34 < 17 ? -1 : 1);
    // sheep pen every ~15 rows
    if (rowIndex % 15 === 10) {
      const sx = rowIndex % 30 < 15 ? -1 : 1;
      makeFence(g, sx * 7.5, zLocal - 2.5, 5, false);
      makeFence(g, sx * 7.5, zLocal + 2.5, 5, false);
      makeFence(g, sx * 5.2, zLocal, 5, true);
      makeFence(g, sx * 9.8, zLocal, 5, true);
      for (let i = 0; i < 6; i++) makeSheep(g, sx * (6 + r() * 3), zLocal + (r() - 0.5) * 4, r);
    }
    // farm arch every ~20 rows
    if (rowIndex % 20 === 0) {
      for (const sx of [-1, 1]) box(g, M.woodDark, 0.7, 4.4, 0.7, sx * 4.6, 2.2, zLocal);
      box(g, M.woodDark, 10.4, 0.7, 0.7, 0, 4.4, zLocal);
      makePumpkin(g, -4.6, zLocal + 0.8, r); makePumpkin(g, 4.6, zLocal + 0.8, r);
    }
  }
}

function spawnRow(rowDist) {
  const rowIndex = Math.round(rowDist / SEG);
  const r = mulberry32(rowIndex * 7919 + 104729);
  const z = -(rowDist - S.distance);
  const g = new THREE.Group(); g.position.z = z; scene.add(g);
  buildRowDecor(g, biomeAt(rowDist), rowIndex, r, 0);
  const ent = { obj: g, kind: 'row', x: 0, z, r: 0, passed: false, hit: false, rowDist };
  entities.push(ent);

  const diff = ai.outputs.difficulty;
  const grace = rowDist < 45;
  // --- ramp rows (arc of droplets over a chevron ramp, like the reference) ---
  const wantRamp = !grace && r() < 0.16 && rowDist - S.lastRampDist > 70;
  if (wantRamp) {
    S.lastRampDist = rowDist;
    const lane = (r() * 3) | 0;
    const ramp = makeRamp(new THREE.Group());
    addEntity(ramp, 'ramp', LANES[lane], z - 1, { lane, r: 1.3 });
    for (let i = 0; i < 5; i++) {
      const d = makeDroplet(new THREE.Group());
      const y = 1.1 + Math.sin((i / 4) * Math.PI) * 1.5;
      addEntity(d.g, 'drop', LANES[lane], z - 4.6 + i * 2.1, { lane, r: 0.55, y, core: d.core });
    }
    if (!S.rampHintShown && S.mode === 'playing') {
      S.rampHintShown = true;
      showToast('🟨 Ride the chevron ramp for airtime + droplets!');
    }
    return;
  }
  // --- obstacle rows (fair: never blocks all 3 lanes, gaps scaled by difficulty) ---
  const obstacleChance = grace ? 0 : 0.26 + diff * 0.42;
  const gapNeeded = 30 - diff * 16;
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
      if (flood[bl] > 0.5 && roll < 0.72) {
        addEntity(makeFlood(new THREE.Group()), 'flood', LANES[bl], z, { lane: bl, r: 1.25 });
        S.garbageLevel[bl] = clamp(S.garbageLevel[bl] + 0.1, 0, 1);
      } else if (roll < 0.62) {
        addEntity(makeGarbage(new THREE.Group()), 'garbage', LANES[bl], z, { lane: bl, r: 1.05 });
        S.garbageLevel[bl] = clamp(S.garbageLevel[bl] + 0.3, 0, 1);
        ai.setGarbage(bl, S.garbageLevel[bl]);
      } else {
        addEntity(makeBarrier(new THREE.Group()), 'barrier', LANES[bl], z, { lane: bl, r: 1.15 });
      }
    }
  }
  // --- droplet lines ---
  if (!grace && r() < 0.6) {
    const lane = (r() * 3) | 0;
    const n = 3 + ((r() * 3) | 0);
    for (let i = 0; i < n; i++) {
      const d = makeDroplet(new THREE.Group());
      addEntity(d.g, 'drop', LANES[lane], z - 3 + i * 2.2, { lane, r: 0.55, y: 0.95, core: d.core });
    }
  }
}

// ---------------------------------------------------------------- events: train / tractor / flock
function spawnTrain() {
  const train = makeTrain();
  train.position.set(-7.4, 0.28, VIEW_Z - 30);
  const e = addEntity(train, 'train', -7.4, VIEW_Z - 30, { r: 0, selfSpeed: 15 });
  e.obj.position.x = -7.4;
  if (S.mode === 'playing') showBanner('🚆 Embankment train passing on your left', 2200);
}
function spawnTractor() {
  const fromLeft = Math.random() < 0.5;
  const t = makeTractor(new THREE.Group());
  const e = addEntity(t, 'tractor', fromLeft ? -9.5 : 9.5, -72, { r: 1.7, dir: fromLeft ? 1 : -1, selfSpeed: 0 });
  e.obj.rotation.y = fromLeft ? Math.PI / 2 : -Math.PI / 2;
  if (S.mode === 'playing') showBanner('🚜 Tractor crossing ahead — time it!', 2400);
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
  if (S.mode === 'playing') showToast('🐔 Chickens crossing — they scatter, ride through gently');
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
  if (ev.code === 'KeyH') toggleAIPanel();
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
  // attract/demo driver: seek droplets, dodge imminent hazards, use ramps
  let target = 0, bestDrop = null, danger = null;
  for (const e of entities) {
    if (e.z < -34 || e.z > 1) continue;
    if (e.kind === 'drop' && !e.hit && (!bestDrop || e.z > bestDrop.z)) bestDrop = e;
    if ((e.kind === 'garbage' || e.kind === 'barrier' || e.kind === 'tractor') && !e.hit) {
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
function toggleAIPanel() { $('aiPanel').classList.toggle('hidden'); }
function toggleSound() {
  SoundFX.muted = !SoundFX.muted;
  $('btnSound').textContent = SoundFX.muted ? '🔇' : '🔊';
  if (SoundFX.muted && SoundFX.rainGain) SoundFX.rainGain.gain.value = 0;
}
function togglePause() {
  if (S.mode === 'playing') { S.mode = 'paused'; $('pauseMenu').classList.remove('hidden'); }
  else if (S.mode === 'paused') { S.mode = 'playing'; $('pauseMenu').classList.add('hidden'); }
}

// AI panel rows
const aiInputRows = [], aiOutputRows = [];
{
  const short = ['speed', 'player X', 'crash rate', 'collect rate', 'near miss', 'run time', 'rain', 'biome', 'water L', 'water C', 'water R'];
  const inBox = $('aiInputs');
  FEATURE_NAMES.forEach((_, i) => {
    const row = document.createElement('div'); row.className = 'ai-row';
    row.innerHTML = `<span>${short[i] || _}</span><span class="mini"><i style="width:0%"></i></span><span class="v">0%</span>`;
    inBox.appendChild(row);
    aiInputRows.push({ bar: row.querySelector('i'), val: row.querySelector('.v') });
  });
  const outBox = $('aiOutputs');
  const outNames = ['difficulty', 'flood L', 'flood C', 'flood R'];
  outNames.forEach((n) => {
    const row = document.createElement('div'); row.className = 'ai-row out';
    row.innerHTML = `<span>${n}</span><span class="mini"><i style="width:0%"></i></span><span class="v">0%</span>`;
    outBox.appendChild(row);
    aiOutputRows.push({ bar: row.querySelector('i'), val: row.querySelector('.v'), row });
  });
  const info = ai.modelInfo();
  $('aiModel').innerHTML = `<b>${info.name}</b> · ${info.parameters} params · val MAE ${info.valMAE}`;
  try {
    const gl = renderer.getContext();
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const gpu = ext ? String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)) : '';
    const intel = gpu.match(/Intel[^,()]*/);
    const label = intel ? `Intel GPU · ${intel[0].trim()} (ANGLE)` : (gpu ? `GPU · ${gpu.replace(/^ANGLE \(/, '').slice(0, 52)}` : 'WebGL renderer');
    $('aiDevice').innerHTML = `On-device CPU inference · ${navigator.hardwareConcurrency || '?'} threads<br>${label}`;
  } catch (e) { /* keep default label */ }
}
$('btnBench').addEventListener('click', () => {
  const r = ai.benchmark(3000);
  $('benchResult').innerHTML =
    `<b>${r.iters.toLocaleString()} inferences in ${r.totalMs.toFixed(1)} ms</b> — ` +
    `${r.avgMs.toFixed(4)} ms each (${Math.round(1000 / r.avgMs).toLocaleString()}/s) on this CPU. ` +
    `The director needs ~2/s, so AI costs &lt;0.02% of a core.`;
});

// ---------------------------------------------------------------- game flow
function resetRun() {
  clearWorld();
  Object.assign(S, {
    time: 0, distance: 0, speed: 12, px: 0, vx: 0, py: 0, vy: 0, grounded: true,
    score: 0, cleaned: 0, crashes: 0, nearMisses: 0, resilience: 100,
    invulnUntil: -1, crashSlowUntil: -1, shake: 0,
    rain: 0, rainTarget: 0, stormTimer: 16, stormEnd: 0,
    nextRowDist: 0, lastObstacleDist: -999, lastRampDist: -999,
    nextTrainAt: 380, nextTractorAt: 240, nextFlockAt: 200,
    aiTimer: 0, events: { crash: [], collect: [], near: [] },
    garbageLevel: [0.1, 0.05, 0.15], rampHintShown: false, overShown: false,
  });
  ai.reset();
  nextRowIndex = 0;
  while (S.nextRowDist < S.distance + VIEW_Z * -1 + SEG) {
    spawnRow(S.nextRowDist); S.nextRowDist += SEG;
  }
  updateHUD(true);
}
function startGame() {
  SoundFX.ensure();
  syncOptions();
  resetRun();
  S.mode = 'playing';
  $('menu').classList.add('hidden');
  $('pauseMenu').classList.add('hidden');
  $('overMenu').classList.add('hidden');
  $('hud').classList.remove('hidden');
  if (window.innerWidth > 900) $('aiPanel').classList.remove('hidden'); else $('aiPanel').classList.add('hidden');
  showBanner('💧 Roll! Clean the drains, dodge the floods', 2600);
}
function toMenu() {
  S.mode = 'menu';
  $('overMenu').classList.add('hidden'); $('pauseMenu').classList.add('hidden');
  $('hud').classList.add('hidden'); $('menu').classList.remove('hidden');
  resetRun();
}
function gameOver() {
  if (S.mode !== 'playing') return;
  S.mode = 'over';
  burst(S.px, 0.6, 0, 22, 4, 6);
  SoundFX.crash();
  setTimeout(() => {
    if (S.mode !== 'over' || S.overShown) return;
    S.overShown = true;
    const info = ai.modelInfo(), lat = ai.latencyStats();
    const elapsed = `${Math.floor(S.time / 60)}:${String(Math.floor(S.time % 60)).padStart(2, '0')}`;
    $('overBlurb').textContent = S.distance > 900
      ? 'The canal gates held longer than most. The city engineers salute you.'
      : 'The drains won this time — the City AI has already logged what to fix.';
    $('finalStats').innerHTML = [
      [`${Math.floor(S.distance).toLocaleString()} m`, `${elapsed} elapsed · distance rolled`],
      [S.score.toLocaleString(), 'points'],
      [S.cleaned, '💧 drains cleaned'],
      [S.crashes, '💥 crashes'],
      [S.nearMisses, '😮 near misses'],
      [`${lat.avgMs.toFixed(3)} ms`, `AI inference avg · ${info.decisions} decisions`],
    ].map(([v, l]) => `<div><b>${v}</b><small>${l}</small></div>`).join('');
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
$('btnResume').addEventListener('click', togglePause);
$('btnRestart1').addEventListener('click', startGame);
$('btnMenu1').addEventListener('click', toMenu);
$('btnMenu2').addEventListener('click', toMenu);
$('btnPause').addEventListener('click', togglePause);
$('btnSound').addEventListener('click', () => { SoundFX.ensure(); toggleSound(); });
$('btnAI').addEventListener('click', toggleAIPanel);
$('btnFull').addEventListener('click', () => {
  if (document.fullscreenElement) document.exitFullscreen();
  else $('scene').requestFullscreen?.().catch(() => {});
});
$('btnCopy').addEventListener('click', async () => {
  const lat = ai.latencyStats();
  const txt = `Drop Runner — Rebuild India | ${Math.floor(S.distance)} m, ${S.score} pts, ` +
    `${S.cleaned} drains cleaned, ${S.crashes} crashes | City AI: ${ai.modelInfo().decisions} decisions, ` +
    `avg inference ${lat.avgMs.toFixed(3)} ms on-device (Intel CPU)`;
  try { await navigator.clipboard.writeText(txt); $('copyNote').textContent = 'Copied: ' + txt; }
  catch (e) { $('copyNote').textContent = txt; }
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

function crash(kind) {
  if (S.mode === 'menu' || demoMode) return;
  if (S.time < S.invulnUntil || S.mode !== 'playing') return;
  S.invulnUntil = S.time + 1.2;
  S.crashSlowUntil = S.time + 1.6;
  S.crashes++; pushEvent('crash');
  S.resilience = clamp(S.resilience - 12, 0, 100);
  S.shake = 0.5;
  burst(S.px, 0.7, -0.5, 14, 3, 4);
  SoundFX.crash();
  showToast(kind === 'barrier' ? '💥 Barrier! Jump the striped boards' : '💥 Crash! Resilience −12');
  if (S.resilience <= 0) gameOver();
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
    ai.update({
      speed: S.speed, playerX: S.px,
      crashRate: attract ? 0.15 : crashDelivery,
      collectRate: attract ? 0.55 : collectDelivery,
      nearMissRate: attract ? 0.3 : nearDelivery,
      rain: S.rain, biome: biomeAt(S.distance), dt: 0.5,
    });
    for (let i = 0; i < 3; i++) ai.setGarbage(i, S.garbageLevel[i]);
    SoundFX.setRain(S.rain);
  }

  // --- storm cycle ---
  S.stormTimer -= dt;
  if (S.rainTarget === 0 && S.stormTimer <= 0) {
    S.rainTarget = biomeAt(S.distance) === 0 ? 0.9 : 0.55;
    S.stormEnd = S.time + 9 + Math.random() * 5;
    if (playing) showBanner(biomeAt(S.distance) === 0 ? '🌧️ Storm surge — flood risk rising!' : '💨 Dust wind rising on the farm', 3000);
  }
  if (S.rainTarget > 0 && S.time > S.stormEnd) {
    S.rainTarget = 0; S.stormTimer = 24 + Math.random() * 18;
  }
  S.rain = lerp(S.rain, S.rainTarget, 1 - Math.exp(-dt * 0.8));

  // --- speed ---
  const diff = ai.outputs.difficulty;
  let targetSpeed;
  if (S.mode === 'over') targetSpeed = 0;
  else if (attract) targetSpeed = 15;
  else {
    targetSpeed = 13.5 + diff * 6.5 + Math.min(S.distance / 1800, 3);
    if (opts.assist) targetSpeed = Math.min(targetSpeed, 13.5);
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
    if (e.selfSpeed) dz += e.selfSpeed * dt;
    e.z += dz; e.obj.position.z = e.z;
    if (e.core) { e.core.rotation.y += dt * 4; e.obj.position.y = (e.baseY ?? 0) + Math.sin(S.time * 3 + e.x) * 0.08; }
    if (e.z > 18) { scene.remove(e.obj); entities.splice(i, 1); continue; }

    // ramp launch
    if (e.kind === 'ramp' && !e.used && S.grounded && e.z > -1.9 && e.z < 0.9 && Math.abs(S.px - e.x) < 1.25) {
      e.used = true; S.vy = 13.8; S.grounded = false; SoundFX.jump();
      burst(S.px, 0.5, -1, 8, 2, 3);
    }
    // flood puddle drag
    if (e.kind === 'flood' && S.grounded && Math.abs(S.px - e.x) < 1.3 && Math.abs(e.z) < 1.8) {
      flooded = true;
      if (Math.random() < dt * 6) SoundFX.splash();
    }
    // collisions
    const dx = S.px - e.x;
    if (e.kind === 'drop' && !e.hit) {
      const dy = (S.py + 0.42) - (e.obj.position.y);
      if (dx * dx + e.z * e.z + dy * dy < 1.15) {
        e.hit = true; e.obj.visible = false;
        if (playing) {
          S.score += 10; S.cleaned++; pushEvent('collect');
          S.resilience = clamp(S.resilience + 1.6, 0, 100);
        }
        burst(e.x, e.obj.position.y, e.z, 6, 2, 3);
        SoundFX.collect();
      }
    } else if ((e.kind === 'garbage' || e.kind === 'tractor') && !e.hit) {
      const rr = e.r + 0.38;
      if (dx * dx + e.z * e.z < rr * rr && S.py < 1.0) { e.hit = true; crash(e.kind); }
    } else if (e.kind === 'barrier' && !e.hit) {
      const rr = e.r + 0.3;
      if (dx * dx + e.z * e.z < rr * rr && S.py < 0.78) { e.hit = true; crash('barrier'); }
    }
    // near miss: a hazard sweeps past you closely, untouched
    if (!e.passed && e.z > 0.6) {
      e.passed = true;
      if ((e.kind === 'garbage' || e.kind === 'barrier') && !e.hit && Math.abs(dx) < 1.75 && playing) {
        S.nearMisses++; pushEvent('near'); S.score += 5;
        if (S.nearMisses % 3 === 0) showToast('😮 Near miss! +5');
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
      if (playing) { S.score += 2; showToast('🐔 Boop! Chicken scattered (+2)'); }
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
    S.nextTrainAt = S.distance + 2600 + Math.random() * 900;
    if (zoneNow === 0) spawnTrain();
  }
  if (S.distance > S.nextTractorAt) {
    S.nextTractorAt = S.distance + 1500 + Math.random() * 700;
    if (zoneNow === 1) spawnTractor();
  }
  if (S.distance > S.nextFlockAt) {
    S.nextFlockAt = S.distance + 1900 + Math.random() * 800;
    if (zoneNow === 1) spawnFlock();
  }
  // garbage blockage slowly clears as you progress (and instantly near pickups you collect)
  for (let i = 0; i < 3; i++) S.garbageLevel[i] = clamp(S.garbageLevel[i] - dt * 0.008, 0.03, 1);

  // --- cosmetic animation ---
  for (const w of windmillBlades) w.rotation.z += dt * (2.2 + S.rain * 5);
  for (let i = animators.length - 1; i >= 0; i--) {
    animators[i].fn(S.time);
    if (animators[i].obj.position.z > 18) animators.splice(i, 1);
  }
  for (const p of particles) {
    if (p.life <= 0) continue;
    p.life -= dt;
    p.vy -= 9 * dt;
    p.m.position.x += p.vx * dt; p.m.position.y += p.vy * dt; p.m.position.z += (p.vz + spd * 0.4) * dt;
    if (p.life <= 0 || p.m.position.y < 0) { p.life = 0; p.m.visible = false; }
  }

  // --- player visuals ---
  playerG.position.set(S.px, S.py + 0.42, 0);
  ballMesh.rotation.x -= (spd * dt) / 0.42;
  ballMesh.rotation.z = -S.vx * 0.02;
  const squash = S.squashT > 0 ? 1 - S.squashT * 1.4 : 1;
  const stretch = S.grounded ? 1 : clamp(1 + Math.abs(S.vy) * 0.008, 1, 1.15);
  playerG.scale.set(2 - squash > 1.15 ? 1.15 : 1 / Math.sqrt(squash * stretch), squash * stretch, 1 / Math.sqrt(squash * stretch));
  const blink = S.time < S.invulnUntil && Math.floor(S.time * 12) % 2 === 0;
  ballMesh.visible = !blink;
  playerRing.position.set(S.px, 0.045, 0);
  playerRing.scale.setScalar(S.grounded ? 1 : clamp(1 - S.py * 0.09, 0.55, 1));
  playerShadow.position.set(S.px, 0.035, 0);
  playerShadow.scale.setScalar(clamp(1 - S.py * 0.12, 0.4, 1));

  // --- atmosphere ---
  const rain = S.rain;
  rainPts.material.opacity = rain * 0.75;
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
  const skySun = new THREE.Color(0x8ecfee), skyStorm = new THREE.Color(0x5f7589);
  scene.background.lerpColors(skySun, skyStorm, rain * 0.85);
  scene.fog.color.copy(scene.background);
  sun.intensity = lerp(1.7, 0.75, rain);
  hemi.intensity = lerp(1.05, 0.8, rain);
  M.canalTrack.color.setHex(0xa9d9f2).lerp(new THREE.Color(0x5f97b5), rain * 0.8);
  M.baseGround.color.setHex(biomeAt(S.distance) === 0 ? 0x7fae7a : 0xd97c1e);

  // --- camera ---
  const aspect = camera.aspect || 1;
  const portrait = aspect < 0.95;
  const camBack = portrait ? 10.5 : 7.8;
  S.shake = Math.max(0, S.shake - dt * 1.8);
  const shx = S.shake > 0 ? (Math.random() - 0.5) * S.shake : 0;
  const shy = S.shake > 0 ? (Math.random() - 0.5) * S.shake : 0;
  camera.position.set(S.px * 0.55 + shx, 5.0 + S.py * 0.38 + shy, camBack);
  camera.lookAt(S.px * 0.82, 1.15 + S.py * 0.25, -11);
  const targetFov = 62 + clamp(spd / 22, 0, 1) * 7;
  if (Math.abs(camera.fov - targetFov) > 0.1) { camera.fov = lerp(camera.fov, targetFov, dt * 3); camera.updateProjectionMatrix(); }

  // --- HUD ---
  S.hudTimer += dt;
  if (S.hudTimer >= 0.1) { S.hudTimer = 0; updateHUD(); }
}

function updateHUD(force) {
  $('hudScore').textContent = S.score.toLocaleString();
  $('hudDist').textContent = Math.floor(S.distance).toLocaleString();
  $('hudClean').textContent = S.cleaned;
  $('hudZone').textContent = biomeAt(S.distance) === 0 ? '🌸 Canal City' : '🍂 Harvest Farm';
  const res = Math.round(S.resilience);
  $('resPct').textContent = res + '%';
  const rb = $('resBar'); rb.style.width = res + '%';
  rb.style.background = res < 30 ? '#ff5d5d' : res < 55 ? '#ffc53d' : '#17b9a5';
  const d = Math.round(ai.outputs.difficulty * 100);
  $('diffPct').textContent = d + '%';
  $('diffBar').style.width = d + '%';
  $('hudSpeed').textContent = Math.round(S.speed * 3.6);
  if (!$('aiPanel').classList.contains('hidden') && ai.features) {
    ai.features.forEach((v, i) => {
      aiInputRows[i].bar.style.width = Math.round(v * 100) + '%';
      aiInputRows[i].val.textContent = Math.round(v * 100);
    });
    const outs = [ai.outputs.difficulty, ...ai.outputs.flood];
    outs.forEach((v, i) => {
      aiOutputRows[i].bar.style.width = Math.round(v * 100) + '%';
      aiOutputRows[i].val.textContent = Math.round(v * 100);
      aiOutputRows[i].row.classList.toggle('danger', i > 0 && v > 0.62);
    });
    const lat = ai.latencyStats();
    $('aiStats').innerHTML = `decisions <b>${ai.decisions}</b> · inference avg <b>${lat.avgMs.toFixed(3)} ms</b> ` +
      `(p95 ${lat.p95Ms.toFixed(3)}) · <b>${Math.round(S.fps)} fps</b>`;
  }
}

// ---------------------------------------------------------------- boot & loop
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
}
addEventListener('resize', resize);
resize();
resetRun();            // attract mode behind the menu
syncOptions();
if (params.get('autostart') === '1' || demoMode) startGame();
// Debug/testing hooks (used for screenshots & demo recording, harmless in play):
//   ?dist=620  start at a given distance (farm biome, tunnel approaches, ...)
//   ?storm=1   start inside a storm event
if (params.has('dist')) {
  const d = parseFloat(params.get('dist'));
  if (Number.isFinite(d) && d > 0) {
    S.distance = d;
    S.nextRowDist = Math.ceil(d / SEG) * SEG;
    S.nextTrainAt = d + 500; S.nextTractorAt = d + 650; S.nextFlockAt = d + 450;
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
  renderer.render(scene, camera);
}
loop();

// debug / judging hooks (also used by automated tests & demo recording)
window.__game = {
  state: S, ai, startGame, resetRun, spawnRow, spawnTrain, spawnTractor, spawnFlock,
  crash, gameOver,
  benchmark: (n) => ai.benchmark(n),
  setSpeed: (v) => { S.speed = v; },
  teleport: (x) => { S.px = x; },
  getEntities: () => entities,
  getBirds: () => birds,
};
