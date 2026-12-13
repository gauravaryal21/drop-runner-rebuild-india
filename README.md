# 💧 Drop Runner — Rebuild India

**Game for Good 2026** · Dept. of AI & Data Science

A 3D marble-runner remake of the reference game (`reference_game.mp4`, kept in the
workspace root) rebuilt as an **AI-powered urban-resilience mission**.

- **Track 1 — PS01 “Rebuild India: Intelligent Cities”** (primary): guide a smart-city
  sensor droplet through a flooded canal city and a drought-hit farm — clean drains,
  dodge flood lanes, garbage blockages and crossing traffic.
- **Track 2 — AI Remake**: the reference is a classic rolling-ball runner; we recreate
  it in 3D with a meaningful AI mechanic that cannot work the same way without AI —
  an on-device neural **City Director** that predicts per-lane flood risk seconds
  ahead and adapts difficulty to each player.

Evaluation-criteria map (10 pts): creativity/gameplay innovation (3) — flood-prediction
lanes, storm events, flocking chickens, train/tractor NPC schedules; real-world
relevance (2) — monsoon flooding, drainage, water scarcity, farm resilience;
meaningful Intel integration (3) — trained MLP inference + drainage simulation run
**100% on-device on the Intel CPU**, with a live benchmark/dashboard in-game;
technical execution / measurable demo (2) — unit tests, validation MAE, FPS and
inference-latency readouts, scripted demo mode.

## Screenshots & demo video

| Start menu | Canal City (portrait, like the reference) |
|---|---|
| ![Start menu](docs/shot-menu.jpg) | ![Canal City](docs/shot-canal-portrait.jpg) |
| **Harvest Farm (portrait)** | **City report (game over)** |
| ![Harvest Farm](docs/shot-farm-portrait.jpg) | ![Game over](docs/shot-gameover.jpg) |

▶ **Demo video:** [`docs/demo.mp4`](docs/demo.mp4) (~31 s, portrait) — autopilot
canal run with embankment train, tunnel arch, storm surge with the Intel AI
panel + live benchmark, then the farm biome with tractor crossing. Recorded
headless (software rendering); re-record on the Intel Windows demo PC for the
smoothest final cut (see checklist below).

## Play

| Input | Action |
|---|---|
| `←`/`→` or `A`/`D` | steer |
| `Space` / `W` / `↑` | jump (chevron ramps launch you automatically) |
| `↓` / `S` | brake |
| `P` pause · `M` sound · `H` AI panel · `F`-style ⛶ button | pause / mute / Intel AI dashboard / fullscreen |
| Touch / mouse | drag to steer, tap to jump, on-screen buttons |
| Gamepad | left stick steers, A jumps |

Mobile portrait (like the reference video) and desktop landscape both work.
Accessibility options on the start screen: speed assist, high-contrast hazards,
large HUD text, calm mode (no flashing banners).

### Reference video → this remake

| `reference_game.mp4` | Drop Runner |
|---|---|
| Pink-blossom canal town, embankment train | Canal City: stone canal, houses, gulmohar-pink trees, moving train |
| Bridges over the canal | Bridges every ~100 m |
| Blue half-pipe aqueduct tunnel | Aqueduct arch-rib tunnel stretches |
| Yellow chevron ramps | Same ramps, launch you over droplet arcs |
| Autumn farm: barns, tractors, windmills, hay, pumpkins | Harvest Farm biome, same set dressed as drought farmland |
| Chickens & sheep | Flocking chickens (boids) that scatter; sheep pens |
| Small black ball with blue splash ring | “Drop”, the sensor marble, with splash ring + blob shadow |

Biomes alternate every 550 m. Storm events raise lane water levels (watch the AI
panel’s flood-risk bars climb), spawn more flood hazards in the predicted lanes,
and darken the sky. Collect 💧 droplets to clean drains (+resilience); crashes into
garbage/barriers/tractors cost resilience. Game over at 0%.

## The AI (honest notes)

Everything runs locally in the browser. No cloud, no server calls after page load.

- **Drainage simulator** (`CityAI` in `src/ai.js`): tracks water level per lane from
  rain inflow, per-lane drainage capacity and garbage blockage. This is a small
  physics-informed state estimator — the “city sensor network”.
- **Neural director**: an MLP `11 → 16 (tanh) → 4 (sigmoid)` maps
  `[speed, playerX, crashRate, collectRate, nearMissRate, runTime, rain, biome,
  waterL, waterC, waterR]` to `[difficulty, floodL, floodC, floodR]`.
  Difficulty retunes speed and obstacle density to the player’s recent performance
  (skilled → harder, struggling → gentler); flood risks weight which lanes get
  hazards when rows are generated ~6–8 s before the player reaches them, so
  warnings are always fair.
- **Training**: `tools/train_model.py` (NumPy only) trains the shipped weights
  (`src/model.js`) on 20,400 synthetic scenarios from a documented teacher
  function and validates on 3,600 held-out samples: **mean MAE 0.0041**
  (difficulty 0.0043, floods 0.0033–0.0052). The teacher is *not* real flood data —
  the claim is a real trained network + simulator driving gameplay, verified by
  `tests/ai.test.mjs` (incl. “skilled play raises difficulty; crashing lowers it”
  and “rain raises lane water and flood risk”).
- **NPC AI**: boids flocking for chickens (`flockStep`, separation + wander + flee
  player), scheduled train/tractor traffic with on-screen warnings.

### Intel integration & measurable demo

- Inference is plain JS executed by the browser on the **Intel CPU**; the in-game
  panel (press `H`) shows live inputs/outputs, decisions, avg/p95 inference ms,
  FPS, and the detected GPU (Intel Iris/UHD via WebGL on Windows).
- **Benchmark button** in the panel, or `npm run bench`, measures 20,000
  inferences. Indicative result on the dev machine (Intel Core i5-12450H):
  ~0.001 ms/inference (~10⁶ inferences/s) — the game needs 2 decisions/s.
  Re-run it live on the Intel Windows demo machine for the judges’ number.
- Optional: `tools/openvino_demo.py` exports the same weights to an **OpenVINO**
  model and benchmarks them on the Intel CPU (`pip install openvino`, then
  `python3 tools/openvino_demo.py`). The game itself does not depend on it.

## Run locally

```bash
cd reference_game
python3 -m http.server 8000        # or: npm start
# open http://localhost:8000   (ES modules need http, not file://)
```

No build step, no npm install needed to play (Three.js r160 is vendored in
`vendor/`, MIT-licensed). Node is only needed for tests/benchmarks:

```bash
npm test        # 7 node:test unit tests for the AI
npm run bench   # on-device inference benchmark
npm run train   # retrain src/model.js (needs: pip install numpy)
```

Debug/demo URL params: `?demo=1` (autopilot plays itself — also the attract mode
behind the menu), `?autostart=1` (skip menu), `?dist=620` (start in the farm),
`?dist=172` (approach the tunnel), `?storm=1` (start in a storm surge).

## Submission checklist (deadline: 15 Dec 2026, 12:00 PM)

Per the problem statement, submit **before the deadline**:

1. **Live link** — deploy this folder to any static host. GitHub Pages example:
   push this folder as a repo → Settings → Pages → deploy from branch → URL is
   `https://<user>.github.io/<repo>/`. (Netlify/Vercel “drop folder” also works.)
   Record the URL here: _TO FILL AFTER DEPLOY_
2. **GitHub repo link** — _TO FILL AFTER PUSH_
3. **Demo video** — a ready-made autopilot recording is in `docs/demo.mp4`.
   For the final submission, re-record on the Intel Windows PC (Win+G Game Bar
   or OBS), ideally portrait 720×960 to mirror the reference: menu → canal run
   (ramps, train, bridge, tunnel) → storm surge with the AI panel open (`H`) →
   farm (tractor, chickens) → press the **Benchmark AI** button on camera. The
   `?demo=1` autopilot makes hands-free recording easy.
4. Team ≤ 4, registered via the WhatsApp-group link.

> ⚠️ Platform rule: development/testing/final demo must be on **Intel-powered
> Windows PCs**. This repo was built and benchmarked on an Intel Core i5 machine;
> do the final run-through + video + benchmark screenshot on the Intel Windows
> demo laptop so the dashboard shows the Intel GPU string on camera.

## Tech & structure

- `index.html`, `css/style.css` — UI/HUD/menus
- `src/main.js` — Three.js world, gameplay, input, audio (WebAudio synth)
- `src/ai.js` — drainage simulator, MLP inference, boids, benchmark
- `src/model.js` / `model.json` — trained weights (generated, see `tools/train_model.py`)
- `vendor/three.module.js` — Three.js r160 (vendored for offline/live-link use)
- `tests/`, `tools/` — unit tests, training, benchmarks, OpenVINO export

All art is procedural/low-poly generated in code (canvas textures for brick,
chevrons, wheat, train livery) — no external assets to license.

## Known limitations / future work

- Flood “predictions” come from the simulator + synthetic-trained MLP, not
  historical rainfall data — a natural extension is training on municipal
  rain/drainage records.
- OpenVINO script is an optional benchmark path; the shipped game deliberately
  uses dependency-free JS inference so the live demo can never fail on drivers.
- High-score persistence is per-session; a leaderboard would need a backend.
