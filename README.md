# 💧 Drop Runner — Rebuild India

**Game for Good 2026** · Dept. of AI & Data Science

A 3D marble-runner remake of the reference game (`reference_game.mp4`, kept in the
workspace root) rebuilt as an **AI-powered urban-resilience mission**.

- **Track 1 — PS01 “Rebuild India: Intelligent Cities”** (primary): guide **Chip**,
  a heroic hovering Intel Core processor, through 5 districts — neon docks, a
  snowbound Arctic data center, neon Intel Metro, a glowing Chip Fab and a starry
  Orbital Lab — collect Core Energy, dodge flood lanes, drones and blockages, and
  cross the checkered-flag Intel City Gate at 2750 m.
- **Track 2 — AI Remake**: the reference is a classic rolling-ball runner; we recreate
  it in 3D with a meaningful AI mechanic that cannot work the same way without AI —
  an on-device neural **City Director** that predicts per-lane flood risk seconds
  ahead and adapts difficulty to each player.

Evaluation-criteria map (10 pts): creativity/gameplay innovation (3) — flood-prediction
lanes, storm events, patrol drones, sweeper bots, train/monorail NPC schedules; real-world
relevance (2) — monsoon flooding, drainage, energy-efficient free-cooling data centers;
meaningful Intel integration (3) — trained MLP inference + drainage simulation run
**100% on-device on the Intel CPU** (the director runs silently in-game; its
benchmark is a dev tool, see below);
technical execution / measurable demo (2) — unit tests, validation MAE, FPS
readouts, scripted demo mode.

## Screenshots & demo video

| Start menu | Neon Docks (portrait) |
|---|---|
| ![Start menu](docs/shot-menu.jpg) | ![Neon Docks](docs/shot-docks-portrait.jpg) |
| **Intel Metro — billboards, monorail, drones** | **Chip Fab — circuit floor, racks, robot arms** |
| ![Intel Metro](docs/shot-metro.jpg) | ![Chip Fab](docs/shot-fab.jpg) |
| **Arctic Data Center (portrait)** | **Orbital Lab — rockets, hologram planet** |
| ![Arctic Data Center](docs/shot-snow-portrait.jpg) | ![Orbital Lab](docs/shot-orbital.jpg) |
| **Win screen — Intel City Gate cleared** | **Checkered flags at the finish** |
| ![Win screen](docs/shot-win.jpg) | ![Finish flags](docs/shot-finish.jpg) |

▶ **Demo video:** [`docs/demo.mp4`](docs/demo.mp4) (~66 s, portrait) — Chip’s
autopilot run through Neon Docks (crane, boats), the Arctic Data Center
(patrol drone), Intel Metro (monorail, drone), the Chip Fab (sweeper bot,
magnet powerup), the Orbital Lab (rockets) and across the Intel City Gate —
checkered flags waving, checkered strip on the track, win screen and all. Recorded headless (software rendering); re-record on the Intel Windows
demo PC for the smoothest final cut (see checklist below).

## Play

| Input | Action |
|---|---|
| `←`/`→` or `A`/`D` | steer |
| `Space` / `W` / `↑` | jump (chevron ramps launch you automatically) |
| `↓` / `S` | brake |
| `P` pause · `M` sound · ⛶ button | pause / mute / fullscreen |
| Touch / mouse | drag to steer, tap to jump, on-screen buttons |
| Gamepad | left stick steers, A jumps |

Mobile portrait (like the reference video) and desktop landscape both work.
Accessibility options on the start screen: speed assist, high-contrast hazards,
large HUD text, calm mode (no flashing banners).

### Reference video → this remake

| `reference_game.mp4` | Drop Runner |
|---|---|
| Pink-blossom canal town, embankment train | 🌃 **Neon Docks** replaces the flooded canal city: dusk harbor boardwalk, container stacks with Intel adverts, portal cranes, bobbing boats, patrol drones |
| Bridges over the canal | Crane gantries + lantern strings span the track every ~130 m |
| Blue half-pipe aqueduct tunnel | Fab/Orbital light-beam gantries overhead in the neon districts |
| Yellow chevron ramps | Same ramps, launch you over arcs of glowing **Core Energy cells** |
| Autumn farm: barns, tractors, windmills, hay, pumpkins | ❄️ **Arctic Data Center** replaces the farm: snowfield, ice road, pine trees, server racks, igloo domes, cooling fans under the aurora |
| Chickens & sheep | Patrol **drones** (stay low!) and Fab **sweeper bots** replace the farm animals as moving hazards |
| Small black ball with blue splash ring | **“Chip”** — a hovering Intel Core processor (PCB, gold pins, glowing die) with energy ring + thruster |
| — (campaign extension) | 🌆 **Intel Metro**: glass towers with glowing Intel adverts, overhead **monorail**, traffic drones, crates |
| — (campaign extension) | 🏭 **Chip Fab**: circuit-trace floor, server racks, animated robot arms, giant chip props, laser barriers, sweeper bots |
| — (campaign extension) | 🚀 **Orbital Quantum Lab**: rocket pads, satellite dishes, hologram planet, starfield — same neon Fab aesthetic |
| — (campaign extension) | 🏁 Finish gate at 2750 m: **waving checkered flags** + checkered ground strip, win rank + endless mode |

The campaign runs through **5 districts of 550 m each**: 🌃 Neon Docks →
❄️ Arctic Data Center → 🌆 Intel Metro → 🏭 Chip Fab → 🚀 Orbital Lab. Storm events raise lane water
levels, spawn more flood hazards in the predicted lanes, and darken the sky — including
a forced **final storm** in the last 300 m.

**How it ends**
- 🏆 **Win:** cross the **Intel City Gate at 2750 m** — look for the big waving
  **checkered flags** on both pillars and the checkered strip across the track → +500 bonus,
  S/A/B/C rank, confetti rollout — then keep going in endless mode if you dare.
- 💀 **Lose:** all ❤️ hearts gone → Chip overheats and the run ends with a
  simple report (distance, score, Core Cells collected).
- The journey bar at the top tracks your progress through the districts. Along
  the way: 🔥 combo multiplier for chained pickups, 🎯 missions with point
  rewards, ⬆️ levels every 10 cleans (Chip burns brighter), 🛡️ shield pickups
  (absorb one crash) and 🧲 magnets (pull Core Cells to you for 10 s).

**Obstacles by district:** garbage piles / Intel crates / chip
crates, jumpable striped + laser barriers, flood, ice & coolant puddles (slow you),
Metro/Arctic **drones flying at jump height (stay low!)**, Fab/Orbital
**sweeper bots** patrolling sideways, and a **freight train crossing** the Docks
with real collision — dodge it three ways: brake (↓) and let it pass, **jump
the low flatcar** (marked with a bouncing green arrow), or thread a coupling gap.
**Boost pads** (⚡ chevron pads) speed Chip up for 2.6 s — while boosting you
**smash through** crates and barriers for bonus points.
Collect ⚡ Core Cells to charge the city (no passive healing — hearts only
come back from rare shield pickups protecting you, so drive carefully).
Crashes cost exactly **1 heart**; puddles only slow you.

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
- **NPC AI**: scheduled embankment train, overhead monorail, patrol drones and
  sweeper bots with on-screen warnings (`flockStep` boids remain in the AI
  module and unit tests for ambient critters).

### Intel integration & measurable demo

- Inference is plain JS executed by the browser on the **Intel CPU**, silently
  driving flood prediction and difficulty adaptation (no dashboard in the UI).
- Measurable on demand (dev tools, not in-game): `npm run bench` runs 20,000
  inferences of the shipped model — indicative result on the dev machine
  (Intel Core i5-12450H): ~0.001 ms/inference (~10⁶/s); the game needs 2/s.
  In the browser console: `__game.benchmark(3000)`.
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
behind the menu), `?autostart=1` (skip menu), `?dist=620` (Arctic Data Center),
`?dist=1150` (Intel Metro), `?dist=1720` (Chip Fab), `?dist=2135` (finish gate),
`?dist=172` (approach the tunnel), `?storm=1` (start in a storm surge).

## Sound

Fully procedural WebAudio (no audio files): a per-district music sequencer
(kick/hats/bass/arpeggio with echo, tempo+key change per district) woven with
a **nostalgic music-box bell motif** every four bars, the classic five-note
startup **bong** chime when a run starts and at the win, plus synthesised
SFX — combo-pitched Core Cell chimes, jump/crash/near-miss whooshes, powerup
and level-up jingles, a win fanfare, and rain/snow noise.
Toggle with `M` or the 🔊 button.

## Graphics

Stylised low-poly PBR with **PCF soft shadows** (sun shadow-box follows the
player), **environment reflections** (PMREM RoomEnvironment at 0.35 intensity
for metals/water/circuit floors), a **gradient sky dome + sun glow** tinted
per district, a cool fill light, and **UnrealBloom** post-processing
(vendored Three.js addons) so Chip’s die, lamps, billboards and Fab lights
genuinely glow. Per-biome skies/fog (Fab is a moody dusk, the Arctic a starry
aurora night, Orbital a starfield), Chip’s thruster glow, and ambient
particles (dock sparks, falling snow, metro sparkles, fab dust, orbital
stardust). An **auto-quality governor** steps bloom → shadows/env →
pixel-ratio down if FPS drops, so the demo stays smooth on Intel iGPUs.

## Submission checklist (deadline: 15 Dec 2026, 12:00 PM)

Per the problem statement, submit **before the deadline**:

1. **Live link** — deploy this folder to any static host. GitHub Pages example:
   push this folder as a repo → Settings → Pages → deploy from branch → URL is
   `https://<user>.github.io/<repo>/`. (Netlify/Vercel “drop folder” also works.)
   Live URL: **https://gauravaryal21.github.io/drop-runner-rebuild-india/**
2. **GitHub repo link** — https://github.com/gauravaryal21/drop-runner-rebuild-india
3. **Demo video** — a ready-made autopilot recording is in `docs/demo.mp4`
   (docks → arctic → metro → fab → orbital → finish-gate win). For the final submission,
   re-record on the Intel Windows PC (Win+G Game Bar or OBS), ideally portrait
   720×960 to mirror the reference: menu → neon docks run (crane, boat, ramp),
   storm surge → Arctic Data Center (patrol drone, aurora) → Intel Metro (monorail, drone) →
   Chip Fab → Orbital Lab (rocket) → cross the checkered finish gate →
   finish gate. Bench the AI on camera via `npm run bench` in a terminal if you like. The `?demo=1`
   autopilot makes hands-free recording easy.
4. Team ≤ 4, registered via the WhatsApp-group link.

> ⚠️ Platform rule: development/testing/final demo must be on **Intel-powered
> Windows PCs**. This repo was built and benchmarked on an Intel Core i5 machine;
> do the final run-through + video on the Intel Windows demo laptop.

## Tech & structure

- `index.html`, `css/style.css` — UI/HUD/menus
- `src/main.js` — Three.js world, gameplay, input, audio (WebAudio synth)
- `src/ai.js` — drainage simulator, MLP inference, boids, benchmark
- `src/model.js` / `model.json` — trained weights (generated, see `tools/train_model.py`)
- `vendor/three.module.js` + `vendor/addons/` — Three.js r160 + post-processing
  addons (vendored for offline/live-link use, loaded via import map)
- `tests/`, `tools/` — unit tests, training, benchmarks, OpenVINO export

All art is procedural/low-poly generated in code (canvas textures for brick,
chevrons, wheat, train livery). The **official Intel logo** (`assets/intellogo.png`,
supplied by the team and cropped square) appears in the menu/HUD/win strips
and is stamped onto Chip’s die, Metro billboards, crates and the finish
banner. Intel and the Intel logo are trademarks of Intel Corporation; shown
here for the Game for Good 2026 event.

## Known limitations / future work

- Flood “predictions” come from the simulator + synthetic-trained MLP, not
  historical rainfall data — a natural extension is training on municipal
  rain/drainage records.
- OpenVINO script is an optional benchmark path; the shipped game deliberately
  uses dependency-free JS inference so the live demo can never fail on drivers.
- High-score persistence is per-session; a leaderboard would need a backend.
