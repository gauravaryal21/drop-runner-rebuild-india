#!/usr/bin/env python3
"""
Train the on-device "City AI" model shipped with Drop Runner.

Architecture (inference runs in plain JS on an Intel CPU, no server/cloud):
  inputs  (11): speed, playerX, crashRate, collectRate, nearMissRate,
                runTime, rainIntensity, biome, laneWaterL, laneWaterC, laneWaterR
  hidden  (16): tanh
  outputs (4) : difficulty, floodRiskL, floodRiskC, floodRiskR   (sigmoid 0..1)

The lane-water inputs come from a small drainage simulator in src/ai.js
(water/garbage state per lane). The MLP turns player-skill features +
drainage state into (a) an adaptive-difficulty setting and (b) per-lane
flood risks used to spawn/warn hazards ahead of the player.

Teacher: smooth, documented ground-truth functions of the same features.
We train the MLP to regress them from synthetic scenario samples so the
shipped model is a real trained network (weights in src/model.js), fast
enough (<0.1 ms) to run every 0.5 s on any Intel Core CPU. No claim is made
that the teacher itself is learned from real-world flood data -- see
README "Honest AI notes".

Run:  python3 tools/train_model.py     (needs only numpy)
Out:  src/model.js, src/model.json, tools/metrics.json
"""
import json, math, os
import numpy as np

rng = np.random.default_rng(20261215)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def sigmoid(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))

def make_samples(n):
    rain  = rng.random(n) ** 1.4                      # storms are occasional
    biome = (rng.random(n) < 0.5).astype(float)       # 0 canal city, 1 farm
    # lane water: common rain factor + per-lane drainage quirks
    common = np.clip(0.10 + 0.75 * rain + 0.15 * rng.random(n), 0, 1)
    lane_quirk = rng.random((n, 3)) * 0.55
    canal_bias = np.array([0.05, 0.0, 0.10]) * (1 - biome)[:, None]
    farm_bias  = np.array([0.0, 0.08, 0.0]) * biome[:, None]
    water = np.clip(common[:, None] * 0.7 + lane_quirk * 0.45 + canal_bias + farm_bias, 0, 1)

    speed   = rng.random(n)
    player_x = rng.random(n)
    # plausible player-skill feature bundles (skilled players collect more,
    # crash less; struggling players the reverse)
    skill_latent = rng.random(n)
    crash   = np.clip(0.55 - 0.45 * skill_latent + rng.normal(0, 0.13, n), 0, 1)
    collect = np.clip(0.15 + 0.70 * skill_latent + rng.normal(0, 0.13, n), 0, 1)
    near    = np.clip(0.10 + 0.55 * skill_latent + rng.normal(0, 0.15, n), 0, 1)
    runtime = rng.random(n)

    X = np.column_stack([speed, player_x, crash, collect, near,
                         runtime, rain, biome, water[:, 0], water[:, 1], water[:, 2]])

    # ---- teacher targets -------------------------------------------------
    difficulty = np.clip(
        0.28 + 0.42 * collect - 0.34 * crash + 0.18 * near
        + 0.16 * runtime + 0.10 * rain + 0.05 * (biome - 0.5), 0.06, 0.96)
    flood = np.clip(0.06 + 0.72 * water + 0.22 * rain[:, None] * water + 0.08 * rain[:, None], 0.01, 0.97)
    Y = np.column_stack([difficulty, flood])
    return X, Y

X, Y = make_samples(24000)
idx = rng.permutation(len(X)); X, Y = X[idx], Y[idx]
cut = int(0.85 * len(X))
Xtr, Ytr, Xva, Yva = X[:cut], Y[:cut], X[cut:], Y[cut:]

IN, HID, OUT = 11, 16, 4
W1 = rng.normal(0, math.sqrt(2 / IN), (IN, HID)); b1 = np.zeros(HID)
W2 = rng.normal(0, math.sqrt(2 / HID), (HID, OUT)); b2 = np.zeros(OUT)
params = [W1, b1, W2, b2]
m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
B1, B2, LR, EPOCHS, BS = 0.9, 0.999, 0.02, 260, 512

def forward(x, P):
    h = np.tanh(x @ P[0] + P[1])
    return sigmoid(h @ P[2] + P[3]), h

for epoch in range(1, EPOCHS + 1):
    perm = rng.permutation(len(Xtr))
    for s in range(0, len(Xtr), BS):
        b = perm[s:s + BS]; xb, yb = Xtr[b], Ytr[b]
        out, h = forward(xb, params)
        d_out = (out - yb) * out * (1 - out) / len(b) * 2          # MSE grad
        gW2 = h.T @ d_out; gb2 = d_out.sum(0)
        dh = (d_out @ params[2].T) * (1 - h ** 2)
        gW1 = xb.T @ dh;   gb1 = dh.sum(0)
        grads = [gW1, gb1, gW2, gb2]
        t = epoch * 1000 + s
        for i in range(4):
            m[i] = B1 * m[i] + (1 - B1) * grads[i]
            v[i] = B2 * v[i] + (1 - B2) * grads[i] ** 2
            mh = m[i] / (1 - B1 ** min(t, 300)); vh = v[i] / (1 - B2 ** min(t, 300))
            params[i] -= LR * mh / (np.sqrt(vh) + 1e-8)
    if epoch % 65 == 0 or epoch == EPOCHS:
        pv, _ = forward(Xva, params)
        print(f"epoch {epoch:3d}  val MAE={np.abs(pv - Yva).mean():.4f}")

pred, _ = forward(Xva, params)
mae = np.abs(pred - Yva).mean(0)
metrics = {
    "architecture": "11 -> 16 (tanh) -> 4 (sigmoid)",
    "parameters": int(sum(p.size for p in params)),
    "trainSamples": int(len(Xtr)), "valSamples": int(len(Xva)),
    "valMAE_perOutput": {"difficulty": round(float(mae[0]), 4),
                         "floodL": round(float(mae[1]), 4),
                         "floodC": round(float(mae[2]), 4),
                         "floodR": round(float(mae[3]), 4)},
    "valMAE_mean": round(float(mae.mean()), 4),
    "seed": 20261215,
}
print(json.dumps(metrics, indent=2))

W1, b1, W2, b2 = [p.tolist() for p in params]
model = {"inputSize": IN, "hiddenSize": HID, "outputSize": OUT,
         "features": ["speed","playerX","crashRate","collectRate","nearMissRate",
                      "runTime","rain","biome","waterL","waterC","waterR"],
         "outputs": ["difficulty","floodL","floodC","floodR"],
         "W1": W1, "b1": b1, "W2": W2, "b2": b2, "metrics": metrics}
with open(os.path.join(ROOT, "src", "model.json"), "w") as f: json.dump(model, f)
with open(os.path.join(ROOT, "src", "model.js"), "w") as f:
    f.write("// Auto-generated by tools/train_model.py -- do not edit by hand.\n")
    f.write("export const MODEL = " + json.dumps(model) + ";\n")
with open(os.path.join(ROOT, "tools", "metrics.json"), "w") as f:
    json.dump(metrics, f, indent=2)
print("wrote src/model.js, src/model.json, tools/metrics.json")
