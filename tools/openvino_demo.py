#!/usr/bin/env python3
"""
Optional Intel OpenVINO path for the City AI model.

Exports the shipped MLP weights (src/model.json) to an OpenVINO IR model,
compiles it for the Intel CPU, verifies it against a NumPy forward pass,
and benchmarks inference latency. The browser game does NOT depend on
this script — it ships so the Intel Windows demo station can show the
same network running under Intel OpenVINO if desired.

Usage (on the Intel Windows demo machine):
    pip install openvino numpy
    python tools/openvino_demo.py            # uses CPU by default
    python tools/openvino_demo.py --device GPU
"""
import argparse, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="CPU", help="OpenVINO device, e.g. CPU or GPU (Intel iGPU)")
    ap.add_argument("--iters", type=int, default=20000)
    args = ap.parse_args()

    try:
        import openvino as ov
    except ImportError:
        sys.exit("openvino not installed. Run: pip install openvino numpy")

    with open(os.path.join(ROOT, "src", "model.json")) as f:
        M = json.load(f)
    W1 = np.array(M["W1"], dtype=np.float32)          # [11,16]
    b1 = np.array(M["b1"], dtype=np.float32).reshape(1, -1)
    W2 = np.array(M["W2"], dtype=np.float32)          # [16,4]
    b2 = np.array(M["b2"], dtype=np.float32).reshape(1, -1)

    ops = ov.opset13
    x = ops.parameter([1, M["inputSize"]], ov.Type.f32, name="features")
    h = ops.tanh(ops.add(ops.matmul(x, ops.constant(W1), False, False),
                         ops.constant(b1)))
    y = ops.sigmoid(ops.add(ops.matmul(h, ops.constant(W2), False, False),
                            ops.constant(b2)))
    y.output(0).set_names({"output"})
    model = ov.Model([y], [x])
    out_path = os.path.join(ROOT, "tools", "city_director")
    ov.save_model(model, out_path + ".xml")
    print(f"saved OpenVINO IR -> {out_path}.xml/.bin")

    core = ov.Core()
    devices = core.available_devices
    print(f"OpenVINO {ov.__version__} devices: {devices}")
    try:
        compiled = core.compile_model(model, args.device)
    except Exception as e:  # e.g. no working OpenCL GPU stack on this machine
        sys.exit(f"Could not compile for device {args.device!r}: {e}\n"
                 f"Available devices: {devices}. The CPU path is the demo path.")

    sample = np.array([[0.45, 0.5, 0.2, 0.5, 0.3, 0.3, 0.4, 0.0, 0.3, 0.25, 0.35]], dtype=np.float32)
    ref = 1 / (1 + np.exp(-(np.tanh(sample @ W1 + b1) @ W2 + b2)))
    got = list(compiled(sample).values())[0][0]
    err = float(np.max(np.abs(ref[0] - got)))
    print(f"sample input -> numpy {np.round(ref[0], 4)}")
    print(f"sample input -> openvino[{args.device}] {np.round(got, 4)}  max|diff|={err:.2e}")
    assert err < 1e-4, "OpenVINO output diverges from the shipped JS/NumPy model"

    # warmup + benchmark
    for _ in range(200):
        compiled(sample)
    t0 = time.perf_counter()
    for _ in range(args.iters):
        compiled(sample)
    dt = (time.perf_counter() - t0) / args.iters * 1000
    print(f"device={args.device}  {args.iters} inferences: {dt:.4f} ms each "
          f"({args.iters / (dt * args.iters / 1000):,.0f}/s) — game needs 2/s")


if __name__ == "__main__":
    main()
