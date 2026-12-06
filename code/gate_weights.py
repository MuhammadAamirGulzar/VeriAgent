"""Diagnostic: mean additive-gate weight a_k per agent on clean vs corrupted fresh images (seed 0).
Refits the same seed-0 models as experiments_v2.py; nothing is selected on the fresh data."""
import json

import numpy as np
import torch

import experiments as X
import experiments_v2 as V


def main():
    latency = json.loads((X.CACHE / "latency.json").read_text())
    ms = np.array([latency[a] for a in X.AGENTS], np.float32)
    cost = torch.tensor(ms / ms.sum())
    r2 = V.Round2(X.Pipeline(X.load("train"), X.load("calib"), X.load("meta"), cost), X.load("meta", "aug"))
    r2.fit_all(0, planner=False)
    out = {}
    for name in ["Additive gate + aug (ours)", "Additive gate, no aug"]:
        g = r2.gates[name][0]
        out[name] = {}
        for v in ["clean", "jpeg50", "blur", "noise"]:
            zt, c, _ = r2.p.prep(X.load("fresh", v))
            with torch.no_grad():
                w = g.weights(zt, c, torch.ones_like(zt, dtype=torch.bool)).mean(0).numpy()
            out[name][v] = dict(zip(X.AGENTS, map(float, w)))
            print(name, v, {a: round(float(x), 3) for a, x in zip(X.AGENTS, w)}, flush=True)
    (X.OUT / "gate_weights_v2.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
