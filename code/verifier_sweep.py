"""Step 4: sensitivity of the zoom-based verifier to its trigger threshold (all agents invoked).
Reported as an ablation only; the operating threshold is still chosen on meta-selection data."""
import json

import numpy as np
import torch

import experiments as X


def main():
    latency = json.loads((X.CACHE / "latency.json").read_text())
    ms = np.array([latency[a] for a in X.AGENTS], np.float32)
    cost = torch.tensor(ms / ms.sum())
    pipe = X.Pipeline(X.load("train"), X.load("calib"), X.load("meta"), cost)
    data = {s: (X.load(s), X.load(s, "zoom")) for s in ("test", "ood")}
    res = {}
    for seed in X.SEEDS:
        gate = X.fit_gate(*pipe.meta_fit, seed)
        for s, (d, z) in data.items():
            zt, c, y = pipe.prep(d)
            zz = pipe.prep(z)[0]
            full = torch.ones_like(zt, dtype=torch.bool)
            for tau in (0.5, 1.0, 2.0, 3.0, 4.0, 1e9):
                p, trig, redo = X.verify(gate, zt, zz, c, full, tau)
                r = X.metrics(p.numpy(), y.numpy())
                r["trigger"] = float(trig.float().mean())
                r["extra_ms"] = float((redo.float() @ torch.tensor(ms)).mean())
                res.setdefault(s, {}).setdefault(str(tau), []).append(r)
    out = {s: {t: {k: float(np.mean([r[k] for r in v])) for k in v[0]} for t, v in d.items()}
           for s, d in res.items()}
    (X.OUT / "verifier_sweep.json").write_text(json.dumps(out, indent=1))
    for s, d in out.items():
        for t, r in d.items():
            print(s, t, {k: round(r[k], 3) for k in ("auc", "acc", "ece", "trigger", "extra_ms")})


if __name__ == "__main__":
    main()
