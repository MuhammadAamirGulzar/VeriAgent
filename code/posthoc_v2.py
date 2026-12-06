"""Post-hoc comparisons on the round-2 seed-0 probabilities (chosen AFTER seeing Table II; see paper).
Writes results/posthoc_v2.json."""
import json

import numpy as np

import experiments as X

PAIRS = [("Additive_gate,_no_aug", "Uniform_average"),
         ("Additive_gate_+_aug_(ours)", "Logistic_stacking"),
         ("Additive_gate_+_aug_(ours)", "Convex_gate_+_aug")]
out = {}
for name in ["test", "fresh", "fresh_jpeg50", "fresh_blur", "fresh_noise", "fresh_ood", "jpeg50", "blur", "ood"]:
    d = np.load(X.OUT / f"v2_probs_{name}.npz")
    out[name] = {f"{a} - {b}": [float(v) for v in X.paired_bootstrap(d["y"], d[a], d[b])] for a, b in PAIRS}
    print(name, {k: [round(v, 4) for v in x] for k, x in out[name].items()}, flush=True)
(X.OUT / "posthoc_v2.json").write_text(json.dumps(out, indent=1))
