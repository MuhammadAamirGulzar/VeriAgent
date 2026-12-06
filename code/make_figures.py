"""Step 5: figures for the paper, drawn only from the saved result files."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figs"
FIG.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "pdf.fonttype": 42})
r = json.loads((RES / "results.json").read_text())

fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.3))
for split, name, marker in [("test", "In-domain", "o"), ("ood", "Out-of-domain", "s")]:
    curves = [i[split]["curve"] for i in r["main_info"]]
    x = [np.mean([c[j]["ms"] for c in curves]) for j in range(len(curves[0]))]
    y = [np.mean([c[j]["auc"] for c in curves]) for j in range(len(curves[0]))]
    line, = ax[0].plot(x, y, marker=marker, ms=3.5, label=f"Planner, {name}")
    full = r["main"][split]["Gated fusion (all)"]
    ax[0].plot(full["ms"][0], full["auc"][0], "*", ms=8, color=line.get_color(),
               label=f"All agents, {name}")
ax[0].set_xlabel("Mean agent latency per image (ms)")
ax[0].set_ylabel("AUC")
ax[0].set_title(r"(a) AUC vs. cost as $\lambda$ varies")
ax[0].legend(fontsize=6)

P = np.load(RES / "probs_test.npz")
y = P["y"]
cov = np.linspace(0.4, 1.0, 61)
for name, style in [("A1 CLIP", "--"), ("Uniform average", "-."), ("Logistic stacking", ":"),
                    ("Gated fusion (all)", "-"), ("Planner (ours)", "-")]:
    p = P[name]
    order = np.argsort(-np.abs(p - 0.5))
    correct = ((p >= 0.5) == y)[order]
    ax[1].plot(cov, [1 - correct[:int(c * len(y))].mean() for c in cov], style, lw=1.2, label=name.replace("A1 ", ""))
ax[1].set_xlabel("Coverage (fraction not referred)")
ax[1].set_ylabel("Error rate on retained images")
ax[1].set_title("(b) Risk vs. coverage, in-domain")
ax[1].legend(fontsize=6)
fig.tight_layout()
fig.savefig(FIG / "curves.pdf")
print("saved", FIG / "curves.pdf")

for s in ["test", "ood", "jpeg50", "blur"]:
    print(s, "mean usage", np.mean([i[s]["usage"] for i in r["main_info"]], 0).round(2))
logo = r["logo"]
for m in next(iter(logo.values())):
    print(f"{m:22s} LOGO mean AUC {np.mean([v[m]['auc'][0] for v in logo.values()]):.3f}")
