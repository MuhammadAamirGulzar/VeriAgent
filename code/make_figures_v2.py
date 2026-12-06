"""Round 2 figure (figs/curves_v2.pdf), drawn only from results_v2.json."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figs"
plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.grid": True, "grid.alpha": 0.3,
                     "pdf.fonttype": 42})
r = json.loads((RES / "results_v2.json").read_text())

fig, ax = plt.subplots(figsize=(3.4, 1.9))
for split, name, marker in [("fresh", "Fresh", "o"), ("fresh_blur", "Fresh blur", "^"),
                            ("fresh_ood", "Defactify", "s")]:
    curves = [i["curve"][split] for i in r["info"]]
    n = len(curves[0])
    x = [np.mean([c[j]["ms"] for c in curves]) for j in range(n)]
    y = [np.mean([c[j]["auc"] for c in curves]) for j in range(n)]
    line, = ax.plot(x, y, marker=marker, ms=3, lw=1, label=f"Planner, {name}")
    uni = r["main"][split]["Uniform average"]
    ax.plot(uni["ms"][0], uni["auc"][0], "x", ms=5, color=line.get_color(), label=f"Uniform avg., {name}")
    for j in range(n):
        print(split, "lambda", curves[0][j]["lam"], "auc", round(y[j], 3), "ms", round(x[j]))
ax.set_xlabel("Mean agent latency per image (ms)")
ax.set_ylabel("AUC")
ax.legend(fontsize=5, ncol=2, loc="lower right")
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "curves_v2.pdf")
print("saved", FIG / "curves_v2.pdf")
