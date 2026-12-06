"""Step 6: LaTeX result tables generated directly from results.json (no hand-typed numbers)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
r = json.loads((ROOT / "results" / "results.json").read_text())
ROWS = [("A1 CLIP", "CLIP probe"), ("A2 DINOv2", "DINOv2 probe"), ("A3 Frequency", "Frequency"),
        ("A4 Semantic", "Semantic"), (None, None), ("Uniform average", "Uniform average"),
        ("Logistic stacking", "Logistic stacking"), ("Gated fusion (all)", "Convex gate (all)"),
        (None, None), ("Fixed order + stop", "Fixed order + stop"),
        ("Random order + stop", "Random order + stop"), ("Planner (ours)", "Learned planner")]


def bold_best(values, higher=True, digits=3):
    best = round(max(values) if higher else min(values), digits)
    return [f"\\textbf{{{v:.{digits}f}}}" if round(v, digits) == best else f"{v:.{digits}f}" for v in values]


def table(path, caption, label, header, cols, wide):
    names = [n for k, n in ROWS if k]
    body = {n: [] for n in names}
    for getter, higher, digits in cols:
        vals = [getter(k) for k, _ in ROWS if k]
        cells = bold_best(vals, higher, digits) if higher is not None else [f"{v:.{digits}f}" for v in vals]
        for n, c in zip(names, cells):
            body[n].append(c)
    env = "table*" if wide else "table"
    lines = [f"\\begin{{{env}}}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
             f"\\begin{{tabular}}{{@{{}}l{'c' * len(cols)}@{{}}}}", "\\toprule", header + " \\\\", "\\midrule"]
    for k, n in ROWS:
        lines.append("\\midrule" if k is None else f"{n} & " + " & ".join(body[n]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    (ROOT / "results" / path).write_text("\n".join(lines) + "\n")


m = r["main"]


def col(split, key):
    return lambda name: m[split][name][key][0]


table("tab_indomain.tex",
      "Round~1 (convex gate), in-domain test (3{,}500 images), mean of 3 seeds. Acc@80: accuracy on the "
      "80\\% most confident images. Best per column in bold.",
      "tab:indomain", "Method & AUC & EER & ECE & Acc@80 & Calls & ms",
      [(col("test", "auc"), True, 3), (col("test", "eer"), False, 3),
       (col("test", "ece"), False, 3), (col("test", "acc@80"), True, 3), (col("test", "calls"), None, 2),
       (col("test", "ms"), None, 0)], False)


def logo(name):
    return float(np.mean([v[name]["auc"][0] for v in r["logo"].values()]))


table("tab_shift.tex",
      "AUC under distribution shift (mean of 3 seeds). LOGO: leave-one-generator-out, mean of 7 folds.",
      "tab:shift", "Method & LOGO & Defactify & JPEG 50 & Blur",
      [(logo, True, 3), (col("ood", "auc"), True, 3), (col("jpeg50", "auc"), True, 3),
       (col("blur", "auc"), True, 3)], False)
print("tables written")
