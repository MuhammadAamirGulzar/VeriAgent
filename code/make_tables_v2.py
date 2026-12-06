"""Round 2 tables, generated from results_v2.json (no hand-typed numbers)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
r = json.loads((ROOT / "results" / "results_v2.json").read_text())
m, logo = r["main"], r["logo"]
ROWS = [("Best single agent", "Best single agent$^\\ast$"), (None, None),
        ("Uniform average", "Uniform average"), ("Logistic stacking", "Logistic stacking"),
        ("Logistic stacking + aug", "Stacking + aug"), ("Context stacking + aug", "Context stacking + aug"),
        (None, None),
        ("Convex gate + aug", "Convex gate + aug"), ("Additive gate, no aug", "Additive gate, no aug"),
        ("Additive gate + aug (ours)", "Additive gate + aug (ours)"),
        ("Planner, additive gate (ours)", "Planner + additive gate (ours)")]


def get(split, key):
    return lambda k: m[split][k][key][0]


def logo_mean(k):
    return float(np.mean([v[k]["auc"][0] for v in logo.values()])) if k in logo["ADM"] else None


COLS = [(get("test", "auc"), True, 3), (get("fresh", "auc"), True, 3), (get("fresh", "ece"), False, 3),
        (get("fresh_jpeg50", "auc"), True, 3), (get("fresh_blur", "auc"), True, 3),
        (get("fresh_noise", "auc"), True, 3), (get("fresh_ood", "auc"), True, 3),
        (logo_mean, True, 3), (get("fresh", "calls"), None, 2), (get("fresh", "ms"), None, 0)]

keys = [k for k, _ in ROWS if k]
cells = {k: [] for k in keys}
for fn, higher, digits in COLS:
    vals = {k: fn(k) for k in keys}
    have = [v for v in vals.values() if v is not None]
    best = None if higher is None else round(max(have) if higher else min(have), digits)
    for k in keys:
        v = vals[k]
        if v is None:
            cells[k].append("--")
        elif best is not None and round(v, digits) == best:
            cells[k].append(f"\\textbf{{{v:.{digits}f}}}")
        else:
            cells[k].append(f"{v:.{digits}f}")

lines = ["\\begin{table*}[t]", "\\centering",
         "\\caption{Round~2 results, mean of 3 seeds. \\emph{Test}: round-1 test set. \\emph{Fresh}: 3{,}500 "
         "untouched Tiny-GenImage images, clean and with JPEG quality 50, blur (radius 1) and Gaussian noise "
         "($\\sigma=6$, unseen in training). \\emph{Defactify}: 3{,}000 untouched images. LOGO: "
         "leave-one-generator-out, 7 folds. ECE, calls and ms on Fresh. Best in bold. "
         "$^\\ast$CLIP, or DINOv2 under blur.}",
         "\\label{tab:v2}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}l" + "c" * len(COLS) + "@{}}", "\\toprule",
         " & Test & \\multicolumn{2}{c}{Fresh} & \\multicolumn{3}{c}{Fresh, corrupted (AUC)} & & & & \\\\",
         "\\cmidrule(lr){3-4}\\cmidrule(lr){5-7}",
         "Method & AUC & AUC & ECE & JPEG 50 & Blur & Noise & Defactify & LOGO & Calls & ms \\\\", "\\midrule"]
for k, name in ROWS:
    lines.append("\\midrule" if k is None else f"{name} & " + " & ".join(cells[k]) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(ROOT / "results" / "tab_v2.tex").write_text("\n".join(lines) + "\n")

# paired bootstrap, seed 0: ours minus each baseline, AUC difference and 95% interval
boot = r["info"][0]["bootstrap"]
SETS = [("test", "Test"), ("fresh", "Fresh"), ("fresh_jpeg50", "\\quad JPEG 50"), ("fresh_blur", "\\quad Blur"),
        ("fresh_noise", "\\quad Noise"), ("fresh_ood", "Defactify")]
BASE = [("Best single agent", "Best single"), ("Uniform average", "Uniform"),
        ("Context stacking + aug", "Ctx.\\ stacking")]


def fmt(x):
    s = f"{abs(x):.3f}"[1:]
    if s == ".000":
        return "\\phantom{$+$}.000"
    return ("$-$" if x < 0 else "$+$") + s


lines = ["\\begin{table}[t]", "\\centering",
         "\\caption{AUC of the additive gate + aug (ours) minus each baseline, with paired bootstrap "
         "95\\% interval (seed 0); bold if the interval excludes zero.}",
         "\\label{tab:boot}", "\\scriptsize", "\\setlength{\\tabcolsep}{3pt}",
         "\\begin{tabular}{@{}l" + "c" * len(BASE) + "@{}}", "\\toprule",
         "Test set & " + " & ".join(b for _, b in BASE) + " \\\\", "\\midrule"]
for s, sname in SETS:
    row = []
    for b, _ in BASE:
        d, lo, hi = boot[s][f"ours - {b}"]
        cell = f"{fmt(d)} [{fmt(lo).replace('$+$', '')}, {fmt(hi).replace('$+$', '')}]"
        row.append(f"\\textbf{{{cell}}}" if lo > 0 or hi < 0 else cell)
    lines.append(f"{sname} & " + " & ".join(row) + " \\\\")
lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
(ROOT / "results" / "tab_boot.tex").write_text("\n".join(lines) + "\n")

for k in keys:
    print(f"{k:32s}", " ".join(cells[k]))
print("tables written")
