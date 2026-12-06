"""Round 2: additive (log-odds) context gate + corruption-aware controller training.

Motivation (from round 1): the convex gate s = sum_k w_k z_k with sum w = 1 cannot be more
confident than its most confident agent, and the controller never saw corrupted inputs.

Additive gate:  s = b0 + w0.c + sum_k m_k [ a_k(c, u_k) * z_k + beta_k ],
                a_k = softplus(v_k.c + a0_k - g_k * u_k) >= 0   (not normalised)
Missing agents (m_k = 0) contribute nothing; the gate is trained on random agent subsets.

Protocol: everything (L2 strength, planner lambda / tau) is chosen on the 25% meta-selection
part of the controller split. The method and its comparison set were fixed before the
fresh splits were opened; fresh results are produced by one run of this script.
"""
import json

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import experiments as X

K = X.K
SEEDS = X.SEEDS
L2_GRID = [1e-3, 1e-2, 1e-1, 1.0]
OUT = X.OUT


class AdditiveGate(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.v = torch.nn.Parameter(torch.zeros(K, dim))
        self.a0 = torch.nn.Parameter(torch.full((K,), -0.5))      # softplus(-0.5) ~ 0.47
        self.g = torch.nn.Parameter(torch.zeros(K))
        self.beta = torch.nn.Parameter(torch.zeros(K))
        self.w0 = torch.nn.Parameter(torch.zeros(dim))
        self.b0 = torch.nn.Parameter(torch.tensor(0.0))

    def weights(self, zt, c, mask):
        u = X.entropy(torch.sigmoid(zt))
        return F.softplus(c @ self.v.T + self.a0 - self.g * u) * mask

    def forward(self, zt, c, mask):
        m = mask.float()
        return self.b0 + c @ self.w0 + (self.weights(zt, c, mask) * zt).sum(1) + (m * self.beta).sum(1)


def random_masks(n, gen):
    mask = torch.rand(n, K, generator=gen) < 0.6
    mask[torch.arange(n), torch.randint(0, K, (n,), generator=gen)] = True
    mask[: n // 4] = True
    return mask


def fit(gate_cls, zt, c, y, seed, l2, steps=800):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    g = gate_cls(c.shape[1])
    opt = torch.optim.Adam(g.parameters(), 0.03)
    for _ in range(steps):
        idx = torch.randint(0, len(y), (512,), generator=gen)
        loss = F.binary_cross_entropy_with_logits(g(zt[idx], c[idx], random_masks(512, gen)), y[idx])
        loss = loss + l2 * (g.v.pow(2).sum() + (g.w0.pow(2).sum() if hasattr(g, "w0") else 0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    return g.eval()


def sel_loss(g, sets):
    with torch.no_grad():
        return float(np.mean([F.binary_cross_entropy_with_logits(
            g(z, c, torch.ones_like(z, dtype=torch.bool)), y).item() for z, c, y in sets]))


def cat(*sets):
    return tuple(torch.cat(t) for t in zip(*sets))


class Round2:
    """Wraps a fitted round-1 Pipeline (agent heads, calibration, context scaling)."""

    def __init__(self, pipe, meta_aug):
        self.p = pipe
        self.fit_clean, self.sel_clean = pipe.meta_fit, pipe.meta_sel
        self.fit_aug = pipe.prep(X.subset(meta_aug, pipe.fit_ids))
        self.sel_aug = pipe.prep(X.subset(meta_aug, pipe.sel_ids))
        self.fit_both = cat(self.fit_clean, self.fit_aug)
        self.sel_both = cat(self.sel_clean, self.sel_aug)
        zt, c, y = self.fit_both
        self.stack_aug = LogisticRegression(max_iter=3000).fit(zt.numpy(), y.numpy())
        self.ctx_stack = LogisticRegression(C=0.1, max_iter=5000).fit(self.inter(zt, c), y.numpy())

    @staticmethod
    def inter(zt, c):
        return np.concatenate([zt.numpy(), c.numpy(), (zt[:, :, None] * c[:, None, :]).flatten(1).numpy()], 1)

    def fit_gate(self, gate_cls, data, seed):
        best = None
        for l2 in L2_GRID:
            g = fit(gate_cls, *data, seed, l2)
            loss = sel_loss(g, [self.sel_clean, self.sel_aug])
            if best is None or loss < best[0]:
                best = (loss, g, l2)
        return best[1], best[2]

    def fit_all(self, seed, planner=True):
        self.gates = {
            "Additive gate + aug (ours)": self.fit_gate(AdditiveGate, self.fit_both, seed),
            "Additive gate, no aug": self.fit_gate(AdditiveGate, self.fit_clean, seed),
            "Convex gate + aug": self.fit_gate(X.Gate, self.fit_both, seed),
        }
        if not planner:
            return
        gate = self.gates["Additive gate + aug (ours)"][0]
        zt, c, y = self.fit_both
        self.policies = {lam: X.train_planner(gate, zt, c, y, self.p.cost, lam, seed) for lam in X.LAMBDAS}
        zs, cs, ys = self.sel_both
        full = torch.ones_like(zs, dtype=torch.bool)
        with torch.no_grad():
            full_loss = F.binary_cross_entropy_with_logits(gate(zs, cs, full), ys).item()
        cand = []
        for lam, pol in self.policies.items():
            for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
                p, m = X.rollout(gate, zs, cs, self.p.cost, tau, pol)
                cand.append((float((m.float() @ self.p.cost).mean()), F.binary_cross_entropy(p, ys).item(), lam, tau))
        ok = [x for x in cand if x[1] <= full_loss + 0.01]
        best = min(ok) if ok else min(cand, key=lambda x: x[1])
        self.lam, self.tau = best[2], best[3]

    def evaluate(self, d, latency, planner=True):
        zt, c, y = self.p.prep(d)
        yv = y.numpy()
        lat = torch.tensor([latency[a] for a in X.AGENTS], dtype=torch.float32)
        full = torch.ones_like(zt, dtype=torch.bool)
        out, probs = {}, {}

        def add(name, p, mask):
            p = p.numpy() if torch.is_tensor(p) else np.asarray(p)
            r = X.metrics(p, yv)
            r["calls"] = float(mask.float().sum(1).mean())
            r["ms"] = float((mask.float() @ lat).mean()) + latency["ctx"]
            out[name], probs[name] = r, p

        best = max(range(K), key=lambda k: roc_auc_score(yv, zt[:, k].numpy()))
        m1 = torch.zeros_like(full)
        m1[:, best] = True
        add("Best single agent", torch.sigmoid(zt[:, best]), m1)
        add("Uniform average", torch.sigmoid(zt.mean(1)), full)
        add("Logistic stacking", self.p.stack.predict_proba(zt.numpy())[:, 1], full)
        add("Logistic stacking + aug", self.stack_aug.predict_proba(zt.numpy())[:, 1], full)
        add("Context stacking + aug", self.ctx_stack.predict_proba(self.inter(zt, c))[:, 1], full)
        with torch.no_grad():
            for name, (g, _) in self.gates.items():
                add(name, torch.sigmoid(g(zt, c, full)), full)
        curve = []
        if planner:
            gate = self.gates["Additive gate + aug (ours)"][0]
            add("Planner, additive gate (ours)", *X.rollout(gate, zt, c, self.p.cost, self.tau, self.policies[self.lam]))
            for lam, pol in self.policies.items():
                p, m = X.rollout(gate, zt, c, self.p.cost, 0.0, pol)
                curve.append(dict(lam=lam, auc=roc_auc_score(yv, p.numpy()),
                                  ms=float((m.float() @ lat).mean()) + latency["ctx"]))
        out["_best_agent"] = X.AGENTS[best]
        return out, probs, curve


def summarise(runs):
    names = [k for k in runs[0] if not k.startswith("_")]
    s = {m: {k: [float(np.mean([r[m][k] for r in runs])), float(np.std([r[m][k] for r in runs]))]
             for k in runs[0][m]} for m in names}
    s["_best_agent"] = runs[0]["_best_agent"]
    return s


def main():
    latency = json.loads((X.CACHE / "latency.json").read_text())
    ms = np.array([latency[a] for a in X.AGENTS], np.float32)
    cost = torch.tensor(ms / ms.sum())
    train, calib, meta, meta_aug = X.load("train"), X.load("calib"), X.load("meta"), X.load("meta", "aug")
    evals = {"test": X.load("test"), "jpeg50": X.load("test", "jpeg50"), "blur": X.load("test", "blur"),
             "ood": X.load("ood"),
             "fresh": X.load("fresh"), "fresh_jpeg50": X.load("fresh", "jpeg50"),
             "fresh_blur": X.load("fresh", "blur"), "fresh_noise": X.load("fresh", "noise"),
             "fresh_ood": X.load("fresh_ood")}
    res = {"protocol": __doc__}
    r2 = Round2(X.Pipeline(train, calib, meta, cost), meta_aug)
    runs = {k: [] for k in evals}
    info = []
    for seed in SEEDS:
        r2.fit_all(seed)
        rec = dict(seed=seed, lam=r2.lam, tau=r2.tau, l2={k: v[1] for k, v in r2.gates.items()}, curve={})
        for name, d in evals.items():
            out, probs, curve = r2.evaluate(d, latency)
            runs[name].append(out)
            rec["curve"][name] = curve
            if seed == 0:
                y = d["y"]
                ours = probs["Additive gate + aug (ours)"]
                rec.setdefault("bootstrap", {})[name] = {
                    f"ours - {b}": X.paired_bootstrap(y, ours, probs[b]) for b in
                    ["Best single agent", "Uniform average", "Logistic stacking + aug", "Context stacking + aug"]}
                np.savez(OUT / f"v2_probs_{name}.npz", y=y, **{k.replace(" ", "_"): v for k, v in probs.items()})
        info.append(rec)
        print("seed", seed, rec["lam"], rec["tau"], rec["l2"], flush=True)
    res["main"] = {k: summarise(v) for k, v in runs.items()}
    res["info"] = info
    (OUT / "results_v2.json").write_text(json.dumps(res, indent=1))

    # leave-one-generator-out, fusion only (agent heads retrained per fold)
    logo = {}
    present = set(train["gen"][train["y"] == 1].tolist())
    for g, gname in enumerate(X.GENS, start=1):
        if g not in present:
            continue

        def pick(d):
            keep = np.flatnonzero(d["gen"] != g)
            real = keep[d["y"][keep] == 0]
            fake = keep[d["y"][keep] == 1]
            real = np.random.default_rng(g).choice(real, len(fake), replace=False)
            return np.sort(np.concatenate([real, fake]))
        mi = pick(meta)
        pipe = X.Pipeline(X.subset(train, pick(train)), X.subset(calib, pick(calib)), X.subset(meta, mi), cost)
        r2g = Round2(pipe, X.subset(meta_aug, mi))
        te = evals["test"]
        sel = (te["y"] == 0) | (te["gen"] == g)
        fold = []
        for seed in SEEDS:
            r2g.fit_all(seed, planner=False)
            fold.append(r2g.evaluate(X.subset(te, sel), latency, planner=False)[0])
        logo[gname] = summarise(fold)
        print("logo", gname, {m: round(v["auc"][0], 3) for m, v in logo[gname].items() if not m.startswith("_")}, flush=True)
        res["logo"] = logo
        (OUT / "results_v2.json").write_text(json.dumps(res, indent=1))

    for name in evals:
        print("\n==", name, "best agent:", res["main"][name]["_best_agent"])
        for m, v in res["main"][name].items():
            if not m.startswith("_"):
                print(f"{m:32s}" + " ".join(f"{k}={v[k][0]:.3f}" for k in ["auc", "acc", "ece", "acc@80", "calls", "ms"]))
        if "bootstrap" in info[0] and name in info[0]["bootstrap"]:
            print(" bootstrap", {k: [round(x, 4) for x in v] for k, v in info[0]["bootstrap"][name].items()})


if __name__ == "__main__":
    main()
