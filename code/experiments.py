"""Step 3: train agent heads, calibration, gate and planner; run all evaluations.

Split roles (disjoint images):
  train  -> agent heads            calib -> temperatures T_k(c)
  meta   -> 75% gate/planner/stacker training, 25% threshold selection
  test   -> in-domain evaluation   ood   -> Defactify, never used for any fitting
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# data folder: set VERIAGENT_DATA, or use ./data at the repository root
CACHE = Path(os.environ.get("VERIAGENT_DATA", Path(__file__).resolve().parent.parent / "data")) / "cache"
OUT = Path(__file__).resolve().parent.parent / "results"
AGENTS = ["clip", "dino", "freq", "sem"]
LABEL = {"clip": "A1 CLIP", "dino": "A2 DINOv2", "freq": "A3 Frequency", "sem": "A4 Semantic"}
K = len(AGENTS)
GENS = ["ADM", "BigGAN", "GLIDE", "Midjourney", "SD14", "SD15", "VQDM", "Wukong"]
LAMBDAS = [0.0, 0.02, 0.05, 0.1, 0.2, 0.4]
SEEDS = [0, 1, 2]
torch.set_num_threads(4)


def load(split, variant="clean"):
    meta = np.load(CACHE / f"{split}_meta.npz")
    d = {a: np.load(CACHE / f"feat_{a}_{split}_{variant}.npy") for a in AGENTS + ["ctx"]}
    d["y"], d["gen"] = meta["y"].astype(np.float32), meta["gen"]
    return d


def subset(d, mask):
    return {k: v[mask] for k, v in d.items()}


# ---------------------------------------------------------------- agent heads
def fit_heads(train):
    heads = {}
    for a in AGENTS:
        if a == "freq":
            m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                               l2_regularization=1.0, random_state=0)
        else:
            C = {"clip": 10.0, "dino": 0.01, "sem": 1.0}[a]
            m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))
        heads[a] = m.fit(train[a], train["y"])
    return heads


def logits(heads, d):
    return torch.tensor(np.stack([heads[a].decision_function(d[a]) for a in AGENTS], 1),
                        dtype=torch.float32)


# ---------------------------------------------------------------- calibration and gate
class Calibrator(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.m = torch.nn.Parameter(torch.zeros(K, dim))
        self.b = torch.nn.Parameter(torch.full((K,), 0.5413))      # softplus -> 1

    def forward(self, z, c):
        return z / (F.softplus(c @ self.m.T + self.b) + 0.05)


class Gate(torch.nn.Module):
    """w = softmax over invoked agents of (v_k.c - gamma u_k);  s = b0 + sum w z."""
    def __init__(self, dim):
        super().__init__()
        self.v = torch.nn.Parameter(torch.zeros(K, dim))
        self.bias = torch.nn.Parameter(torch.zeros(K))
        self.gamma = torch.nn.Parameter(torch.tensor(1.0))
        self.b0 = torch.nn.Parameter(torch.tensor(0.0))

    def weights(self, zt, c, mask):
        score = c @ self.v.T + self.bias - self.gamma * entropy(torch.sigmoid(zt))
        score = score.masked_fill(~mask, -1e9)
        return torch.softmax(score, 1) * mask

    def forward(self, zt, c, mask):
        s = self.b0 + (self.weights(zt, c, mask) * zt).sum(1)
        return torch.where(mask.any(1), s, torch.zeros_like(s))


def entropy(p):
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log()) / np.log(2)


def fit_calibrator(z, c, y, enabled=True):
    cal = Calibrator(c.shape[1])
    if not enabled:
        return lambda z_, c_: z_
    opt = torch.optim.Adam(cal.parameters(), 0.03)
    for _ in range(400):
        loss = F.binary_cross_entropy_with_logits(cal(z, c), y[:, None].expand_as(z))
        loss = loss + 1e-3 * cal.m.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    cal.eval()

    def apply(z_, c_):
        with torch.no_grad():
            return cal(z_, c_)
    return apply


def fit_gate(zt, c, y, seed):
    torch.manual_seed(seed)
    g = Gate(c.shape[1])
    opt = torch.optim.Adam(g.parameters(), 0.03)
    n = len(y)
    for _ in range(600):
        idx = torch.randint(0, n, (512,))
        mask = torch.rand(512, K) < 0.6
        mask[torch.arange(512), torch.randint(0, K, (512,))] = True
        mask[:128] = True
        loss = F.binary_cross_entropy_with_logits(g(zt[idx], c[idx], mask), y[idx])
        loss = loss + 1e-3 * g.v.pow(2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return g.eval()


# ---------------------------------------------------------------- planner
class Policy(torch.nn.Module):
    def __init__(self, dim):
        super().__init__()
        n = dim + K + 3
        self.net = torch.nn.Sequential(torch.nn.Linear(n, 64), torch.nn.Tanh(),
                                       torch.nn.Linear(64, 64), torch.nn.Tanh(),
                                       torch.nn.Linear(64, K + 1))
        self.value = torch.nn.Sequential(torch.nn.Linear(dim, 32), torch.nn.Tanh(),
                                         torch.nn.Linear(32, 1))

    def forward(self, state, mask):
        out = self.net(state)
        legal = torch.cat([~mask, mask.any(1, keepdim=True)], 1)   # stop needs >=1 call
        return out.masked_fill(~legal, -1e9)


def make_state(gate, zt, c, mask, cost):
    p = torch.sigmoid(gate(zt, c, mask))
    return torch.cat([c, mask.float(), p[:, None], entropy(p)[:, None],
                      (mask.float() @ cost)[:, None]], 1), p


def train_planner(gate, zt, c, y, cost, lam, seed):
    torch.manual_seed(100 + seed)
    pol = Policy(c.shape[1])
    n = len(y)
    # (1) imitation of the greedy oracle over every non-complete agent subset
    states, masks, targets = [], [], []
    with torch.no_grad():
        for bits in range(2 ** K):
            mask = torch.tensor([bool(bits >> k & 1) for k in range(K)]).repeat(n, 1)
            state, _ = make_state(gate, zt, c, mask, cost)
            base = F.binary_cross_entropy_with_logits(gate(zt, c, mask), y, reduction="none")
            ratio = torch.full((n, K), -1e9)
            for k in range(K):
                if bits >> k & 1:
                    continue
                m2 = mask.clone()
                m2[:, k] = True
                gain = base - F.binary_cross_entropy_with_logits(gate(zt, c, m2), y, reduction="none")
                useful = (gain - lam * cost[k] > 0) | (bits == 0)
                ratio[:, k] = torch.where(useful, gain / cost[k], torch.tensor(-1e9))
            best, arg = ratio.max(1)
            if bits == 0:
                target = arg
            else:
                target = torch.where(best > -1e8, arg, torch.tensor(K))
            states.append(state)
            masks.append(mask)
            targets.append(target)
    S, M, T = torch.cat(states), torch.cat(masks), torch.cat(targets)
    opt = torch.optim.Adam(pol.net.parameters(), 3e-3)
    for _ in range(700):
        idx = torch.randint(0, len(T), (512,))
        loss = F.cross_entropy(pol(S[idx], M[idx]), T[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    # (2) REINFORCE with learned baseline b(s0) = b(c)
    opt = torch.optim.Adam(pol.parameters(), 5e-4)
    for _ in range(500):
        idx = torch.randint(0, n, (512,))
        zb, cb, yb = zt[idx], c[idx], y[idx]
        mask = torch.zeros(512, K, dtype=torch.bool)
        alive = torch.ones(512, dtype=torch.bool)
        logp, ent = torch.zeros(512), torch.zeros(512)
        for _step in range(K + 1):
            state, _ = make_state(gate, zb, cb, mask, cost)
            dist = torch.distributions.Categorical(logits=pol(state.detach(), mask))
            a = dist.sample()
            logp = logp + dist.log_prob(a) * alive
            ent = ent + dist.entropy() * alive
            call = alive & (a < K)
            mask = mask.clone()
            mask[call, a[call]] = True
            alive = call & ~mask.all(1)
            if not alive.any():
                break
        with torch.no_grad():
            R = -F.binary_cross_entropy_with_logits(gate(zb, cb, mask), yb, reduction="none") \
                - lam * (mask.float() @ cost)
        b = pol.value(cb).squeeze(1)
        adv = R - b.detach()
        loss = -(adv * logp).mean() + F.mse_loss(b, R) - 0.005 * ent.mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(pol.parameters(), 1.0)
        opt.step()
    return pol.eval()


@torch.no_grad()
def rollout(gate, zt, c, cost, tau, policy=None, order=None, seed=0):
    """Sequential inference. policy=None -> fixed `order` (or random) with entropy stop."""
    n = len(zt)
    mask = torch.zeros(n, K, dtype=torch.bool)
    alive = torch.ones(n, dtype=torch.bool)
    if policy is None:
        if order is None:
            perm = torch.rand(n, K, generator=torch.Generator().manual_seed(seed)).argsort(1)
        else:
            perm = torch.tensor(order).repeat(n, 1)
    for step in range(K):
        if policy is None:
            a = perm[:, step]
        else:
            state, _ = make_state(gate, zt, c, mask, cost)
            a = policy(state, mask).argmax(1)
        call = alive & (a < K)
        mask[call, a[call]] = True
        p = torch.sigmoid(gate(zt, c, mask))
        alive = call & (entropy(p) > tau)
    return torch.sigmoid(gate(zt, c, mask)), mask


# ---------------------------------------------------------------- verifier
@torch.no_grad()
def verify(gate, zt, zt_zoom, c, mask, tau_c, u_max=0.9):
    """Re-examine on a zoomed view when confident invoked agents disagree."""
    conf = mask & (entropy(torch.sigmoid(zt)) < u_max)
    hi = zt.masked_fill(~conf, -1e9).max(1).values
    lo = zt.masked_fill(~conf, 1e9).min(1).values
    trigger = (conf.sum(1) >= 2) & ((hi - lo) > tau_c)
    redo = conf & trigger[:, None]
    new = torch.where(redo, 0.5 * (zt + zt_zoom), zt)
    return torch.sigmoid(gate(new, c, mask)), trigger, redo


# ---------------------------------------------------------------- metrics
def ece(p, y, bins=15):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def metrics(p, y):
    p, y = np.asarray(p, float), np.asarray(y, float)
    fpr, tpr, _ = roc_curve(y, p)
    i = np.argmin(np.abs(fpr - (1 - tpr)))
    pred = p >= 0.5
    order = np.argsort(-np.abs(p - 0.5))
    correct = (pred == y)[order]
    res = dict(auc=roc_auc_score(y, p), acc=float((pred == y).mean()), f1=f1_score(y, pred),
               eer=float((fpr[i] + 1 - tpr[i]) / 2), ece=ece(p, y), brier=float(np.mean((p - y) ** 2)))
    for cov in (0.9, 0.8, 0.7):
        res[f"acc@{int(cov * 100)}"] = float(correct[:int(cov * len(y))].mean())
    return res


# ---------------------------------------------------------------- one full pipeline
class Pipeline:
    def __init__(self, train, calib, meta, cost, calibrate=True):
        self.heads = fit_heads(train)
        self.mu = train["ctx"].mean(0)
        self.sd = train["ctx"].std(0) + 1e-6
        self.cost = cost
        self.cal = fit_calibrator(logits(self.heads, calib), self.ctx(calib),
                                  torch.tensor(calib["y"]), calibrate)
        n = len(meta["y"])
        perm = np.random.default_rng(1).permutation(n)
        self.fit_ids, self.sel_ids = perm[:int(.75 * n)], perm[int(.75 * n):]
        self.meta_fit = self.prep(subset(meta, self.fit_ids))
        self.meta_sel = self.prep(subset(meta, self.sel_ids))
        zt, c, y = self.meta_fit
        self.stack = LogisticRegression(C=1.0, max_iter=2000).fit(zt.numpy(), y.numpy())

    def ctx(self, d):
        return torch.tensor((d["ctx"] - self.mu) / self.sd, dtype=torch.float32).clamp(-5, 5)

    def prep(self, d):
        c = self.ctx(d)
        return self.cal(logits(self.heads, d), c), c, torch.tensor(d["y"])

    def train_controller(self, seed):
        zt, c, y = self.meta_fit
        self.gate = fit_gate(zt, c, y, seed)
        self.policies = {lam: train_planner(self.gate, zt, c, y, self.cost, lam, seed)
                         for lam in LAMBDAS}
        # operating point chosen on meta-selection data only
        zs, cs, ys = self.meta_sel
        full = torch.ones_like(zs, dtype=torch.bool)
        full_loss = F.binary_cross_entropy_with_logits(self.gate(zs, cs, full), ys).item()
        cand = []
        for lam, pol in self.policies.items():
            for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5):
                p, m = rollout(self.gate, zs, cs, self.cost, tau, pol)
                loss = F.binary_cross_entropy(p, ys).item()
                cand.append((float((m.float() @ self.cost).mean()), loss, lam, tau))
        ok = [x for x in cand if x[1] <= full_loss + 0.01]
        best = min(ok) if ok else min(cand, key=lambda x: x[1])
        self.lam, self.tau = best[2], best[3]
        # verifier threshold, also chosen on meta-selection data
        self._zoom_sel = None

    def choose_tau_c(self, meta_zoom):
        zs, cs, ys = self.meta_sel
        zz = self.prep(subset(meta_zoom, self.sel_ids))[0]
        full = torch.ones_like(zs, dtype=torch.bool)
        losses = {t: F.binary_cross_entropy(verify(self.gate, zs, zz, cs, full, t)[0], ys).item()
                  for t in (0.5, 1, 2, 3, 4, 6, 8, 1e9)}
        self.tau_c = min(losses, key=losses.get)


def evaluate(pipe, data, zoom, seed, latency):
    zt, c, y = pipe.prep(data)
    yv = y.numpy()
    n = len(yv)
    lat = torch.tensor([latency[a] for a in AGENTS], dtype=torch.float32)
    full = torch.ones(n, K, dtype=torch.bool)
    out, probs = {}, {}

    def add(name, p, mask, extra=None):
        p = p.numpy() if torch.is_tensor(p) else p
        r = metrics(p, yv)
        r["calls"] = float(mask.float().sum(1).mean())
        ms = mask.float() @ lat
        if extra is not None:
            ms = ms + extra.float() @ lat
        r["ms"] = float(ms.mean()) + latency["ctx"]
        out[name], probs[name] = r, p

    for k, a in enumerate(AGENTS):
        m = torch.zeros_like(full)
        m[:, k] = True
        add(LABEL[a], torch.sigmoid(zt[:, k]), m)
    add("Uniform average", torch.sigmoid(zt.mean(1)), full)
    add("Logistic stacking", pipe.stack.predict_proba(zt.numpy())[:, 1], full)
    with torch.no_grad():
        add("Gated fusion (all)", torch.sigmoid(pipe.gate(zt, c, full)), full)
    cheap = torch.argsort(pipe.cost).tolist()
    add("Fixed order + stop", *rollout(pipe.gate, zt, c, pipe.cost, pipe.tau, order=cheap))
    add("Random order + stop", *rollout(pipe.gate, zt, c, pipe.cost, pipe.tau, seed=seed))
    p, m = rollout(pipe.gate, zt, c, pipe.cost, pipe.tau, pipe.policies[pipe.lam])
    add("Planner (ours)", p, m)
    triggers = {}
    if zoom is not None:
        zz = pipe.prep(zoom)[0]
        for base, mm in [("Planner + verifier", m), ("Gated + verifier", full)]:
            pv, trig, redo = verify(pipe.gate, zt, zz, c, mm, pipe.tau_c)
            add(base, pv, mm, redo)
            triggers[base] = float(trig.float().mean())
    curve = []
    for lam, pol in pipe.policies.items():
        p, m = rollout(pipe.gate, zt, c, pipe.cost, 0.0, pol)
        curve.append(dict(lam=lam, auc=roc_auc_score(yv, p.numpy()),
                          ms=float((m.float() @ lat).mean()) + latency["ctx"],
                          calls=float(m.float().sum(1).mean())))
    usage = rollout(pipe.gate, zt, c, pipe.cost, pipe.tau, pipe.policies[pipe.lam])[1]
    return out, probs, curve, usage.float().mean(0).tolist(), triggers


def paired_bootstrap(y, a, b, n=2000):
    rng = np.random.default_rng(0)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return [float(np.mean(d)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]


def summarise(runs):
    return {m: {k: [float(np.mean([r[m][k] for r in runs])), float(np.std([r[m][k] for r in runs]))]
                for k in runs[0][m]} for m in runs[0]}


def main():
    OUT.mkdir(exist_ok=True)
    latency = json.loads((CACHE / "latency.json").read_text())
    ms = np.array([latency[a] for a in AGENTS], np.float32)
    cost = torch.tensor(ms / ms.sum())
    train, calib, meta = load("train"), load("calib"), load("meta")
    meta_zoom = load("meta", "zoom")
    evals = {"test": (load("test"), load("test", "zoom")),
             "ood": (load("ood"), load("ood", "zoom")),
             "jpeg50": (load("test", "jpeg50"), None),
             "blur": (load("test", "blur"), None)}
    results = {"latency": latency, "cost": cost.tolist()}

    for tag, calibrate in [("main", True), ("nocal", False)]:
        pipe = Pipeline(train, calib, meta, cost, calibrate)
        runs = {k: [] for k in evals}
        info = []
        for seed in SEEDS:
            pipe.train_controller(seed)
            pipe.choose_tau_c(meta_zoom)
            rec = dict(seed=seed, lam=pipe.lam, tau_h=pipe.tau, tau_c=pipe.tau_c)
            for name, (d, z) in evals.items():
                out, probs, curve, usage, trig = evaluate(pipe, d, z, seed, latency)
                runs[name].append(out)
                rec[name] = dict(curve=curve, usage=usage, trigger=trig)
                if seed == 0 and tag == "main":
                    np.savez(OUT / f"probs_{name}.npz", y=d["y"], gen=d["gen"], **probs)
                    best = max([LABEL[a] for a in AGENTS], key=lambda m: out[m]["auc"])
                    y = d["y"]
                    rec[name]["bootstrap"] = {
                        f"gated - {best}": paired_bootstrap(y, probs["Gated fusion (all)"], probs[best]),
                        "gated - uniform": paired_bootstrap(y, probs["Gated fusion (all)"], probs["Uniform average"]),
                        "gated - stacking": paired_bootstrap(y, probs["Gated fusion (all)"], probs["Logistic stacking"]),
                        "planner - gated": paired_bootstrap(y, probs["Planner (ours)"], probs["Gated fusion (all)"])}
            info.append(rec)
            print(tag, "seed", seed, rec["lam"], rec["tau_h"], rec["tau_c"], flush=True)
        results[tag] = {k: summarise(v) for k, v in runs.items()}
        results[tag + "_info"] = info
        (OUT / "results.json").write_text(json.dumps(results, indent=1))

    # leave-one-generator-out
    logo = {}
    present = set(train["gen"][train["y"] == 1].tolist())
    for g, gname in enumerate(GENS, start=1):
        if g not in present:
            continue
        keep = lambda d: subset(d, d["gen"] != g)
        # drop the same number of real images so the classes stay balanced
        def balanced(d):
            d = keep(d)
            real, fake = np.flatnonzero(d["y"] == 0), np.flatnonzero(d["y"] == 1)
            real = np.random.default_rng(g).choice(real, len(fake), replace=False)
            return subset(d, np.sort(np.concatenate([real, fake])))
        pipe = Pipeline(balanced(train), balanced(calib), balanced(meta), cost)
        te = evals["test"][0]
        sel = (te["y"] == 0) | (te["gen"] == g)
        runs = []
        for seed in SEEDS:
            pipe.train_controller(seed)
            runs.append(evaluate(pipe, subset(te, sel), None, seed, latency)[0])
        logo[gname] = summarise(runs)
        print("logo", gname, {m: round(v["auc"][0], 3) for m, v in logo[gname].items()}, flush=True)
        results["logo"] = logo
        (OUT / "results.json").write_text(json.dumps(results, indent=1))
    for name in evals:
        print("\n==", name)
        for m, v in results["main"][name].items():
            print(f"{m:22s}" + " ".join(f"{k}={v[k][0]:.3f}" for k in
                  ["auc", "acc", "eer", "ece", "acc@80", "calls", "ms"]))
    print(json.dumps(results["main_info"][0], indent=1)[:6000])


if __name__ == "__main__":
    main()
