"""Standard fairness baselines on the ACS go/no-go runs, from a finished src.fedbcd.acs run directory.

  hardt:c    post-processing (Hardt et al. 2016): group-specific thresholds on the theta* scores, chosen on the
             fairness split to maximise accuracy s.t. |EOD| <= c; evaluated on test. Uses the group label AT TEST TIME
             (the other methods do not) -> an upper reference for what a fixed score allows.
  eg:c       reductions (Agarwal et al. 2018): fairlearn ExponentiatedGradient with TruePositiveRateParity(c), base
             learner = the same MLP trained with weighted BCE (Adam); expected metrics of the randomised classifier.
  joint:lam  extra penalty-from-scratch points (same as src.fedbcd.acs.joint), for lam not run there.
Output: appended to <run>/methods.jsonl (same record format), plus <run>/baselines.done
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .acs import DEV, MLP, REG, joint, load_acs, metrics, ROOT


def expected_metrics(p, y, s):
    """Metrics of a randomised classifier predicting 1 with probability p (exact expectations)."""
    p, y, s = (np.asarray(v, dtype=np.float64) for v in (p, y, s))
    gap = lambda a, b: float(p[a].mean() - p[b].mean())
    f, m = s == 1, s == 0
    return {"acc": float(np.mean(p * y + (1 - p) * (1 - y))), "EOD": gap(f & (y == 1), m & (y == 1)),
            "FPD": gap(f & (y == 0), m & (y == 0)), "SPD": gap(f, m)}


# ---------------------------------------------------------------- Hardt et al. (group thresholds)
def hardt(p_fit, y_fit, s_fit, p_te, y_te, s_te, tols, ngrid=400):
    """Hardt et al. post-processing: group-specific thresholds fitted on (p_fit, y_fit, s_fit), evaluated at each tolerance."""
    qs = np.quantile(p_fit, np.linspace(0, 1, ngrid))
    stats = {}
    for g in (0, 1):
        pg, yg = p_fit[s_fit == g], y_fit[s_fit == g]
        pos = pg[yg == 1]; neg = pg[yg == 0]
        tpr = np.array([(pos >= t).mean() for t in qs]); tnr = np.array([(neg < t).mean() for t in qs])
        stats[g] = (tpr, tnr, len(pos), len(neg))
    n = len(y_fit)
    t1, f1, P1, N1 = stats[1]; t0, f0, P0, N0 = stats[0]
    acc = (t1[:, None] * P1 + f1[:, None] * N1 + t0[None, :] * P0 + f0[None, :] * N0) / n     # (thr for s=1, thr for s=0)
    eod = t1[:, None] - t0[None, :]
    out = []
    for c in tols:
        A = np.where(np.abs(eod) <= c, acc, -1)
        i, j = np.unravel_index(np.argmax(A), A.shape)
        yh = np.where(s_te == 1, p_te >= qs[i], p_te >= qs[j]).astype(float)
        out.append((c, expected_metrics(yh, y_te, s_te)))
    return out


# ---------------------------------------------------------------- Agarwal et al. (exponentiated gradient)
class TorchMLP:
    """sklearn-style base learner for fairlearn: our MLP, weighted BCE, Adam with cosine decay."""
    def __init__(self, d, hidden, epochs=10, bs=4096, lr=3e-3, wd=1e-3, seed=0):
        self.d, self.hidden, self.epochs, self.bs, self.lr, self.wd, self.seed = d, hidden, epochs, bs, lr, wd, seed

    def get_params(self, deep=True):
        """scikit-learn estimator API (needed by fairlearn's reductions)."""
        return dict(d=self.d, hidden=self.hidden, epochs=self.epochs, bs=self.bs, lr=self.lr, wd=self.wd, seed=self.seed)

    def set_params(self, **kw):
        """scikit-learn estimator API (needed by fairlearn's reductions)."""
        for k, v in kw.items(): setattr(self, k, v)
        return self

    def fit(self, X, y, sample_weight=None):
        """Train the MLP on (X, y) with optional sample weights."""
        self.net = MLP(self.d, self.hidden)
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=DEV)
        y = torch.as_tensor(np.asarray(y), dtype=torch.float32, device=DEV)
        w = torch.ones_like(y) if sample_weight is None else torch.as_tensor(np.asarray(sample_weight), dtype=torch.float32, device=DEV)
        w = w * len(w) / w.sum()
        th = self.net.init(self.seed).requires_grad_(True)
        opt = torch.optim.Adam([th], lr=self.lr, weight_decay=self.wd)
        n = len(y); steps = self.epochs * max(1, n // self.bs); k = 0
        gen = torch.Generator(device=DEV).manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(n, device=DEV, generator=gen)
            for i in range(max(1, n // self.bs)):
                b = perm[i * self.bs:(i + 1) * self.bs]
                for gq in opt.param_groups: gq["lr"] = self.lr * 0.5 * (1 + math.cos(math.pi * k / steps))
                loss = (w[b] * F.binary_cross_entropy_with_logits(self.net.logits(th, X[b]), y[b], reduction="none")).mean()
                opt.zero_grad(); loss.backward(); opt.step(); k += 1
        self.th = th.detach()
        self.classes_ = np.array([0, 1])
        return self

    @torch.no_grad()
    def predict_proba(self, X):
        """Class probabilities, scikit-learn layout (n, 2)."""
        X = torch.as_tensor(np.asarray(X), dtype=torch.float32, device=DEV)
        p = torch.sigmoid(self.net.logits(self.th, X)).cpu().numpy()
        return np.stack([1 - p, p], 1)

    def predict(self, X):
        """Hard predictions at threshold 0.5."""
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="results/acs/<run>")
    ap.add_argument("--hardt", default="0.0025,0.005,0.01,0.02,0.03,0.05,0.08")
    ap.add_argument("--eg", default="0.005,0.01,0.02,0.04,0.08")
    ap.add_argument("--eg-iters", type=int, default=30)
    ap.add_argument("--eg-epochs", type=int, default=10)
    ap.add_argument("--joint", default="")
    o = ap.parse_args()
    rd = ROOT / "results" / "acs" / o.run
    a = json.loads((rd / "args.json").read_text())
    REG["wd"] = a["wd"]
    D = load_acs(states=a["states"].split(","), seed=a["seed"], attr=a["attr"], task=a.get("task", "income"))
    h = tuple(int(x) for x in a["hidden"].split(","))
    net = MLP(D["tr"][0].shape[1], h)
    th = torch.load(rd / "theta_star.pt", weights_only=True).to(DEV)
    log = rd / "methods.jsonl"
    npy = lambda t: t.cpu().numpy()
    t0 = time.time()

    def write(v, sel, test, extra=None):
        """Append one evaluated variant to the run log."""
        with open(log, "a") as f:
            f.write(json.dumps({"variant": v, "step": 0, "sel": sel, "test": test, **(extra or {})}) + "\n")

    # Hardt: fit thresholds on the fairness split, evaluate on sel and test
    with torch.no_grad():
        P = {k: npy(torch.sigmoid(net.logits(th, D[k][0]))) for k in ("fd", "sel", "te")}
    Y = {k: npy(D[k][1]) for k in D}; S = {k: npy(D[k][2]) for k in D}
    tols = [float(c) for c in o.hardt.split(",") if c]
    for (c, mte), (_, msel) in zip(hardt(P["fd"], Y["fd"], S["fd"], P["te"], Y["te"], S["te"], tols),
                                   hardt(P["fd"], Y["fd"], S["fd"], P["sel"], Y["sel"], S["sel"], tols)):
        write(f"hardt:{c:g}", msel, mte)
        print(f"[{o.run}] hardt:{c:g} test acc {mte['acc']:.4f} EOD {mte['EOD']:+.3f}", flush=True)

    # Agarwal et al.: exponentiated gradient on the training split (+ fairness split, which the others also use)
    from fairlearn.reductions import ExponentiatedGradient, TruePositiveRateParity
    Xtr = np.concatenate([npy(D["tr"][0]), npy(D["fd"][0])]); ytr = np.concatenate([Y["tr"], Y["fd"]])
    str_ = np.concatenate([S["tr"], S["fd"]])
    for c in [float(x) for x in o.eg.split(",") if x]:
        t1 = time.time()
        est = TorchMLP(D["tr"][0].shape[1], h, epochs=o.eg_epochs, wd=a["wd"], seed=a["seed"])
        eg = ExponentiatedGradient(est, constraints=TruePositiveRateParity(difference_bound=c), max_iter=o.eg_iters)
        eg.fit(Xtr, ytr, sensitive_features=str_)
        res = {}
        for k in ("sel", "te"):
            p = eg._pmf_predict(npy(D[k][0]))[:, 1]
            res[k] = expected_metrics(p, Y[k], S[k])
        write(f"eg:{c:g}", res["sel"], res["te"], {"n_predictors": int(len(eg.predictors_)), "minutes": (time.time() - t1) / 60})
        print(f"[{o.run}] eg:{c:g} test acc {res['te']['acc']:.4f} EOD {res['te']['EOD']:+.3f} "
              f"({len(eg.predictors_)} predictors, {(time.time()-t1)/60:.1f} min)", flush=True)

    # extra penalty-from-scratch points
    for lam in [float(x) for x in o.joint.split(",") if x]:
        thj = joint(net, D, a["seed"], a["epochs"], a["lr"], lam, wd=a["wd"], lbfgs_iters=a.get("lbfgs", 300))
        write(f"joint:{lam:g}", metrics(net, thj, D["sel"]), metrics(net, thj, D["te"]))
        print(f"[{o.run}] joint:{lam:g} done", flush=True)
    (rd / "baselines.done").write_text(json.dumps(vars(o)))
    print(f"[{o.run}] baselines done ({(time.time()-t0)/60:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
