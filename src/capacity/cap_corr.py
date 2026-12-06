"""Review 2, W1: does the fairness capacity at theta* predict the gap that Fed-BCD actually removes in FL?

For every frozen-encoder federated setting and seed, at the FedAvg model theta* (results/fed_acs/<tag>_s<seed>/theta_fedavg.pt):
  L*   guard loss = mean training BCE + wd/2 |theta|^2 (exactly the loss Fed-BCD constrains, Algorithm 2)
  U*   pooled soft EOD on the union of the fairness splits (exactly the U of Algorithm 2), g = grad U
  q    g^T (G + wd I)^{-1} g, G the Gauss-Newton matrix of the mean training BCE (the Hessian of the wd term is wd I),
       solved by conjugate gradients with Gauss-Newton-vector products (g^T x_k is a monotone lower bound on q)
  predicted removable fraction at slack e:  min(1, sqrt(2 e L* q) / |U*|)            (Theorem 1)
  achieved fraction at slack e:             (|U*| - min |U_cert|) / |U*| over the certified checkpoints of fedbcd:e (switching rule)
Writes results/fed_acs/cap_corr.json and prints Spearman / Pearson correlations (all points, and per slack).
Usage: python -m src.capacity.cap_corr [--only income]
"""
import argparse
import json
import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr

from ..fedbcd.acs import MLP, REG
from ..fedbcd.fed_acs import load_fed
from ..report.fed_report import RES, load_seed

SETS = {"income": dict(task="income"), "pubcov": dict(task="pubcov"), "adult_a0.5": dict(task="adult", alpha=0.5),
        "adult_a5": dict(task="adult", alpha=5.0), "celeba_attr": dict(task="celeba", K=100, target="Attractive"),
        "bios_surgeon": dict(task="bios", K=50, target="surgeon")}
EPS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3)
o = argparse.Namespace(wd=1e-3)   # replaced by the command-line arguments when run as a script (src/capacity/conv_start.py imports capacity)


def capacity(net, th, union, chunk=100_000):
    """Gradient, curvature (by CG on the GGN) and predicted capacity of the gap at a trained model."""
    X, y, _ = union["tr"]; N = len(y)
    Xf, yf, sf = union["fd"]; pos1, pos0 = (yf == 1) & (sf == 1), (yf == 1) & (sf == 0)
    t = th.clone().requires_grad_(True)
    pf = torch.sigmoid(net.logits(t, Xf)); U = pf[pos1].mean() - pf[pos0].mean()
    g = torch.autograd.grad(U, t)[0].detach().double()
    with torch.no_grad():
        L = sum(float(F.binary_cross_entropy_with_logits(net.logits(th, X[i:i + chunk]), y[i:i + chunk].float(), reduction="sum"))
                for i in range(0, N, chunk)) / N + 0.5 * o.wd * float(th @ th)
    t2 = th.clone().requires_grad_(True)
    gl = sum(torch.autograd.grad(F.binary_cross_entropy_with_logits(net.logits(t2, X[i:i + chunk]), y[i:i + chunk].float(), reduction="sum"), t2)[0]
             for i in range(0, N, chunk)) / N + o.wd * th
    h = []
    with torch.no_grad():
        for i in range(0, N, chunk):
            p = torch.sigmoid(net.logits(th, X[i:i + chunk])); h.append(p * (1 - p))

    def Av(v):   # (G + wd I) v, G = (1/N) J^T diag(p(1-p)) J
        v32 = v.float(); acc = torch.zeros_like(th)
        for k, i in enumerate(range(0, N, chunk)):
            f = lambda w: net.logits(w, X[i:i + chunk])
            _, jv = torch.func.jvp(f, (th,), (v32,))
            _, vjp = torch.func.vjp(f, th)
            acc += vjp(h[k] * jv)[0]
        return acc.double() / N + o.wd * v

    def cg(b):
        x = torch.zeros_like(b); r = b.clone(); pdir = r.clone(); rs = float(r @ r)
        for it in range(3000):
            Ap = Av(pdir); al = rs / float(pdir @ Ap)
            x += al * pdir; r -= al * Ap; rs_new = float(r @ r)
            if math.sqrt(rs_new) < 1e-7 * math.sqrt(float(b @ b)): break
            pdir = r + (rs_new / rs) * pdir; rs = rs_new
        return x, it + 1
    x, its = cg(g); xl, _ = cg(gl.double())
    # non-stationary local model L* + gl.d + d'Hd/2: the basin is the ellipsoid centred at -H^{-1} gl with slack eps + gl'H^{-1}gl/2
    return {"U_star": float(U), "L_star": L, "q": float(g @ x), "cg_iters": its, "grad_norm": float(gl.norm()), "g_norm": float(g.norm()),
            "a": float(gl.double() @ xl), "b": float(g @ xl)}


def main():
    global o
    ap = argparse.ArgumentParser(); ap.add_argument("--only", default=None); ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--achieved-only", action="store_true", help="recompute only the achieved fractions from the logs (q cached)")
    o = ap.parse_args(); REG["wd"] = o.wd
    out_f = RES / "cap_corr.json"
    out = json.load(open(out_f)) if out_f.exists() else {}
    for p, kw in SETS.items():
        if o.only and p != o.only: continue
        task = kw["task"]; ex = {k: v for k, v in kw.items() if k != "task"}
        for s in (0, 1, 2):
            key = f"{p}_s{s}"
            if key in out and "a" in out[key] and not o.achieved_only: continue
            if key in out and o.achieved_only:
                c = {k: v for k, v in out[key].items() if k not in ("pred", "pred_raw", "ach", "pred_ns", "pred_ns_raw")}
            else:
                states, clients, union = load_fed(task, s, **ex)
                net = MLP(union["tr"][0].shape[1], (32, 32))
                th = torch.load(RES / key / "theta_fedavg.pt", weights_only=True).to(union["tr"][0].device)
                c = capacity(net, th, union)
            R = load_seed(p, s); ach = {}
            f_ = RES / f"{key}_smalleps" / "log.jsonl"   # eps .001 / .003 runs (scripts/run_smalleps.sh)
            if f_.exists():
                for l in open(f_):
                    r = json.loads(l)
                    if r["method"].startswith("fedbcd:"): R[r["method"]].append(r)
            for e in EPS:
                m = f"fedbcd:{e:g}"
                if not R.get(m): continue
                cert = [r for r in R.get(m, []) if r.get("L_cert", r["L"]) <= (1 + e) * r["L_star"]]
                best = min([abs(r["U_cert"]) for r in cert if "U_cert" in r] or [abs(c["U_star"])])
                ach[str(e)] = max(0.0, (abs(c["U_star"]) - best) / abs(c["U_star"]))
                c[f"L_star_log_{e:g}"] = R[m][0]["L_star"] if R.get(m) else None
            c["pred"] = {str(e): min(1.0, math.sqrt(2 * e * c["L_star"] * c["q"]) / abs(c["U_star"])) for e in EPS if str(e) in ach}
            c["pred_raw"] = {str(e): math.sqrt(2 * e * c["L_star"] * c["q"]) / abs(c["U_star"]) for e in EPS if str(e) in ach}
            sg = math.copysign(1.0, c["U_star"])   # reduce |U|: largest -sg * g.d over the shifted ellipsoid
            c["pred_ns_raw"] = {str(e): (math.sqrt(2 * (e * c["L_star"] + c["a"] / 2) * c["q"]) + sg * c["b"]) / abs(c["U_star"]) for e in EPS if str(e) in ach}
            c["pred_ns"] = {e: min(1.0, max(0.0, v)) for e, v in c["pred_ns_raw"].items()}
            c["ach"] = ach
            out[key] = c; json.dump(out, open(out_f, "w"), indent=1)
            print(key, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in c.items() if k not in ("pred", "pred_raw", "ach", "pred_ns", "pred_ns_raw")},
                  "pred_ns", {k: round(v, 3) for k, v in c["pred_ns_raw"].items()},
                  "pred", {k: round(v, 3) for k, v in c["pred_raw"].items()}, "ach", {k: round(v, 3) for k, v in ach.items()}, flush=True)

    pts = [(k, e, v["pred"][e], v["pred_raw"][e], v["ach"][e], v.get("pred_ns", {}).get(e)) for k, v in out.items() for e in v["pred"]]
    if len(pts) > 5:
        P, Pr, A = np.array([x[2] for x in pts]), np.array([x[3] for x in pts]), np.array([x[4] for x in pts])
        print(f"all {len(pts)} points: Spearman(pred, ach) {spearmanr(P, A)[0]:+.3f}  Pearson {pearsonr(P, A)[0]:+.3f}  "
              f"Spearman(raw pred, ach) {spearmanr(Pr, A)[0]:+.3f}")
        ns = [(x[5], x[4], x[2]) for x in pts if x[5] is not None]
        if ns:
            N_, A_, P_ = map(np.array, zip(*ns))
            print(f"non-stationary model, {len(ns)} points: Spearman {spearmanr(N_, A_)[0]:+.3f}  Pearson {pearsonr(N_, A_)[0]:+.3f}  "
                  f"mean |pred-ach| {np.mean(np.abs(N_ - A_)):.3f} (stationary {np.mean(np.abs(P_ - A_)):.3f})")
        for e in map(str, EPS):
            sub = [(x[2], x[4]) for x in pts if x[1] == e]
            if len(sub) > 4: print(f"  eps {e}: n={len(sub)} Spearman {spearmanr(*zip(*sub))[0]:+.3f}  mean pred {np.mean([a for a, _ in sub]):.3f} mean ach {np.mean([b for _, b in sub]):.3f}")


if __name__ == "__main__":
    main()
