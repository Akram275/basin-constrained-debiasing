"""Basin restructure, item 1 (2026-12-17): several gaps at once (soft EOD and soft FPD, i.e. soft equalized odds).

Theory (Corollary 3 of the paper): under the local model L* + gamma.d + d'Hd/2, U(d) = U* + A d with A the k x d matrix of gap
gradients, M = A H^-1 A^T, b = A H^-1 gamma, phi = gamma' H^-1 gamma / 2, the smallest excess loss with U = 0 is
    eps_joint = (U* - b)' M^-1 (U* - b) / 2 - phi,
which is at least the price of each gap alone, (U*_k - b_k)^2 / (2 M_kk) - phi.

For every model theta*: the 18 FedAvg models of results/fed_acs/<p>_s<s>/theta_fedavg.pt (pooled data, exact by Proposition 2) and the
25 near-stationary centralized models of src/capacity/cap_central.py (retrained with the same phase1, checked against results/cap_central):
  - predicted prices for EOD alone, FPD alone and both (units of L*), with H = G + wd I solved by CG (as src/cap_corr.capacity)
  - quadratic check: true excess loss and gaps at the joint minimiser theta* + c + H^-1 A' M^-1 (b - U*) of the local model
  - needed slack: smallest eps in EPS at which a full-batch switching probe (normalized steps of length 3e-3, 3000 steps, restore
    along grad L when outside the basin, else descend sum_k (U_k / U*_k)^2) brings every gap to <= 5% of its start (in-basin iterates
    only); FPD alone likewise. Slacks are tried in increasing order and the search stops at the first success.
Writes results/cap_multi/<kind>_<p>_s<s>.json.  Usage: python -m src.capacity.cap_multi --kind fed|central [--only income] [--seeds 0,1,2]
"""
import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..fedbcd.acs import MLP, REG, obj_tr, phase1
from ..fedbcd.fed_acs import load_fed
from ..report.fed_report import RES, ROOT

SETS = {"income": dict(task="income"), "pubcov": dict(task="pubcov"), "adult_a0.5": dict(task="adult", alpha=0.5),
        "adult_a5": dict(task="adult", alpha=5.0), "celeba_attr": dict(task="celeba", K=100, target="Attractive"),
        "bios_surgeon": dict(task="bios", K=50, target="surgeon")}
EPS = (0.001, 0.003, 0.01, 0.03, 0.1)
OUT = ROOT / "results" / "cap_multi"


def gaps(net, th, D):
    """Soft EOD (y=1) and soft FPD (y=0): group 1 minus group 0 mean predicted probability."""
    X, y, s = D
    p = torch.sigmoid(net.logits(th, X))
    return torch.stack([p[(s == 1) & (y == 1)].mean() - p[(s == 0) & (y == 1)].mean(),
                        p[(s == 1) & (y == 0)].mean() - p[(s == 0) & (y == 0)].mean()])


def make_solver(net, th, X, chunk=100_000, wd=1e-3):
    """Conjugate-gradient solver for (GGN + wd I) x = b on the training split."""
    N = len(X)
    with torch.no_grad():
        h = [torch.sigmoid(net.logits(th, X[i:i + chunk])) for i in range(0, N, chunk)]
        h = [q * (1 - q) for q in h]

    def Av(v):   # (G + wd I) v in float64 accumulation, as src/cap_corr.capacity
        v32 = v.float(); acc = torch.zeros_like(th)
        for k, i in enumerate(range(0, N, chunk)):
            fn = lambda w: net.logits(w, X[i:i + chunk])
            _, jv = torch.func.jvp(fn, (th,), (v32,))
            _, vjp = torch.func.vjp(fn, th)
            acc += vjp(h[k] * jv)[0]
        return acc.double() / N + wd * v

    def cg(b, iters=3000, tol=1e-7):
        x = torch.zeros_like(b); r = b.clone(); p = r.clone(); rs = float(r @ r)
        for it in range(iters):
            Ap = Av(p); al = rs / float(p @ Ap); x += al * p; r -= al * Ap; rs2 = float(r @ r)
            if math.sqrt(rs2) < tol * math.sqrt(float(b @ b)): break
            p = r + (rs2 / rs) * p; rs = rs2
        return x, it + 1
    return cg


def analyse(net, th, D, wd=1e-3):
    """Remaining gradient, gap gradients and predicted (joint) prices at a trained model."""
    X, y, _ = D["tr"]
    L = float(obj_tr(net, th, D["tr"]))
    t = th.clone().requires_grad_(True)
    gam = torch.autograd.grad(obj_tr(net, t, D["tr"]), t)[0].detach().double()
    t = th.clone().requires_grad_(True)
    U = gaps(net, t, D["fd"])
    A = torch.stack([torch.autograd.grad(U[k], t, retain_graph=True)[0] for k in range(2)]).detach().double()
    U = U.detach().double()
    cg = make_solver(net, th, X, wd=wd)
    xs, its = zip(*(cg(v) for v in (A[0], A[1], gam)))
    Xg = torch.stack(xs[:2]); xl = xs[2]
    M = A @ Xg.T; b = A @ xl; phi = 0.5 * float(gam @ xl)
    r = U - b
    joint = 0.5 * float(r @ torch.linalg.solve(M, r)) - phi
    single = [float(r[k] ** 2 / (2 * M[k, k])) - phi for k in range(2)]
    # minimiser of the local model on {U = 0}: delta = c + H^-1 A' M^-1 (b - U*), c = -H^-1 gamma
    delta = -xl + Xg.T @ torch.linalg.solve(M, b - U)
    thq = th + delta.float()
    with torch.no_grad():
        Lq = float(obj_tr(net, thq, D["tr"])); Uq = gaps(net, thq, D["fd"]).double()
    corr = float(M[0, 1] / math.sqrt(M[0, 0] * M[1, 1]))
    return {"L_star": L, "U_star": U.tolist(), "grad_norm": float(gam.norm()), "phi_over_L": phi / L, "M": M.tolist(), "b": b.tolist(),
            "corr_H": corr, "cg_iters": list(its),
            "price_eod": single[0] / L, "price_fpd": single[1] / L, "price_joint": joint / L,
            "quad_check": {"pred_excess_over_L": joint / L, "true_excess_over_L": (Lq - L) / L, "U_at_quad_opt": Uq.tolist(),
                           "step_norm": float(delta.norm())}}


def probe(net, th0, D, L_star, U_star, eps, which, steps=3000, step_len=3e-3):
    """Switching probe; returns 1 - min over in-basin iterates of max_k |U_k| / |U*_k| (fraction of every selected gap removed)."""
    c_abs = (1 + eps) * L_star
    th = th0.clone().requires_grad_(True)
    U0 = torch.tensor(U_star, device=th.device, dtype=torch.float32)
    best = 0.0
    for _ in range(steps):
        Lt = obj_tr(net, th, D["tr"])
        if float(Lt) > c_abs:
            obj = Lt
        else:
            U = gaps(net, th, D["fd"])[which]
            obj = ((U / U0[which]) ** 2).sum()
        d = torch.autograd.grad(obj, th)[0]
        with torch.no_grad():
            th -= step_len * d / (d.norm() + 1e-20)
            if float(obj_tr(net, th, D["tr"])) <= c_abs:
                rem = float((gaps(net, th, D["fd"])[which].abs() / U0[which].abs()).max())
                best = max(best, 1 - rem)
    return best


def needed(net, th, D, L, U, which):
    """Smallest slack of the grid at which the probe removes 95% of the gap (and the fraction reached at each slack)."""
    ach = {}
    for e in EPS:
        ach[str(e)] = probe(net, th, D, L, U, e, which)
        if ach[str(e)] >= .95:
            return e, ach
    return None, ach


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fed", "central"), required=True)
    ap.add_argument("--only", default=None); ap.add_argument("--seeds", default=None)
    a = ap.parse_args(); REG["wd"] = 1e-3
    OUT.mkdir(parents=True, exist_ok=True)
    for p, kw in SETS.items():
        if a.only and p not in a.only.split(","): continue
        if a.kind == "central" and p == "adult_a5": continue
        seeds = list(map(int, a.seeds.split(","))) if a.seeds else ([0, 1, 2] if a.kind == "fed" else [0, 1, 2, 3, 4])
        for s in seeds:
            f = OUT / f"{a.kind}_{p}_s{s}.json"
            if f.exists(): continue
            t0 = time.time()
            ex = {k: v for k, v in kw.items() if k != "task"}
            _, _, union = load_fed(kw["task"], s, **ex)
            D = {k: union[k] for k in ("tr", "fd", "sel", "te")}
            net = MLP(D["tr"][0].shape[1], (32, 32))
            if a.kind == "fed":
                th = torch.load(RES / f"{p}_s{s}" / "theta_fedavg.pt", weights_only=True).to(D["tr"][0].device)
                check = None
            else:
                th, _ = phase1(net, D, s, 10, 3e-3, wd=0.0, lbfgs_iters=500)   # as src/capacity/cap_central.py
                ref = json.load(open(ROOT / "results" / "cap_central" / f"{p}_s{s}.json"))
                check = {"L_star_ref": ref["L_star"], "U_eod_ref": ref["U_star"]}
            r = {"kind": a.kind, "setting": p, "seed": s, **analyse(net, th, D)}
            if check: r["reproduce"] = {**check, "L_star": r["L_star"], "U_eod": r["U_star"][0]}
            L, U = r["L_star"], r["U_star"]
            r["needed_joint"], r["ach_joint"] = needed(net, th, D, L, U, [0, 1])
            r["needed_fpd"], r["ach_fpd"] = needed(net, th, D, L, U, [1])
            r["minutes"] = (time.time() - t0) / 60
            json.dump(r, open(f, "w"), indent=1)
            print(f"{a.kind} {p} s{s}: U* {U[0]:+.3f}/{U[1]:+.3f} corr {r['corr_H']:+.2f} phi {r['phi_over_L']:.4f} | price eod {r['price_eod']:+.4f} "
                  f"fpd {r['price_fpd']:+.4f} joint {r['price_joint']:+.4f} | needed joint {r['needed_joint']} fpd {r['needed_fpd']} | "
                  f"quad true/pred {r['quad_check']['true_excess_over_L']:+.4f}/{r['price_joint']:+.4f} ({r['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
