"""Basin restructure (2026-12-17), test B: is the capacity theory valid beyond centralized ACSIncome?

For the five frozen-feature settings of the paper, pooled (centralized) with the federated splits of src/fed_acs.load_fed and the same
tanh MLP (32,32), wd 1e-3:
  Phase 1   Adam (cosine) on the pooled training set, then full-batch L-BFGS on BCE + wd/2|theta|^2 -> near-stationary theta*
  capacity  src/cap_corr.capacity at theta*: L*, U* (pooled soft EOD on the fairness split), q_G = g^T (G + wd I)^{-1} g (exact CG with
            Gauss-Newton-vector products), free slack a/2 = gamma^T G^{-1} gamma / 2; plus q_H = g^T H^{-1} g by CG on exact
            Hessian-vector products (flag if CG meets negative curvature)
  per slack eps in EPS (relative to L*), true basin = {L <= (1+eps) L*} on the training objective:
      pred      min(1, sqrt(2 eps L* q_G) / |U*|)                        (Theorem 1)
      pred_ns   Corollary 3 prediction with the measured gradient gamma
      line_G    true boundary gain along -sgn(U*) G^{-1} g, / |U*|        (validity of the quadratic model)
      line_H    same along -sgn(U*) H^{-1} g (when CG converged)
      line_g    same along the plain gradient -sgn(U*) g                  (Corollary 2)
      probe     best in-basin gain of a full-batch normalized-step probe of sign(U*) U (src/acs.run_method "probe"), / |U*|
  price of exact fairness: eps_fair = (|U*| - sgn b)^2 / (2 q) - a/2 (Corollary 3, units of L*) vs the smallest eps where probe >= .95
Writes results/cap_central/<p>_s<seed>.json.  Usage: python -m src.capacity.cap_central --only income --seeds 0,1,2
"""
import argparse
import json
import math
import time

import torch

from ..fedbcd.acs import MLP, REG, boundary_gain, metrics, obj_tr, phase1, run_method, soft_eod
from .cap_corr import capacity
from ..fedbcd.fed_acs import load_fed
from ..report.fed_report import ROOT

SETS = {"income": dict(task="income"), "pubcov": dict(task="pubcov"), "adult_a0.5": dict(task="adult", alpha=0.5),
        "celeba_attr": dict(task="celeba", K=100, target="Attractive"), "bios_surgeon": dict(task="bios", K=50, target="surgeon")}
EPS = (0.001, 0.003, 0.01, 0.03, 0.1)
OUT = ROOT / "results" / "cap_central"; OUT.mkdir(parents=True, exist_ok=True)


def cg_hess(net, th, D, b, iters=500, tol=1e-7):
    """Solve (H + wd I) x = b with exact Hessian-vector products of the training objective; stops on negative curvature."""
    f = lambda t: obj_tr(net, t, D)
    hvp = lambda v: torch.func.jvp(torch.func.grad(f), (th,), (v,))[1]
    x = torch.zeros_like(b); r = b.clone(); p = r.clone(); rs = float(r @ r); neg = False
    for it in range(iters):
        Ap = hvp(p); pAp = float(p @ Ap)
        if pAp <= 0: neg = True; break
        al = rs / pAp; x += al * p; r -= al * Ap; rs2 = float(r @ r)
        if math.sqrt(rs2) < tol * math.sqrt(float(b @ b)): break
        p = r + (rs2 / rs) * p; rs = rs2
    return x, it + 1, neg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None); ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--lbfgs", type=int, default=500); ap.add_argument("--probe-steps", type=int, default=3000)
    ap.add_argument("--step-len", type=float, default=3e-3)
    a = ap.parse_args(); REG["wd"] = 1e-3
    for p, kw in SETS.items():
        if a.only and p not in a.only.split(","): continue
        for s in map(int, a.seeds.split(",")):
            f = OUT / f"{p}_s{s}.json"
            if f.exists(): continue
            t0 = time.time()
            ex = {k: v for k, v in kw.items() if k != "task"}
            _, _, union = load_fed(kw["task"], s, **ex)
            D = {k: union[k] for k in ("tr", "fd", "sel", "te")}
            net = MLP(D["tr"][0].shape[1], (32, 32))
            th, gn = phase1(net, D, s, a.epochs, a.lr, wd=0.0, lbfgs_iters=a.lbfgs)   # Adam on BCE, then L-BFGS on BCE + wd/2|th|^2
            c = capacity(net, th, union)
            L, U = c["L_star"], c["U_star"]; sg = 1.0 if U >= 0 else -1.0
            t = th.clone().requires_grad_(True)
            g = torch.autograd.grad(soft_eod(net, t, D["fd"]), t)[0].detach()
            xH, itH, neg = cg_hess(net, th, D["tr"], g)
            qH = float(g @ xH) if not neg else None
            # G^{-1} g direction (CG with Gauss-Newton products, as in cap_corr): recompute cheaply via the same routine on g
            xG = solve_G(net, th, union, g)
            r = {"setting": p, "seed": s, "P": net.P, "grad_norm_L": gn, "L_star": L, "U_star": U, "q_G": c["q"], "q_H": qH,
                 "cg_H_iters": itH, "H_negative_curvature": neg, "free_over_L": c["a"] / 2 / L, "b": c["b"],
                 "fedavg_like": metrics(net, th, D["te"]), "eps": {}}
            ef = ((abs(U) - sg * c["b"]) ** 2 / (2 * c["q"]) - c["a"] / 2) / L
            r["eps_fair_pred"] = ef
            for e in EPS:
                ea = e * L
                lg = lambda d: boundary_gain(net, th, -sg * d / d.norm(), L, ea, D, sg, U)[0] / abs(U)
                pr = run_method(net, th, D, L, U, f"probe:{e}", a.probe_steps, 0.0, a.step_len, prec=(torch.ones(1, device=th.device), None)) / abs(U)
                r["eps"][str(e)] = {"pred": min(1.0, math.sqrt(2 * ea * c["q"]) / abs(U)),
                                    "pred_ns": min(1.0, max(0.0, (math.sqrt(2 * (ea + c["a"] / 2) * c["q"]) + sg * c["b"]) / abs(U))),
                                    "pred_raw": math.sqrt(2 * ea * c["q"]) / abs(U),
                                    "line_G": lg(xG), "line_H": lg(xH) if not neg else None, "line_g": lg(g), "probe": pr}
                print(f"[{p} s{s}] eps {e}: {({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r['eps'][str(e)].items()})}", flush=True)
            r["eps_fair_first95"] = next((e for e in EPS if r["eps"][str(e)]["probe"] >= .95), None)
            r["minutes"] = (time.time() - t0) / 60
            json.dump(r, open(f, "w"), indent=1)
            print(f"[{p} s{s}] |grad| {gn:.1e} U* {U:+.4f} q_G {c['q']:.3f} q_H {qH} free {r['free_over_L']:.2e} L* | eps_fair pred "
                  f"{ef:+.4f} first .95 at {r['eps_fair_first95']} ({r['minutes']:.1f} min)", flush=True)


def solve_G(net, th, union, b, chunk=100_000, iters=3000, tol=1e-7):
    """(G + wd I)^{-1} b by CG with Gauss-Newton-vector products on the pooled training set (as src/cap_corr.capacity)."""
    X, y, _ = union["tr"]; N = len(y)
    with torch.no_grad():
        h = [torch.sigmoid(net.logits(th, X[i:i + chunk])) for i in range(0, N, chunk)]
        h = [q * (1 - q) for q in h]

    def Av(v):
        acc = torch.zeros_like(th)
        for k, i in enumerate(range(0, N, chunk)):
            fn = lambda w: net.logits(w, X[i:i + chunk])
            _, jv = torch.func.jvp(fn, (th,), (v,))
            _, vjp = torch.func.vjp(fn, th)
            acc += vjp(h[k] * jv)[0]
        return acc / N + REG["wd"] * v
    x = torch.zeros_like(b); r = b.clone(); p = r.clone(); rs = float(r @ r)
    for _ in range(iters):
        Ap = Av(p); al = rs / float(p @ Ap); x += al * p; r -= al * Ap; rs2 = float(r @ r)
        if math.sqrt(rs2) < tol * math.sqrt(float(b @ b)): break
        p = r + (rs2 / rs) * p; rs = rs2
    return x


if __name__ == "__main__":
    main()
