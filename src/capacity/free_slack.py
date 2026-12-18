"""Review round 5, W1 (2026-12-18): is the free slack real?

Theorem 1 predicts that from an unconverged theta* the loss can drop by phi = gamma' H^-1 gamma / 2 (H = G + wd I, the curvature used
everywhere in the paper) without leaving the basin. This script measures the drop directly, at the 18 FedAvg models and the 25
near-stationary centralized models of src/capacity/cap_multi.py (same loading, same loss obj_tr = mean training BCE + wd/2 |theta|^2):
  - newton: true loss at the Newton point theta* - H^-1 gamma, and the best loss on the line theta* - t H^-1 gamma, t in TS
  - lbfgs : full-batch L-BFGS (strong Wolfe) on obj_tr from theta*, loss recorded after ITS iterations. Every accepted step lowers the
            loss, so the path stays in the sublevel set {L <= L*} and its end lies in the connected component of theta*, i.e. in the
            basin at eps = 0. Hence L* - L(end) is a certified lower bound on the true free slack.
  - the soft EOD at the L-BFGS end, to see whether plain descent alone moves the gap.
Writes results/free_slack/<kind>_<p>_s<s>.json.  Usage: python -m src.capacity.free_slack --kind fed|central [--only income] [--seeds 0,1]
"""
import argparse
import json
import time

import torch

from ..fedbcd.acs import MLP, REG, obj_tr, phase1
from .cap_multi import OUT as OUT_MULTI, SETS, gaps, make_solver
from ..fedbcd.fed_acs import load_fed
from ..report.fed_report import RES, ROOT

OUT = ROOT / "results" / "free_slack"
TS = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
ITS = (10, 30, 100, 300, 1000, 3000)


def measure(net, th, D):
    """Free slack at a trained model: predicted phi and the loss drops reached by Newton, line search and L-BFGS."""
    X = D["tr"][0]
    L = float(obj_tr(net, th, D["tr"]))
    t = th.clone().requires_grad_(True)
    gam = torch.autograd.grad(obj_tr(net, t, D["tr"]), t)[0].detach().double()
    U0 = gaps(net, th, D["fd"]).tolist()
    x, its = make_solver(net, th, X, wd=REG["wd"])(gam)
    phi = 0.5 * float(gam @ x)
    with torch.no_grad():
        line = {str(s): float(obj_tr(net, th - s * x.float(), D["tr"])) for s in TS}
    # monotone full-batch L-BFGS from theta*
    w = th.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([w], lr=1, max_iter=1, history_size=50, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-12, tolerance_change=1e-15)

    def closure():
        opt.zero_grad(); l = obj_tr(net, w, D["tr"]); l.backward(); return l

    traj, k, mono = {}, 0, True
    prev = L
    for n in ITS:
        while k < n:
            opt.step(closure); k += 1
            with torch.no_grad():
                cur = float(obj_tr(net, w, D["tr"]))
            if cur > prev + 1e-7 * abs(L): mono = False
            prev = cur
        traj[str(n)] = cur
    with torch.no_grad():
        U1 = gaps(net, w.detach(), D["fd"]).tolist()
    w2 = w.detach().clone().requires_grad_(True)
    gn = float(torch.autograd.grad(obj_tr(net, w2, D["tr"]), w2)[0].norm())
    return {"L_star": L, "grad_norm": float(gam.norm()), "cg_iters": its, "phi_over_L": phi / L,
            "newton_drop_over_L": (L - line["1.0"]) / L,
            "line_best_drop_over_L": (L - min(line.values())) / L, "line": line,
            "lbfgs_drop_over_L": {n: (L - v) / L for n, v in traj.items()}, "lbfgs_monotone": mono,
            "lbfgs_grad_norm_end": gn, "lbfgs_dist": float((w.detach() - th).norm()),
            "U_star": U0, "U_after_descent": U1}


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
            else:
                th, _ = phase1(net, D, s, 10, 3e-3, wd=0.0, lbfgs_iters=500)   # as src/capacity/cap_central.py and src/capacity/cap_multi.py
            r = {"kind": a.kind, "setting": p, "seed": s, **measure(net, th, D)}
            ref = json.load(open(OUT_MULTI / f"{a.kind}_{p}_s{s}.json"))   # same model as the joint-gap analysis?
            r["check_vs_cap_multi"] = {"L_star": ref["L_star"], "phi_over_L": ref["phi_over_L"]}
            r["minutes"] = (time.time() - t0) / 60
            json.dump(r, open(f, "w"), indent=1)
            d = r["lbfgs_drop_over_L"]
            print(f"{a.kind} {p} s{s}: phi {r['phi_over_L']:.4f} (ref {ref['phi_over_L']:.4f}) | newton {r['newton_drop_over_L']:+.4f} "
                  f"line {r['line_best_drop_over_L']:+.4f} | lbfgs 100:{d['100']:.4f} 3000:{d['3000']:.4f} mono {r['lbfgs_monotone']} "
                  f"|grad| {r['grad_norm']:.4f}->{r['lbfgs_grad_norm_end']:.1e} | EOD {r['U_star'][0]:+.3f}->{r['U_after_descent'][0]:+.3f} "
                  f"({r['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
