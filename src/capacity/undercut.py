"""Review round 7, W2: is 'the predicted price is never undercut' an artefact of the slack grid and probe budget?
For every model whose predicted EOD price (Theorem 1, results/cap_multi) is positive, run the switching probe of src/capacity/cap_multi.py on the
EOD alone at slack 0.9 x the predicted price, with 10x the budget (30000 normalized steps of 3e-3), and record the best in-basin fraction of
the gap removed after 3000, 10000 and 30000 steps. An undercut is a fraction >= .95 below the predicted price.
Writes results/undercut/<kind>_<p>_s<s>.json.  Usage: python -m src.capacity.undercut --kind fed|central [--only income] [--seeds 0,1]"""
import argparse, json, time
import torch
from ..fedbcd.acs import MLP, REG, obj_tr, phase1
from ..fedbcd.fed_acs import load_fed
from ..report.fed_report import RES, ROOT
from .cap_multi import SETS, gaps, OUT as MULTI

OUT = ROOT / "results" / "undercut"
MILES = (3000, 10000, 30000)


def probe_long(net, th0, D, L_star, U_star, eps, steps=30000, step_len=3e-3):
    """Long capacity probe at a given slack: best fraction of the gap removed after each budget."""
    c_abs = (1 + eps) * L_star
    th = th0.clone().requires_grad_(True)
    U0 = float(U_star)
    best, out = 0.0, {}
    for t in range(1, steps + 1):
        Lt = obj_tr(net, th, D["tr"])
        obj = Lt if float(Lt) > c_abs else (gaps(net, th, D["fd"])[0] / U0) ** 2
        d = torch.autograd.grad(obj, th)[0]
        with torch.no_grad():
            th -= step_len * d / (d.norm() + 1e-20)
            if float(obj_tr(net, th, D["tr"])) <= c_abs:
                best = max(best, 1 - abs(float(gaps(net, th, D["fd"])[0])) / abs(U0))
        if t in MILES: out[str(t)] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=("fed", "central"), required=True)
    ap.add_argument("--only", default=None); ap.add_argument("--seeds", default=None)
    a = ap.parse_args(); REG["wd"] = 1e-3
    OUT.mkdir(parents=True, exist_ok=True)
    for p, kw in SETS.items():
        if a.only and p not in a.only.split(","): continue
        seeds = list(map(int, a.seeds.split(","))) if a.seeds else range(5)
        for s in seeds:
            fm = MULTI / f"{a.kind}_{p}_s{s}.json"
            f = OUT / f"{a.kind}_{p}_s{s}.json"
            if not fm.exists() or f.exists(): continue
            m = json.load(open(fm))
            if m["price_eod"] <= 0: continue
            t0 = time.time()
            ex = {k: v for k, v in kw.items() if k != "task"}
            _, _, union = load_fed(kw["task"], s, **ex)
            D = {k: union[k] for k in ("tr", "fd", "sel", "te")}
            net = MLP(D["tr"][0].shape[1], (32, 32))
            if a.kind == "fed":
                th = torch.load(RES / f"{p}_s{s}" / "theta_fedavg.pt", weights_only=True).to(D["tr"][0].device)
            else:
                th, _ = phase1(net, D, s, 10, 3e-3, wd=0.0, lbfgs_iters=500)   # as src/capacity/cap_central.py / src/capacity/cap_multi.py
            L = float(obj_tr(net, th, D["tr"])); U = float(gaps(net, th, D["fd"])[0])
            assert abs(L - m["L_star"]) < 1e-4 * max(1, m["L_star"]) and abs(U - m["U_star"][0]) < 1e-4, (L, m["L_star"], U, m["U_star"])
            eps = 0.9 * m["price_eod"]
            r = {"kind": a.kind, "setting": p, "seed": s, "price_eod": m["price_eod"], "eps_over_L": eps,
                 "ach": probe_long(net, th, D, L, U, eps)}
            r["undercut"] = r["ach"]["30000"] >= .95
            r["minutes"] = (time.time() - t0) / 60
            json.dump(r, open(f, "w"), indent=1)
            print(f"{a.kind} {p} s{s}: price {m['price_eod']:+.4f} probe at 0.9x -> {r['ach']} undercut {r['undercut']} ({r['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()
