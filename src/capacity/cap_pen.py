"""Review 3, W2: Corollary 3 at every certified checkpoint of the PENALTY rule (the method of Table 2).

Each checkpoint (all lambda, all logged rounds, L_cert <= 1.3 L*) is tested at its own measured slack e = L_cert / L* - 1 (may be < 0):
  predicted max fraction of |U*| removable = min(1, (sqrt(2 (e L* + a/2) q) + sign(U*) b) / |U*|)   (Corollary 3, a = g'H^-1 gamma ...)
  achieved = (|U*| - |U_cert|) / |U*|  on the fairness split.
Uses the cached q, a, b, U*, L* of results/fed_acs/cap_corr.json. Writes results/fed_acs/cap_pen.json.
Usage: python -m src.capacity.cap_pen
"""
import json, math
import numpy as np
from ..report.fed_report import RES, load_seed, with_w3

C = json.load(open(RES / "cap_corr.json")); out = {}; allp = []
for key, c in C.items():
    p, s = key.rsplit("_s", 1)
    R = with_w3(load_seed(p, int(s)), p, int(s)); U, Ls, q, a, b = abs(c["U_star"]), c["L_star"], c["q"], c["a"], c["b"]; sg = math.copysign(1, c["U_star"])
    pts = []
    for m, rs in R.items():
        if not m.startswith("fedpen:"): continue
        for r in rs:
            if "U_cert" not in r or r.get("round", -1) <= 0: continue
            Lc = r.get("L_cert", r["L"])
            if Lc > 1.3 * r["L_star"]: continue
            e = Lc / r["L_star"] - 1; et = e * Ls + a / 2
            raw = ((math.sqrt(2 * et * q) if et > 0 else 0.0) + sg * b) / U
            pts.append(dict(m=m, round=r["round"], e=e, pred=min(1.0, max(0.0, raw)), pred_raw=raw, ach=(U - abs(r["U_cert"])) / U))
    out[key] = pts; allp += [(p, x) for x in pts]
json.dump(out, open(RES / "cap_pen.json", "w"), indent=1)
n = len(allp); exc = [(p, x) for p, x in allp if x["ach"] > x["pred"] + 1e-9]; bind = [(p, x) for p, x in allp if x["pred"] < 1]
print(f"{n} certified penalty checkpoints, {len(exc)} exceed Corollary 3; prediction < whole gap at {len(bind)}")
for p in sorted({p for p, _ in allp}):
    xs = [x for q_, x in allp if q_ == p]; b_ = [x for x in xs if x["pred"] < 1]
    print(f"  {p:14s} n={len(xs):4d} e in [{min(x['e'] for x in xs):+.3f},{max(x['e'] for x in xs):+.3f}] exceed={sum(x['ach'] > x['pred'] + 1e-9 for x in xs)}"
          f"  binding={len(b_)}" + (f" ach-pred on binding: mean {np.mean([x['ach'] - x['pred'] for x in b_]):+.3f} max {max(x['ach'] - x['pred'] for x in b_):+.3f}" if b_ else ""))
for p, x in exc[:10]: print("  EXC", p, x)
