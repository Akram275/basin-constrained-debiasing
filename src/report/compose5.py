"""Review 12, W3: Fed-BCD started from FedFB vs FedFB over 5 seeds (seeds 3-4 from scripts/run_compose34.sh), five frozen-encoder settings.
FedFB is taken at the better of its budgets by 5-seed mean selection-split gap (main_table.better_budget, as src/report/pairs5.py), and the composition starts from that FedFB model.
Composition = the paper's selection rule over {start, certified penalty-rule checkpoints (rounds 80,150,230,300, L_cert <= 1.3 L*(start))},
within one accuracy point of FedAvg (as src/report/compose_table.py). Prints per-setting means and wins, paired Wilcoxon over 25 pairs (composed
vs FedFB, and composed vs Fed-BCD from FedAvg). Writes results/fed_acs/compose5.json.  Usage: python -m src.report.compose5
"""
import json

import numpy as np
from scipy.stats import wilcoxon

from .fed_report import RES, load_seed
from .main_table import better_budget, pick, setting

SETS = ["income", "pubcov", "adult_a0.5", "celeba_attr", "bios_surgeon"]
SEEDS = (0, 1, 2, 3, 4)
out, A, B, C = {}, [], [], []
for p in SETS:
    r = setting(p, SEEDS)
    key = better_budget(r, "fedfb", len(SEEDS)); v = "fb340" if key == "fedfb340" else "fb40"
    rows = []
    for s in SEEDS:
        gap, acc, pk = r[key][s][:3]; meth, rnd = pk.split("@")
        if meth == "fedavg":
            rows.append(dict(fedfb=gap, comp=r["pen"][s][0], pen=r["pen"][s][0], pick="(start = FedAvg)")); continue
        fa, fb = RES / f"{p}_s{s}_cst{v}" / "log.jsonl", RES / f"{p}_s{s}_cmp{v}" / "log.jsonl"
        if not (fa.exists() and fb.exists()): print("missing", p, s, v); break
        Al = [json.loads(l) for l in open(fa)]; Bl = [json.loads(l) for l in open(fb)]
        start = next((x for x in Al if x["method"] == meth and x["round"] == int(rnd)), None)
        cands = [x for x in Bl if x["method"].startswith("fedpen:") and x.get("round", -1) in {80, 150, 230, 300}
                 and x.get("L_cert", x.get("L", 9e9)) <= 1.3 * x.get("L_star", 0)]
        if start is None or not cands: print("incomplete", p, s, v); break
        if abs(abs(start["test"]["EOD"]) - gap) > 1e-6: print(f"  WARNING {p} s{s}: retrained start {abs(start['test']['EOD']):.4f} != selected {gap:.4f}")
        q = pick(load_seed(p, s)["fedavg"][0], [start] + cands)
        rows.append(dict(fedfb=gap, comp=abs(q["test"]["EOD"]), comp_acc=q["test"]["acc"], pen=r["pen"][s][0],
                         pick=f"{q.get('method', 'fedavg')}@{q.get('round', -1)}"))
    if len(rows) < len(SEEDS): continue
    out[p] = dict(start=v, rows=rows)
    f = lambda k: np.mean([x[k] for x in rows])
    print(f"{p:13s} {v:5s} FedFB {f('fedfb'):.3f} -> composed {f('comp'):.3f} (Fed-BCD from FedAvg {f('pen'):.3f}) | "
          f"comp<FedFB {sum(x['comp'] < x['fedfb'] for x in rows)}/5, comp<pen {sum(x['comp'] < x['pen'] for x in rows)}/5 | {[x['pick'] for x in rows]}")
    A += [x["comp"] for x in rows]; B += [x["fedfb"] for x in rows]; C += [x["pen"] for x in rows]
A, B, C = map(np.array, (A, B, C))
if len(A):
    for nm, o in (("FedFB", B), ("Fed-BCD from FedAvg", C)):
        p_ = float(wilcoxon(A, o).pvalue)
        print(f"composed vs {nm}: {len(A)} pairs, composed smaller in {int((A < o).sum())}, ties {int((A == o).sum())}, Wilcoxon p={p_:.4f}")
        out[f"vs {nm}"] = dict(n=len(A), smaller=int((A < o).sum()), p=p_)
    out["p_zsplit"] = float(wilcoxon(A, B, zero_method="zsplit").pvalue)   # composed vs FedFB, ties (selection kept the FedFB model) counted
    print(f"composed vs FedFB, ties counted (zsplit): p={out['p_zsplit']:.4f}, larger in {int((A > B).sum())}")
json.dump(out, open(RES / "compose5.json", "w"), indent=1)
