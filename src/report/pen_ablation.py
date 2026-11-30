"""Review W2 ablation: Fed-BCD vs global-penalty fine-tuning from the same theta* (fedpen:lambda, results/fed_acs/<tag>_pen).
Same selection rule as the paper (fed_report.select: within delta of FedAvg's selection accuracy, smallest selection |EOD|; Fed-BCD
restricted to certified in-basin checkpoints, fedpen to any checkpoint). Prints test |EOD| and accuracy per seed and mean, and the number
of seeds where Fed-BCD has the smaller test gap. Also reports the oracle best over lambda (min test |EOD| within delta on test acc).
Usage: python -m src.report.pen_ablation [--delta .01]
"""
import argparse
import collections
import json

import numpy as np

from .fed_report import RES, load_seed, select

ap = argparse.ArgumentParser(); ap.add_argument("--delta", type=float, default=0.01); o = ap.parse_args()
SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("adult_a5", "Adult a=5"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios")]
out = {}
for p, name in SETS:
    rows = []
    for s in (0, 1, 2):
        try: R = load_seed(p, s)
        except FileNotFoundError: continue
        pen = RES / f"{p}_s{s}_pen" / "log.jsonl"
        if not pen.exists(): continue
        for l in open(pen):
            r = json.loads(l)
            if r["method"].startswith("fedpen"): R[r["method"]].append(r)
        fam = lambda m: m.split(":")[0]
        R2 = collections.defaultdict(list, {k: v for k, v in R.items()})
        b = select(R2, "fedbcd", o.delta)
        # fed_report.family maps unknown bases to themselves, so select(..., "fedpen") picks among fedpen checkpoints + FedAvg
        q = select(R2, "fedpen", o.delta)
        lr = select(R2, "locreg", o.delta)
        base = R2["fedavg"][0]
        rows.append({"seed": s, "fedavg": (base["test"]["acc"], abs(base["test"]["EOD"])), "fedbcd": (b["test"]["acc"], abs(b["test"]["EOD"])),
                     "fedpen": (q["test"]["acc"], abs(q["test"]["EOD"])), "pen_choice": q.get("method", "fedavg") + f"@{q.get('round', -1)}",
                     "locreg": (lr["test"]["acc"], abs(lr["test"]["EOD"]))})
    if not rows: print(f"{name}: no runs"); continue
    m = lambda k, i: np.mean([r[k][i] for r in rows])
    wins = sum(r["fedbcd"][1] < r["fedpen"][1] for r in rows)
    print(f"{name:10s} n={len(rows)} | FedAvg {m('fedavg',1):.3f} ({100*m('fedavg',0):.1f}) | Fed-BCD {m('fedbcd',1):.3f} ({100*m('fedbcd',0):.1f}) | "
          f"global penalty {m('fedpen',1):.3f} ({100*m('fedpen',0):.1f}) | local penalty {m('locreg',1):.3f} | Fed-BCD smaller gap in {wins}/{len(rows)} "
          f"| pen picks {[r['pen_choice'] for r in rows]}")
    out[p] = rows
json.dump(out, open(RES / "pen_ablation.json", "w"), indent=1)
