"""Review W2 follow-up: which optimizer inside the certified basin? Paper selection rule (within delta of FedAvg's selection accuracy, smallest
selection |EOD|), every family restricted to its CERTIFIED checkpoints:
  fedbcd (paper, switching)           L_cert <= (1+eps) L*
  fedsplit:eps                        L_cert <= (1+eps) L*
  feddual:eps:rho                     L_cert <= (1+eps) L*                    (one family per rho)
  feddualacc:delta:rho                A_cert >= A* - delta                    (one family per rho)
  fedpen:lambda  (any)                no certificate (W2 ablation, <src>_pen)
  fedpen:lambda  (cert .3)            L_cert <= 1.3 L*                        (the penalty with a post-hoc certification filter)
Prints mean test |EOD| (acc) per setting, wins vs the penalty, mean rank over the 6 settings. Writes results/fed_acs/dual_ablation.json.
Usage: python -m src.report.dual_ablation [--delta .01]
"""
import argparse
import collections
import json

import numpy as np

from .fed_report import RES, load_seed

ap = argparse.ArgumentParser(); ap.add_argument("--delta", type=float, default=0.01); o = ap.parse_args()
SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("adult_a5", "Adult a=5"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios")]


def cert_L(m, r, e=None):
    """Whether a checkpoint is certified inside the basin L <= (1 + eps) L*."""
    e = float(m.split(":")[1]) if e is None else e
    return r.get("L_cert", r["L"]) <= (1 + e) * r["L_star"]


FAMS = {  # name -> (method predicate, certification predicate)
    "Fed-BCD (switch)": (lambda m: m.startswith("fedbcd:") and len(m.split(":")) == 2, cert_L),
    "split Adam": (lambda m: m.startswith("fedsplit:"), cert_L),
    "dual rho=1": (lambda m: m.startswith("feddual:") and m.endswith(":1"), cert_L),
    "dual rho=10": (lambda m: m.startswith("feddual:") and m.endswith(":10"), cert_L),
    "dual-acc rho=10": (lambda m: m.startswith("feddualacc:") and m.endswith(":10"), lambda m, r: r["A_cert"] >= r["A_star"] - float(m.split(":")[1])),
    "dual-acc rho=100": (lambda m: m.startswith("feddualacc:") and m.endswith(":100"), lambda m, r: r["A_cert"] >= r["A_star"] - float(m.split(":")[1])),
    "penalty (any)": (lambda m: m.startswith("fedpen:"), lambda m, r: True),
    "penalty (cert .3)": (lambda m: m.startswith("fedpen:"), lambda m, r: cert_L(m, r, 0.3)),
}


def pick(R, fam):
    """Selection rule within one optimizer family."""
    mp, cp = FAMS[fam]; base = R["fedavg"][0]
    cand = [base] + [r for m, rs in R.items() if mp(m) for r in rs if r.get("round", -1) > 0 and cp(m, r)]
    ok = [r for r in cand if r["sel"]["acc"] >= base["sel"]["acc"] - o.delta]
    return min(ok, key=lambda r: abs(r["sel"]["EOD"]))


out, ranks = {}, collections.defaultdict(list)
hdr = f"{'':11s}" + "".join(f"{f:>19s}" for f in FAMS)
print(hdr)
for p, name in SETS:
    rows = collections.defaultdict(list)
    for s in (0, 1, 2):
        try: R = load_seed(p, s)
        except FileNotFoundError: continue
        have = []
        for suf in ("_pen", "_dual"):
            f = RES / f"{p}_s{s}{suf}" / "log.jsonl"
            if f.exists():
                have.append(suf)
                for l in open(f):
                    r = json.loads(l)
                    if r["method"] != "fedavg": R[r["method"]].append(r)
        if "_dual" not in have: continue
        for fam, (mp, _) in FAMS.items():
            if not any(mp(m) for m in R): continue
            q = pick(R, fam); rows[fam].append((abs(q["test"]["EOD"]), q["test"]["acc"], q.get("method", "fedavg"), q.get("round", -1)))
    if not rows: print(f"{name}: no runs"); continue
    n = len(rows["Fed-BCD (switch)"])
    mean = {f: np.mean([x[0] for x in v]) for f, v in rows.items()}
    for i, f in enumerate(sorted(mean, key=mean.get)): ranks[f].append(i + 1)
    print(f"{name:11s}" + "".join(f"{mean[f]:8.3f} ({100*np.mean([x[1] for x in rows[f]]):.1f}) " + " " * 3 if f in rows else f"{'--':>19s}"
                                  for f in FAMS) + f"  n={n}")
    pen = rows["penalty (any)"]
    for f in ("Fed-BCD (switch)", "split Adam", "dual rho=1", "dual rho=10", "dual-acc rho=10", "dual-acc rho=100"):
        if f in rows and len(rows[f]) == len(pen):
            print(f"{'':11s}  {f:17s} smaller gap than the penalty (any) in {sum(a[0] < b[0] for a, b in zip(rows[f], pen))}/{len(pen)}   picks "
                  f"{[f'{x[2]}@{x[3]}' for x in rows[f]]}")
    out[p] = {f: v for f, v in rows.items()}
print("mean rank over settings (1 = smallest mean test |EOD|):", {f: round(float(np.mean(v)), 2) for f, v in ranks.items()})
json.dump(out, open(RES / "dual_ablation.json", "w"), indent=1)
