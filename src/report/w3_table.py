"""Review W3: Fed-BCD vs published fair-FL methods that use global / federated statistics (FedFB, FedFair), next to the W2 global penalty and
the paper's baselines. Paper selection rule (within delta of FedAvg's selection accuracy, smallest selection |EOD|). Fed-BCD restricted to
certified checkpoints, FedFair and the penalty to any checkpoint (generous to them), FedFB / FairFed / local penalty = final models over their
hyperparameter grids. Prints mean +- std of test |EOD| (and mean test acc) over seeds, and per-seed wins of Fed-BCD.
Usage: python -m src.report.w3_table [--delta .01]
"""
import argparse
import collections
import json

import numpy as np

from .fed_report import RES, load_seed

ap = argparse.ArgumentParser(); ap.add_argument("--delta", type=float, default=0.01); o = ap.parse_args()
SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("adult_a5", "Adult a=5"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios"), ("lora_bios", "Bios-LoRA")]
certL = lambda m, r: r.get("L_cert", r["L"]) <= (1 + float(m.split(":")[1])) * r["L_star"]
FAMS = {
    "Fed-BCD": (lambda m: m.startswith("fedbcd:") and len(m.split(":")) == 2, certL),
    "Penalty (cert)": (lambda m: m.startswith("fedpen:"), lambda m, r: r.get("round", -1) > 0 and r.get("L_cert", r["L"]) <= 1.3 * r["L_star"]),
    "Global penalty": (lambda m: m.startswith("fedpen:"), lambda m, r: True),
    "FedFB": (lambda m: m.startswith("fedfb:"), lambda m, r: True),
    "FedFair": (lambda m: m.startswith("fedfair:"), lambda m, r: True),
    "FedFair-SGD": (lambda m: m.startswith("fedfairsgd:"), lambda m, r: True),
    "FairFed": (lambda m: m.startswith("fairfed:"), lambda m, r: True),
    "Local penalty": (lambda m: m.startswith("locreg:"), lambda m, r: True),
}


def pick(R, fam):
    """Selection rule within one family."""
    mp, cp = FAMS[fam]; base = R["fedavg"][0]
    cand = [base] + [r for m, rs in R.items() if mp(m) for r in rs if cp(m, r)]
    ok = [r for r in cand if r["sel"]["acc"] >= base["sel"]["acc"] - o.delta]
    return min(ok, key=lambda r: abs(r["sel"]["EOD"]))


out = {}
print(f"{'':11s}{'FedAvg':>15s}" + "".join(f"{f:>21s}" for f in FAMS))
for p, name in SETS:
    rows = collections.defaultdict(list)
    for s in (0, 1, 2):
        try: R = load_seed(p, s)
        except FileNotFoundError: continue
        if not (RES / f"{p}_s{s}_w3" / "log.jsonl").exists(): continue
        for suf in ("_pen", "_w3"):
            f = RES / f"{p}_s{s}{suf}" / "log.jsonl"
            if f.exists():
                for l in open(f):
                    r = json.loads(l)
                    if r["method"] != "fedavg": R[r["method"]].append(r)
        b = R["fedavg"][0]; rows["FedAvg"].append((abs(b["test"]["EOD"]), b["test"]["acc"], "fedavg"))
        for fam, (mp, _) in FAMS.items():
            if any(mp(m) for m in R):
                q = pick(R, fam); rows[fam].append((abs(q["test"]["EOD"]), q["test"]["acc"], f"{q.get('method', 'fedavg')}@{q.get('round', -1)}"))
    if not rows: print(f"{name}: no runs"); continue
    cell = lambda v: f"{np.mean([x[0] for x in v]):.3f}+-{np.std([x[0] for x in v]):.3f} ({100 * np.mean([x[1] for x in v]):.1f})"
    print(f"{name:11s}{cell(rows['FedAvg']):>21s}" + "".join(f"{cell(rows[f]) if f in rows else '--':>21s}" for f in FAMS) + f"  n={len(rows['FedAvg'])}")
    bcd = rows["Fed-BCD"]
    print(" " * 11 + "  Fed-BCD smaller gap than: " + ", ".join(f"{f} {sum(a[0] < c[0] for a, c in zip(bcd, rows[f]))}/{len(bcd)}"
                                                           for f in FAMS if f != "Fed-BCD" and f in rows and len(rows[f]) == len(bcd)))
    print(" " * 11 + "  picks FedFB " + str([x[2] for x in rows.get("FedFB", [])]) + "  FedFair " + str([x[2] for x in rows.get("FedFair", [])]))
    out[p] = rows
json.dump(out, open(RES / "w3_table.json", "w"), indent=1)
