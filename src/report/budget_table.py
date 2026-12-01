"""Review 2, W4: comparison at a matched model-selection budget.

Every family gets the same number of candidates per hyperparameter value, with the paper's selection rule (within one accuracy point of
FedAvg on the selection split, smallest selection |EOD|):
  baselines    checkpoints every 10 rounds of their 40-round training (4 per value; 2 per value on Bios-LoRA, 20 rounds), from the
               reruns <src>_bckA / _bckB (scripts/run_bck.sh); the local penalty on the same lambda grid as the penalty rule
               {1,3,10,30,100,300} (Bios-LoRA {1,10,100})
  Fed-BCD      4 evenly spaced checkpoints of the 300-round Phase 2 (rounds 80,150,230,300; Bios-LoRA 80,150 of 150), certified ones only
Also prints the unrestricted numbers (all checkpoints for Fed-BCD, final models for the baselines) for reference.
Usage: python -m src.report.budget_table
"""
import collections
import json

import numpy as np

from .fed_report import RES, load_seed, with_w3

SETS = [("income", "ACSIncome"), ("pubcov", "ACSPubCov"), ("adult_a0.5", "Adult"), ("adult_a5", "Adult, Dir(5)"), ("celeba_attr", "CelebA"),
        ("bios_surgeon", "Bios"), ("lora_bios", "Bios-LoRA")]
PEN = lambda m, r: r.get("L_cert", r["L"]) <= 1.3 * r["L_star"]
SW = lambda m, r: r.get("L_cert", r["L"]) <= (1 + float(m.split(":")[1])) * r["L_star"]
FAMS = {  # name -> (method predicate, certification, budgeted rounds (tabular, lora); None = final model only)
    "Fed-BCD penalty": (lambda m: m.startswith("fedpen:"), PEN, ({80, 150, 230, 300}, {80, 150})),
    "Fed-BCD switching": (lambda m: m.startswith("fedbcd:") and len(m.split(":")) == 2, SW, ({80, 150, 230, 300}, {80, 150})),
    "Local penalty": (lambda m: m.startswith("locreg:"), None, ({10, 20, 30, 40}, {10, 20})),
    "FedFB": (lambda m: m.startswith("fedfb:"), None, ({10, 20, 30, 40}, {10, 20})),
    "FairFed": (lambda m: m.startswith("fairfed:"), None, ({10, 20, 30, 40}, {10, 20})),
    "FairFed + RW": (lambda m: m.startswith("fairfedrw:"), None, ({10, 20, 30, 40}, {10, 20})),
}


def recs(p, s):
    """Records of one setting and seed, merged with the baseline reruns that saved checkpoints."""
    R = with_w3(load_seed(p, s), p, s)
    B = collections.defaultdict(list)   # baseline reruns with checkpoints
    for suf in ("_bckA", "_bckB", "_bck"):
        f = RES / f"{p}_s{s}{suf}" / "log.jsonl"
        if f.exists():
            for l in open(f):
                r = json.loads(l)
                if r["method"] != "fedavg": B[r["method"]].append(r)
    return R, B


def pick(base, cands):
    """Selection rule: smallest selection |EOD| among candidates within one accuracy point of the start."""
    ok = [r for r in [base] + cands if r["sel"]["acc"] >= base["sel"]["acc"] - 0.01]
    return min(ok, key=lambda r: abs(r["sel"]["EOD"]))


out = {}
print(f"{'':14s}" + "".join(f"{f:>24s}" for f in FAMS) + "   (budgeted | unrestricted)")
for p, name in SETS:
    rows = collections.defaultdict(list); lora = p == "lora_bios"
    for s in (0, 1, 2):
        try: R, B = recs(p, s)
        except FileNotFoundError: continue
        base = R["fedavg"][0]
        for f, (mp, cert, rounds) in FAMS.items():
            rset = rounds[1] if lora else rounds[0]
            if cert is not None:   # Fed-BCD: budgeted = 4 (2) fixed checkpoints per value; unrestricted = every certified checkpoint
                allc = [r for m, rs in R.items() if mp(m) for r in rs if r.get("round", -1) > 0 and cert(m, r)]
                bud = [r for r in allc if r["round"] in rset]
            else:                  # baselines: unrestricted = final models of the paper's runs, budgeted = checkpoints of the reruns
                allc = [r for m, rs in R.items() if mp(m) for r in rs]
                bud = [r for m, rs in B.items() if mp(m) for r in rs if r.get("round", -1) in rset]
                if not bud: continue
            qb, qa = pick(base, bud), pick(base, allc)
            rows[f].append((abs(qb["test"]["EOD"]), abs(qa["test"]["EOD"]), qb["test"]["acc"], len(bud)))
    n = {f: len(v) for f, v in rows.items()}
    cell = lambda v: f"{np.mean([x[0] for x in v]):.3f} | {np.mean([x[1] for x in v]):.3f} ({np.mean([x[3] for x in v]):.0f})"
    print(f"{name:14s}" + "".join(f"{(cell(rows[f]) if f in rows else '--'):>24s}" for f in FAMS) + f"  seeds {n}")
    out[p] = {f: v for f, v in rows.items()}
json.dump(out, open(RES / "budget_table.json", "w"), indent=1)
